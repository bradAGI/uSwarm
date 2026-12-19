// NodeFacade, the whole node behind one interface for the HTTP layer and the desktop shell: each
// feature is a service in `services/`, and every public method delegates to one.
import { EventEmitter } from 'node:events';

import { HUB_URL } from '../models/hf-hub.ts';
import { ActivityService } from './services/activity-service.ts';
import { ApiKeyService } from './services/api-key-service.ts';
import { ClusterService } from './services/cluster-service.ts';
import { DesktopShellService } from './services/desktop-shell-service.ts';
import { EngineService } from './services/engine-service.ts';
import { ExternalLinkService } from './services/external-link-service.ts';
import { InferenceService } from './services/inference-service.ts';
import { ManagedEngineService } from './services/managed-engine-service.ts';
import type { ManagedStartOptions } from '../engines/managed-engine.ts';
import { ModelDiscoveryService } from './services/model-discovery-service.ts';
import { ModelLibraryService } from './services/model-library-service.ts';
import { SettingsService } from './services/settings-service.ts';
import { StarterService } from './services/starter-service.ts';
import { StateAssembler } from './services/state-assembler.ts';
import { downloadWatcher } from './node-events.ts';
import type { NodeEvents } from './node-events.ts';
import { log } from '../core/logger.ts';
import type { NodeState } from '../../shared/protocol/node-state.ts';
import { engineHost } from '../../shared/models/model-status.ts';
import { trustRank } from '../../shared/protocol/inference-request.ts';
import type { InferenceRequest, Route, TrustScope } from '../../shared/protocol/inference-request.ts';
import type { Accounting } from '../economy/accounting.ts';
import type { ApiKeys } from '../http/api-keys.ts';
import type { Cluster } from '../cluster/cluster.ts';
import type { EngineRegistry } from '../engines/engine-registry.ts';
import type { Groups } from '../network/groups.ts';
import type { Identity } from '../network/load-or-create-identity.ts';
import type { KeyListener } from '../http/key-listener.ts';
import type { LoadedModels } from '../engines/loaded-models.ts';
import type { ManagedEngine } from '../engines/managed-engine.ts';
import type { ModelLibrary } from '../models/model-library.ts';
import type { ModelTransfers } from '../transfer/model-transfers.ts';
import type { ModelsDisk } from '../models/models-disk.ts';
import type { NodeShell } from '../system/node-shell.ts';
import type { PeerNetwork } from '../network/peer-network.ts';
import type { PipelineCluster } from '../pipeline/pipeline-cluster.ts';
import { DEFAULT_SETTINGS } from '../config/settings-store.ts';
import { LOG_RING_SIZE } from '../core/logger.ts';
import type { LogLevel, LogRing } from '../core/logger.ts';
import type { SettingsStore } from '../config/settings-store.ts';
import type { SharingGate } from '../network/sharing-gate.ts';
import type { Starter } from '../engines/starter.ts';
import type { createModerator } from '../safety/moderation.ts';

export { ChatError } from './chat-error.ts';
export { CHAT_MODES, INSUFFICIENT_CREDIT } from './services/inference-service.ts';

// What src/server/app.ts hands the facade: every part of the node it speaks for. Those a node can
// run without are null; `shell` is null for a node on its own.
interface NodeFacadeParts {
  identity: Identity;
  settings: SettingsStore;
  accounting: Accounting;
  registry: EngineRegistry;
  network: PeerNetwork;
  moderator: ReturnType<typeof createModerator>;
  licenses: (model: Record<string, any>) => Record<string, any>;
  starter: Starter;
  sharing: SharingGate;
  cluster: Cluster;
  pipeline?: PipelineCluster | null;
  groups: Groups;
  loaded: LoadedModels;
  apiKeys: ApiKeys;
  keyListener: KeyListener;
  transfers?: ModelTransfers | null;
  library?: ModelLibrary | null;
  managedEngine?: ManagedEngine | null;
  modelsDisk?: ModelsDisk | null;
  hubUrl?: string;
  shell?: NodeShell | null;
  // The last lines the node logged (src/server/core/logger.ts).
  logs?: LogRing | null;
}

// A request to answer (`infer`, `inferForKey`): the model asked for (an id, a name or `hf:<repo>`;
// the first local model without one), the request itself, where it may go (`mode`), the client's
// routing, and what to call with each piece of the reply. Aborting `signal` stops the reply.
interface InferOptions {
  model?: string;
  request: InferenceRequest;
  mode?: string;
  route?: Route;
  onDelta?: (delta: Record<string, any>, modelName?: string) => void;
  signal?: AbortSignal;
}

// An API key as `apiKey(secret)` finds it.
type ApiKey = ReturnType<ApiKeys['authenticate']>;

// The limits a new API key is made with, each optional (src/server/http/api-keys.ts).
interface ApiKeyLimits {
  requests_per_minute?: number | null;
  tokens_per_day?: number | null;
  max_price_per_million?: number | null;
  models?: string[] | null;
}

// What the native file picker asks for (`pickPath`).
interface PickPathOptions {
  kind?: 'directory' | 'file';
  title?: string;
  defaultPath?: string;
  extensions?: string[];
}

// A search of the swarm, the BitTorrent index and Hugging Face (`discoverModels`).
interface DiscoverOptions {
  query?: string;
  format?: string;
  source?: string;
  sort?: string;
  direction?: string;
  limit?: number;
  offset?: number;
  signal?: AbortSignal | null;
}

// A pull of a Hugging Face repository (`pullFromHuggingFace`).
interface HuggingFacePull {
  repo?: string;
  revision?: string;
  file?: string | null;
  autoStart?: boolean;
  autoShare?: boolean;
}

// A starter model's download (`pullStarterModel`): whether to share it, and its progress.
interface StarterPullOptions {
  share?: boolean;
  onProgress?: (progress: Record<string, any>) => void;
  signal?: AbortSignal;
}

// The whole node behind one interface: engines on this device, the peer
// network, settings and credits. Emits `changed` when its state does, and the typed events of
// src/server/facade/node-events.ts when a peer, an engine, a download or a request did something.
//
// It is a thin facade: each feature is a service in src/server/facade/services/, built here from the
// collaborators src/server/app.ts hands over, and every public method delegates to one of them, or
// straight to a collaborator where there is nothing to add (groups, the sharing
// switch). Services that need the node's own steps (`state`, `refreshEngines`, `updateSettings`,
// `startManagedEngine`) or to tell the page (`changed`) are given them as functions, so those
// steps still go through this class's public methods and every `changed` is emitted from here.
export class NodeFacade extends EventEmitter<NodeEvents> {
  #identity;
  #registry;
  #network;
  #starter;
  #sharing;
  #cluster;
  #pipeline;
  #groups;
  #loaded;
  #keyListener;
  #managedEngine;
  #activity;
  #engines;
  #settingsService;
  #inference;
  #apiKeyService;
  #modelLibrary;
  #discovery;
  #links;
  #clusterService;
  #managedEngineService;
  #starterService;
  #shellService;
  #stateAssembler;
  #logs;

  constructor({ identity, settings, accounting, registry, network, moderator, licenses, starter, sharing, cluster, pipeline = null, groups, loaded, apiKeys, keyListener, transfers = null, library = null, managedEngine = null, modelsDisk = null, hubUrl = HUB_URL, shell = null, logs = null }: NodeFacadeParts) {
    super();
    this.#logs = logs;
    this.#identity = identity;
    this.#registry = registry;
    this.#network = network;
    this.#starter = starter;
    this.#sharing = sharing;
    this.#cluster = cluster;
    this.#pipeline = pipeline;
    this.#groups = groups;
    this.#loaded = loaded;
    this.#keyListener = keyListener;
    this.#managedEngine = managedEngine;
    const changed = () => this.emit('changed');
    const state = () => this.state();
    const refreshEngines = () => this.refreshEngines();
    const updateSettings = patch => this.updateSettings(patch);
    this.#activity = new ActivityService({ identity, accounting });
    this.#engines = new EngineService({ settings, registry, network, licenses, loaded, library, cluster, pipeline, managedEngine, changed });
    this.#settingsService = new SettingsService({
      settings, keyListener, network, registry, library, managedEngine, cluster, pipeline, sharing, shell, refreshEngines,
      modelsChanged: () => this.#engines.modelsChanged(),
      changed,
    });
    const peerTrust = (peerId: string): TrustScope =>
      (settings.get('own_machines').includes(peerId) ? 'own' : network.sharesGroupWith(peerId) ? 'groups' : 'public');
    const engineTrust = (url: string): TrustScope => {
      const info: any = cluster.engineAt(url) ?? pipeline?.engineAt(url) ?? null;
      if (info) {
        if (info.mode === 'pipeline-coop') return info.head_peer_id ? peerTrust(info.head_peer_id) : 'public';
        const helpers: Array<{ peer_id: string }> = info.helpers ?? [];
        return helpers.reduce((widest: TrustScope, helper) => {
          const tier = peerTrust(helper.peer_id);
          return trustRank(tier) > trustRank(widest) ? tier : widest;
        }, 'local' as TrustScope);
      }
      return engineHost(url) ? 'own' : 'local';
    };
    this.#inference = new InferenceService({ settings, registry, network, moderator, apiKeys, engineTrust, changed, served: event => { this.emit('request.served', event); } });
    this.#apiKeyService = new ApiKeyService({ apiKeys, registry, network });
    this.#modelLibrary = new ModelLibraryService({
      settings, registry, network, licenses, transfers, library, managedEngine, hubUrl, shell, state, refreshEngines, updateSettings,
      startManagedEngine: modelPath => this.startManagedEngine(modelPath),
      changed,
    });
    this.#discovery = new ModelDiscoveryService({ registry, network, library, hubUrl });
    this.#links = new ExternalLinkService({ state, changed });
    this.#clusterService = new ClusterService({ cluster, pipeline, state, refreshEngines });
    this.#managedEngineService = new ManagedEngineService({ managedEngine, state, refreshEngines });
    this.#starterService = new StarterService({ settings, starter, updateSettings, refreshEngines });
    this.#shellService = new DesktopShellService({ shell, sharing, state, changed });
    this.#stateAssembler = new StateAssembler({
      identity, settings, accounting, registry, network, moderator, licenses, sharing, cluster, pipeline, groups, shell, loaded, apiKeys, keyListener,
      transfers, library, managedEngine, modelsDisk, activity: this.#activity, modelLibrary: this.#modelLibrary, links: this.#links,
    });
    // What each download did, read at every transfer change.
    const watchDownloads = downloadWatcher((name, event) => this.emit(name, event));
    const downloadsChanged = () => {
      watchDownloads([...(transfers?.list() ?? [])]);
      this.emit('changed');
    };
    transfers?.on('changed', downloadsChanged);
    // A peer that connected or left, a request served for a peer, an engine that started or stopped answering.
    for (const name of ['peer.connected', 'peer.disconnected', 'request.served'] as const) network.on(name, event => this.emit(name, event));
    for (const name of ['engine.up', 'engine.down'] as const) registry.on(name, event => this.emit(name, event));
    managedEngine?.on('changed', () => this.emit('changed'));
    modelsDisk?.on('changed', changed);
    managedEngine?.on('engines', this.#managedEngineChanged);
    apiKeys.on('changed', () => this.emit('changed'));
    const booksChanged = () => {
      this.#activity.invalidate();
      this.emit('changed');
    };
    accounting.on('changed', booksChanged);
    network.on('changed', () => this.emit('changed'));
    // Peers are told which models answer at once, so they can prefer this node for those.
    loaded.on('changed', () => {
      this.#network.republish();
      this.emit('changed');
    });
    cluster.on('changed', () => this.emit('changed'));
    // The cluster's engine is listed like any other once it runs, and dropped once it stops.
    cluster.on('engines', this.#clusterEnginesChanged);
    pipeline?.on('changed', () => this.emit('changed'));
    pipeline?.on('engines', this.#pipelineEnginesChanged);
    sharing.on('changed', () => this.emit('changed'));
    registry.on('due', () => this.#engines.askCapabilities());
  }

  #clusterEnginesChanged = () => this.refreshEngines().catch(e => log.error('[cluster] could not list the engines again:', e));
  #pipelineEnginesChanged = () => this.refreshEngines().catch(e => log.error('[pipeline] could not list the engines again:', e));
  #managedEngineChanged = () => this.refreshEngines().catch(e => log.error('[managed-engine] could not list the engines again:', e));

  get peerId(): string {
    return this.#identity.peerId;
  }

  // Everything the page draws (src/server/facade/services/state-assembler.ts).
  state(): NodeState {
    return this.#stateAssembler.state();
  }

  // Whether the node is ready to serve (`GET /readyz`), part by part. It has joined the swarm (or
  // left every way of finding peers off), and its engines answer: at least one of those it lists,
  // or none is listed, since a node with no engine of its own serves its owner through peers. The
  // details name counts, never an engine's address.
  readiness() {
    const engines = this.#registry.status();
    const answering = engines.filter(engine => engine.error === null).length;
    const checks = {
      network: this.#network.started
        ? { ok: true, detail: 'Joined the swarm' }
        : { ok: false, detail: 'Not in the swarm: starting or stopping' },
      engines: engines.length === 0
        ? { ok: true, detail: 'No engine listed: requests go to peers' }
        : { ok: answering > 0, detail: `${answering} of ${engines.length} engines answer` },
    };
    return { ready: Object.values(checks).every(check => check.ok), checks };
  }

  // The figures `GET /metrics` reads at each scrape, from the state: peers connected, models
  // shared, engines listed and answering, and the ledger's credit served and used, in base units.
  vitals() {
    const state = this.state();
    const engines = state.engines ?? [];
    return {
      peers_connected: (state.peers ?? []).length,
      models_shared: engines.flatMap(engine => engine.models).filter(model => model.shared).length,
      engines: engines.length,
      engines_answering: engines.filter(engine => engine.error === null).length,
      credits_served: state.totals?.served ?? 0,
      credits_used: state.totals?.used ?? 0,
      ready: this.readiness().ready,
    };
  }

  // This node's own requests of the `days` days up to today, newest first, at most `limit`.
  activityRequests(days: number, limit: number) {
    return this.#activity.requests(days, limit);
  }

  // The activity of the `days` days up to today as CSV, one row per day, peer and model.
  activityCsv(days: number): string {
    return this.#activity.csv(days);
  }

  // The owner's switch between sharing and not, which outranks the sharing rules.
  toggleSharing() {
    this.#sharing.toggle();
  }

  // The desktop app calls this when what it reports about the machine or its updater has changed.
  shellChanged() {
    this.#shellService.shellChanged();
  }

  // Triggers a desktop app update check from the UI or local API.
  checkForUpdates() {
    return this.#shellService.checkForUpdates();
  }

  // Restarts the desktop app to apply a verified, downloaded update.
  installUpdate() {
    return this.#shellService.installUpdate();
  }

  detectEngines(ownPort: number) {
    return this.#engines.detect(ownPort);
  }

  pickPath(options?: PickPathOptions) {
    return this.#shellService.pickPath(options);
  }

  localModels() {
    return this.#modelLibrary.localModels();
  }

  // Asks the engines again what they serve, and tells peers.
  refreshEngines() {
    return this.#engines.refresh();
  }

  updateSettings(patch: Record<string, unknown>): Promise<NodeState> {
    return this.#settingsService.update(patch);
  }

  // A change the HTTP API was asked for: held to what such a request may change first.
  updateSettingsOverApi(patch: Record<string, unknown>): Promise<NodeState> {
    this.#settingsService.assertOwnerMaySet(patch, { wasPicked: path => this.#shellService.wasPicked(path) });
    return this.#settingsService.update(patch);
  }

  // The newest `limit` lines the node logged at `level` or more severe, oldest first, with how many it keeps at most.
  recentLogs({ level, limit }: { level?: LogLevel; limit?: number } = {}) {
    return { capacity: LOG_RING_SIZE, lines: this.#logs?.recent({ level, limit }) ?? [] };
  }

  // Every setting's default, as a new node starts with it; never an engine key.
  defaultSettings(): Record<string, unknown> {
    const { engine_keys: _keys, ...defaults } = structuredClone(DEFAULT_SETTINGS) as Record<string, unknown>;
    return defaults;
  }

  // Private groups (src/server/network/groups.ts). Each change takes effect at once, for peers already
  // connected too; the page is told through `changed`, which the network passes on.
  createGroup(name: string) {
    return this.#groups.create(name);
  }

  // The invite that lets `peerId` join, which adds it to the group first.
  inviteToGroup(groupId: string, peerId: string) {
    return this.#groups.invite(groupId, peerId);
  }

  removeFromGroup(groupId: string, peerId: string) {
    return this.#groups.remove(groupId, peerId);
  }

  joinGroup(invite: string) {
    return this.#groups.join(invite);
  }

  leaveGroup(groupId: string) {
    return this.#groups.leave(groupId);
  }

  // Dials a peer at an address the owner gave (`PeerNetwork.addPeer`).
  addPeer(address: unknown) {
    return this.#network.addPeer(address);
  }

  // The models offered to the group's members, by name as the engines report them. A model newly offered is asked whether it can chat.
  async shareWithGroup(groupId: string, names: string[]): Promise<void> {
    await this.#groups.share(groupId, names);
    this.#engines.modelsChanged();
  }

  // Answers a request from an engine on this device or from a peer (`InferenceService.infer`).
  infer(options: InferOptions) {
    return this.#inference.infer(options);
  }

  // The owner's key `secret` is, as `ApiKeys.authenticate` gives it. Throws ApiKeyError (401) for any other.
  apiKey(secret: string): ApiKey {
    return this.#apiKeyService.authenticate(secret);
  }

  // Lets one request through `key` in, within its limits, before anything of it is read. Throws ApiKeyError (429) when over one.
  admitKey(key: ApiKey): void {
    this.#apiKeyService.admit(key);
  }

  admitKeyRate(key: ApiKey): void {
    this.#apiKeyService.admitRate(key);
  }

  // The models a key may use, built directly without recomputing the full UI state snapshot.
  modelsFor(key: ApiKey) {
    return this.#apiKeyService.modelsFor(key);
  }

  // Answers a request through an API key, within its limits (`InferenceService.inferForKey`).
  inferForKey(key: ApiKey, options: InferOptions) {
    return this.#inference.inferForKey(key, options);
  }

  // Makes an API key. Resolves to { id, key }: the only time the key is ever shown.
  createApiKey(name: string, limits: ApiKeyLimits) {
    return this.#apiKeyService.create(name, limits);
  }

  revokeApiKey(id: string) {
    return this.#apiKeyService.revoke(id);
  }

  starterStatus() {
    return this.#starterService.status();
  }

  startStarterEngine() {
    return this.#starterService.start();
  }

  // Downloads a starter model and serves it (`StarterService.pull`). Resolves to 'ready' or 'canceled'.
  pullStarterModel(name: string, options: StarterPullOptions) {
    return this.#starterService.pull(name, options);
  }

  cancelStarterPull() {
    this.#starterService.cancel();
  }

  // Starts a verified multi-peer P2P download of a network model file, or a Hugging Face fallback.
  downloadModel(modelId: string, options?: { allowHfFallback?: boolean }) {
    return this.#modelLibrary.downloadModel(modelId, options);
  }

  // Lists safe downloadable files in a Hugging Face repository, with their BitTorrent availability.
  listHfFiles(repo: string, revision?: string, options?: { signal?: AbortSignal }) {
    return this.#modelLibrary.listHfFiles(repo, revision, options);
  }

  receiveExternalLink(rawUrl: string) {
    return this.#links.receive(rawUrl);
  }

  clearExternalLink(id?: string | null) {
    return this.#links.clear(id);
  }

  // Discovers models across the swarm, the BitTorrent index and Hugging Face (`ModelDiscoveryService.discover`).
  discoverModels(options?: DiscoverOptions) {
    return this.#discovery.discover(options);
  }

  // Swarm-first Hugging Face pull (`ModelLibraryService.pullFromHuggingFace`).
  pullFromHuggingFace(options: HuggingFacePull) {
    return this.#modelLibrary.pullFromHuggingFace(options);
  }

  // Called when a download finishes; starts and shares it when the owner asked for "Download & Run".
  onDownloadCompleted(dl: Record<string, any>) {
    return this.#modelLibrary.onDownloadCompleted(dl);
  }

  findModel(query: string) {
    return this.#modelLibrary.findModel(query);
  }

  // Permanently deletes a model file or folder strictly inside `models_dir` (`ModelLibraryService.deleteLocalModel`).
  deleteLocalModel(options: { modelId?: string | null; path?: string | null }) {
    return this.#modelLibrary.deleteLocalModel(options);
  }

  cancelDownload(modelId: string) {
    return this.#modelLibrary.cancelDownload(modelId);
  }

  // Stops a running download and keeps what arrived, to go on from there (`resumeDownload`).
  pauseDownload(modelId: string) {
    return this.#modelLibrary.pauseDownload(modelId);
  }

  resumeDownload(modelId: string) {
    return this.#modelLibrary.resumeDownload(modelId);
  }

  // Shows a model's own file or folder in the desktop app's file manager (`ModelLibraryService.revealModel`).
  revealModel(modelId: string) {
    return this.#modelLibrary.revealModel(modelId);
  }

  // The model card (README.md) kept with a model's files (`ModelLibraryService.modelCard`).
  modelCard(modelId: string) {
    return this.#modelLibrary.modelCard(modelId);
  }

  dismissDownload(modelId: string) {
    return this.#modelLibrary.dismissDownload(modelId);
  }

  // Shows a code for the owner to type on another of their machines, which pairs the two.
  openClusterPairing() {
    return this.#clusterService.openClusterPairing();
  }

  // Pairs with the connected peer `peerId` by the code its page shows.
  pairClusterMachine(peerId: string, code: string) {
    return this.#clusterService.pairClusterMachine(peerId, code);
  }

  startClusterEngine() {
    return this.#clusterService.startClusterEngine();
  }

  stopClusterEngine() {
    return this.#clusterService.stopClusterEngine();
  }

  startPipeline(opts?: Parameters<PipelineCluster['start']>[0]) {
    return this.#clusterService.startPipeline(opts);
  }

  stopPipeline() {
    return this.#clusterService.stopPipeline();
  }

  installPipelineEnv() {
    return this.#clusterService.installPipelineEnv();
  }

  uninstallPipelineEnv() {
    return this.#clusterService.uninstallPipelineEnv();
  }

  pipelineLog() {
    return this.#clusterService.pipelineLog();
  }

  clearShardCache(repo?: string | null) {
    return this.#clusterService.clearShardCache(repo);
  }

  // On-demand managed llama-server engine (src/server/engines/managed-engine.ts).
  installManagedEngine() {
    return this.#managedEngineService.install();
  }

  // `options` override `managed_ctx_size` and `managed_gpu_layers` for this run only.
  startManagedEngine(modelPath?: string | null, options?: ManagedStartOptions) {
    return this.#managedEngineService.start(modelPath, options);
  }

  stopManagedEngine() {
    return this.#managedEngineService.stop();
  }

  cancelManagedEngineInstall() {
    return this.#managedEngineService.cancelInstall();
  }

  uninstallManagedEngine() {
    return this.#managedEngineService.uninstall();
  }

  async stop() {
    // First, so no key holder's request starts while the rest stops.
    await this.#keyListener.close();
    this.#registry.close();
    this.#loaded.close();
    this.#sharing.stop();
    // Before the network: the helpers are told to stop while they can still be reached. The
    // engines are not listed again on the way out.
    this.#cluster.off('engines', this.#clusterEnginesChanged);
    this.#pipeline?.off('engines', this.#pipelineEnginesChanged);
    this.#managedEngine?.off('engines', this.#managedEngineChanged);
    await this.#cluster.stop();
    await this.#pipeline?.stopAll();
    await this.#managedEngine?.stop();
    await this.#starter.stop();
    await this.#network.stop();
  }
}
