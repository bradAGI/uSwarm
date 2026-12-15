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
import { ModelDiscoveryService } from './services/model-discovery-service.ts';
import { ModelLibraryService } from './services/model-library-service.ts';
import { SeedingService } from './services/seeding-service.ts';
import { SettingsService } from './services/settings-service.ts';
import { StarterService } from './services/starter-service.ts';
import { StateAssembler } from './services/state-assembler.ts';
import { downloadWatcher } from './node-events.ts';
import type { NodeEvents } from './node-events.ts';
import { log } from '../core/logger.ts';

export { ChatError } from './chat-error.ts';
export { CHAT_MODES, INSUFFICIENT_CREDIT } from './services/inference-service.ts';

// The whole node behind one interface: engines on this device, the peer
// network, settings and credits. Emits `changed` when its state does, and the typed events of
// src/server/facade/node-events.ts when a peer, an engine, a download or a request did something.
//
// It is a thin facade: each feature is a service in src/server/facade/services/, built here from the
// collaborators src/server/app.ts hands over, and every public method delegates to one of them, or
// straight to a collaborator where there is nothing to add (groups, the cashier, the sharing
// switch). Services that need the node's own steps (`state`, `refreshEngines`, `updateSettings`,
// `startManagedEngine`) or to tell the page (`changed`) are given them as functions, so those
// steps still go through this class's public methods and every `changed` is emitted from here.
export class NodeFacade extends EventEmitter<NodeEvents> {
  #identity;
  #registry;
  #network;
  #starter;
  #sharing;
  #cashier;
  #cluster;
  #pipeline;
  #groups;
  #loaded;
  #keyListener;
  #managedEngine;
  #activity;
  #seeding;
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

  constructor({ identity, settings, accounting, registry, network, moderator, licenses, starter, sharing, cashier, cluster, pipeline = null, groups, loaded, apiKeys, keyListener, transfers = null, library = null, managedEngine = null, torrentIndex = null, hubUrl = HUB_URL, shell }) {
    super();
    this.#identity = identity;
    this.#registry = registry;
    this.#network = network;
    this.#starter = starter;
    this.#sharing = sharing;
    this.#cashier = cashier;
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
    this.#activity = new ActivityService({ identity, accounting, cashier });
    this.#seeding = new SeedingService({ settings, registry, library, licenses, torrentIndex });
    this.#engines = new EngineService({ settings, registry, network, licenses, loaded, library, cluster, pipeline, managedEngine, changed });
    this.#settingsService = new SettingsService({
      settings, cashier, keyListener, network, registry, library, managedEngine, cluster, pipeline, torrentIndex, sharing, shell, refreshEngines,
      modelsChanged: () => this.#engines.modelsChanged(),
      syncBitTorrentSeeds: () => this.syncBitTorrentSeeds(),
      changed,
    });
    this.#inference = new InferenceService({ settings, registry, network, moderator, apiKeys, changed, served: event => { this.emit('request.served', event); } });
    this.#apiKeyService = new ApiKeyService({ apiKeys, registry, network });
    this.#modelLibrary = new ModelLibraryService({
      settings, registry, network, licenses, transfers, library, torrentIndex, managedEngine, hubUrl, state, refreshEngines, updateSettings,
      startManagedEngine: modelPath => this.startManagedEngine(modelPath),
      changed,
    });
    this.#discovery = new ModelDiscoveryService({ settings, registry, network, library, torrentIndex, hubUrl });
    this.#links = new ExternalLinkService({ settings, torrentIndex, state, changed });
    this.#clusterService = new ClusterService({ cluster, pipeline, state, refreshEngines });
    this.#managedEngineService = new ManagedEngineService({ managedEngine, state, refreshEngines });
    this.#starterService = new StarterService({ settings, starter, updateSettings, refreshEngines });
    this.#shellService = new DesktopShellService({ shell, sharing, state, changed });
    this.#stateAssembler = new StateAssembler({
      identity, settings, accounting, registry, network, moderator, licenses, sharing, cashier, cluster, pipeline, groups, shell, loaded, apiKeys, keyListener,
      transfers, library, managedEngine, torrentIndex, activity: this.#activity, seeding: this.#seeding, modelLibrary: this.#modelLibrary, links: this.#links,
    });
    // What each download did, read from both lists at every change of either.
    const watchDownloads = downloadWatcher((name, event) => this.emit(name, event));
    const downloadsChanged = () => {
      watchDownloads([...(transfers?.list() ?? []), ...(torrentIndex?.listDownloads() ?? [])]);
      this.emit('changed');
    };
    transfers?.on('changed', downloadsChanged);
    torrentIndex?.on('changed', downloadsChanged);
    // A peer that connected or left, a request served for a peer, an engine that started or stopped answering.
    for (const name of ['peer.connected', 'peer.disconnected', 'request.served'] as const) network.on(name, event => this.emit(name, event));
    for (const name of ['engine.up', 'engine.down'] as const) registry.on(name, event => this.emit(name, event));
    managedEngine?.on('changed', () => this.emit('changed'));
    managedEngine?.on('engines', this.#managedEngineChanged);
    apiKeys.on('changed', () => this.emit('changed'));
    const booksChanged = () => {
      this.#activity.invalidate();
      this.emit('changed');
    };
    accounting.on('changed', booksChanged);
    network.on('changed', () => this.emit('changed'));
    for (const event of ['changed', 'sold']) cashier.on(event, booksChanged);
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

  get peerId() {
    return this.#identity.peerId;
  }

  // Everything the page draws (src/server/facade/services/state-assembler.ts).
  state() {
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

  // The activity of the `days` days up to today as CSV, one row per day, peer and model.
  activityCsv(days) {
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

  detectEngines(ownPort) {
    return this.#engines.detect(ownPort);
  }

  pickPath(options) {
    return this.#shellService.pickPath(options);
  }

  localModels() {
    return this.#modelLibrary.localModels();
  }

  // Asks the engines again what they serve, and tells peers.
  refreshEngines() {
    return this.#engines.refresh();
  }

  updateSettings(patch) {
    return this.#settingsService.update(patch);
  }

  syncBitTorrentSeeds() {
    this.#seeding.syncBitTorrentSeeds();
  }

  // Private groups (src/server/network/groups.ts). Each change takes effect at once, for peers already
  // connected too; the page is told through `changed`, which the network passes on.
  createGroup(name) {
    return this.#groups.create(name);
  }

  // The invite that lets `peerId` join, which adds it to the group first.
  inviteToGroup(groupId, peerId) {
    return this.#groups.invite(groupId, peerId);
  }

  removeFromGroup(groupId, peerId) {
    return this.#groups.remove(groupId, peerId);
  }

  joinGroup(invite) {
    return this.#groups.join(invite);
  }

  leaveGroup(groupId) {
    return this.#groups.leave(groupId);
  }

  // The models offered to the group's members, by name as the engines report them. A model newly offered is asked whether it can chat.
  async shareWithGroup(groupId, names) {
    await this.#groups.share(groupId, names);
    this.#engines.modelsChanged();
  }

  // Answers a request from an engine on this device or from a peer (`InferenceService.infer`).
  infer(options) {
    return this.#inference.infer(options);
  }

  // The owner's key `secret` is, as `ApiKeys.authenticate` gives it. Throws ApiKeyError (401) for any other.
  apiKey(secret) {
    return this.#apiKeyService.authenticate(secret);
  }

  // Lets one request through `key` in, within its limits, before anything of it is read. Throws ApiKeyError (429) when over one.
  admitKey(key) {
    this.#apiKeyService.admit(key);
  }

  admitKeyRate(key) {
    this.#apiKeyService.admitRate(key);
  }

  // The models a key may use, built directly without recomputing the full UI state snapshot.
  modelsFor(key) {
    return this.#apiKeyService.modelsFor(key);
  }

  // Answers a request through an API key, within its limits (`InferenceService.inferForKey`).
  inferForKey(key, options) {
    return this.#inference.inferForKey(key, options);
  }

  // Makes an API key. Resolves to { id, key }: the only time the key is ever shown.
  createApiKey(name, limits) {
    return this.#apiKeyService.create(name, limits);
  }

  revokeApiKey(id) {
    return this.#apiKeyService.revoke(id);
  }

  // The wallet and what the payment journal adds up to. Asks the RPC server for the balance.
  walletStatus() {
    return this.#cashier.status();
  }

  payments() {
    return this.#cashier.entries();
  }

  // Every payment as CSV, for the owner's tax records.
  paymentsCsv() {
    return this.#cashier.csv();
  }

  // Records that the owner accepted the payments disclosure of `version`.
  async acceptPaymentDisclosure(version) {
    await this.#cashier.acceptDisclosure(version);
    this.emit('changed');
  }

  // What a wallet at `address` signs to be the one this node is paid at.
  walletBindingStatement(address) {
    return this.#cashier.bindingStatement(address);
  }

  // The wallet's key. Whoever is shown it can spend the wallet.
  walletRecoveryKey() {
    return this.#cashier.recoveryKey();
  }

  // Sends USDC from this node's own wallet to `to` (amount in base units).
  withdrawFromWallet({ to, amount }) {
    return this.#cashier.withdraw({ to, amount });
  }

  starterStatus() {
    return this.#starterService.status();
  }

  startStarterEngine() {
    return this.#starterService.start();
  }

  // Downloads a starter model and serves it (`StarterService.pull`). Resolves to 'ready' or 'canceled'.
  pullStarterModel(name, options) {
    return this.#starterService.pull(name, options);
  }

  cancelStarterPull() {
    this.#starterService.cancel();
  }

  // Starts a verified multi-peer P2P download of a network model file, or a Hugging Face fallback.
  downloadModel(modelId, options) {
    return this.#modelLibrary.downloadModel(modelId, options);
  }

  // Lists safe downloadable files in a Hugging Face repository, with their BitTorrent availability.
  listHfFiles(repo, revision, options) {
    return this.#modelLibrary.listHfFiles(repo, revision, options);
  }

  receiveExternalLink(rawUrl) {
    return this.#links.receive(rawUrl);
  }

  clearExternalLink(id) {
    return this.#links.clear(id);
  }

  // Discovers models across the swarm, the BitTorrent index and Hugging Face (`ModelDiscoveryService.discover`).
  discoverModels(options) {
    return this.#discovery.discover(options);
  }

  // Swarm-first Hugging Face pull (`ModelLibraryService.pullFromHuggingFace`).
  pullFromHuggingFace(options) {
    return this.#modelLibrary.pullFromHuggingFace(options);
  }

  // Called when a download finishes; starts and shares it when the owner asked for "Download & Run".
  onDownloadCompleted(dl) {
    return this.#modelLibrary.onDownloadCompleted(dl);
  }

  findModel(query) {
    return this.#modelLibrary.findModel(query);
  }

  // Permanently deletes a model file or folder strictly inside `models_dir` (`ModelLibraryService.deleteLocalModel`).
  deleteLocalModel(options) {
    return this.#modelLibrary.deleteLocalModel(options);
  }

  syncPirateFace(options) {
    return this.#modelLibrary.syncPirateFace(options);
  }

  downloadPirateFace(options) {
    return this.#modelLibrary.downloadPirateFace(options);
  }

  cancelDownload(modelId) {
    return this.#modelLibrary.cancelDownload(modelId);
  }

  dismissDownload(modelId) {
    return this.#modelLibrary.dismissDownload(modelId);
  }

  // Shows a code for the owner to type on another of their machines, which pairs the two.
  openClusterPairing() {
    return this.#clusterService.openClusterPairing();
  }

  // Pairs with the connected peer `peerId` by the code its page shows.
  pairClusterMachine(peerId, code) {
    return this.#clusterService.pairClusterMachine(peerId, code);
  }

  startClusterEngine() {
    return this.#clusterService.startClusterEngine();
  }

  stopClusterEngine() {
    return this.#clusterService.stopClusterEngine();
  }

  startPipeline(opts) {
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

  // On-demand managed llama-server engine (src/server/engines/managed-engine.ts).
  installManagedEngine() {
    return this.#managedEngineService.install();
  }

  startManagedEngine(modelPath) {
    return this.#managedEngineService.start(modelPath);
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
