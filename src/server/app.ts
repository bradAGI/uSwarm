// Wires a node together and starts it (`startApp`): settings, identity, engines, models, the
// ledger and receipts, the peer network, payments and the HTTP server, handed to one NodeFacade.
import type { AddressInfo } from 'node:net';
import { mkdir } from 'node:fs/promises';
import { join } from 'node:path';

import { Reply } from '../shared/protocol/protocol.ts';
import { OLLAMA_URL } from './engines/engine-detection.ts';
import { Accounting } from './economy/accounting.ts';
import { ApiKeys } from './http/api-keys.ts';
import { Cashier } from './payments/cashier.ts';
import { Cluster } from './cluster/cluster.ts';
import { EngineError } from './engines/engine.ts';
import { EngineRegistry } from './engines/engine-registry.ts';
import { Groups } from './network/groups.ts';
import { HUB_URL } from './models/hf-hub.ts';
import { createHttpServer, createKeyServer } from './http/http-server.ts';
import { loadOrCreateControlToken } from './http/control-access.ts';
import { isLoopbackAddress } from './system/is-loopback-address.ts';
import { KeyListener } from './http/key-listener.ts';
import { loadOrCreateIdentity } from './network/load-or-create-identity.ts';
import { Ledger } from './economy/ledger.ts';
import { ModelFacts } from './models/model-facts.ts';
import { ModelLibrary } from './models/model-library.ts';
import { ModelTransfers } from './transfer/model-transfers.ts';
import { TorrentIndex } from './transfer/torrent/torrent-index.ts';
import { licenseOf, loadLicenseOverrides } from './models/licenses.ts';
import { LoadedModels } from './engines/loaded-models.ts';
import { ManagedEngine } from './engines/managed-engine.ts';
import { createModerator, loadBlockedTerms } from './safety/moderation.ts';
import { NetworkMemory } from './network/network-memory.ts';
import { PeerNetwork } from './network/peer-network.ts';
import { PipelineCluster } from './pipeline/pipeline-cluster.ts';
import { PipelineEnvManager } from './pipeline/pipeline-env.ts';
import { ReceiptStore } from './economy/receipt-store.ts';
import { RememberedPeers } from './network/remembered-peers.ts';
import { InvalidSettingsError, SettingsStore } from './config/settings-store.ts';
import { SharingGate } from './network/sharing-gate.ts';
import { NodeFacade } from './facade/node-facade.ts';
import { SpotChecks } from './economy/spot-checks.ts';
import { Starter } from './engines/starter.ts';
import type { NodeShell } from './system/node-shell.ts';
import { currentLogger, log, runWithLogger } from './core/logger.ts';
import type { Logger } from './core/logger.ts';

// Enough for any supported verdict; a safety model answers in a few tokens.
const VERDICT_TOKENS = 16;
const MODERATION_TIMEOUT_MS = 30_000;

// Starts a node: its engines, its place in the swarm and its local HTTP server.
// `settings` are saved over the stored ones first. `ollamaUrl` is where a starter model is
// fetched through Ollama, and `hubUrl` where Hugging Face is asked for the license of a model whose
// card is not on this device. `replyInactivityMs` (how long a peer that owes a reply may stay
// silent), `countersignTimeoutMs` (how long a peer has to sign a receipt),
// `loadedCheckMs` (how often engines are asked what they hold in memory),
// `paymentConfirmationMs` (how long the chain has to show a payment a provider reported) and
// `sanctionsRefreshMs` (how often the sanctions list is fetched afresh) are the node's own
// defaults unless given. `shell` is what a desktop app around the node offers it, and is
// absent for a node on its own (src/server/system/node-shell.ts). `logger` is where the node
// logs (src/server/core/logger.ts): every line it writes, from whichever part, goes through it;
// by default the current one, which is info and text to stderr unless the process set another.
// Resolves to a StartedApp.
// What `startApp` takes. Every part but `dataDir` and `port` is optional.
export interface StartAppOptions {
  dataDir: string;
  port: number;
  host?: string;
  settings?: Record<string, unknown>;
  ollamaUrl?: string;
  hubUrl?: string;
  // Where Hugging Face's cache of model snapshots is looked for (default: HF_HUB_CACHE or ~/.cache/huggingface/hub).
  hubCache?: string;
  replyInactivityMs?: number;
  countersignTimeoutMs?: number;
  loadedCheckMs?: number;
  paymentConfirmationMs?: number;
  sanctionsRefreshMs?: number;
  // The command that runs a pipeline stage worker, as [program, ...args]; by default it is found or installed.
  pipelineWorkerCommand?: string[] | null;
  hfCacheDir?: string;
  shell?: NodeShell | null;
  logger?: Logger;
}

// What `startApp` resolves to.
export interface StartedApp {
  // The node, as its HTTP routes and the desktop app use it.
  facade: NodeFacade;
  /** @deprecated The same object as `facade`, under the project's old name. */
  sidecar: NodeFacade;
  // The page's address, on localhost.
  url: string;
  // Stops the node. Safe to call more than once: every caller waits for the same shutdown.
  close(): Promise<void>;
}

export function startApp({ logger = currentLogger(), ...options }: StartAppOptions): Promise<StartedApp> {
  // Everything the node starts logs through `logger`, its closing too, whoever asks for it.
  return runWithLogger(logger, async () => {
    const started = await start(options);
    return { ...started, close: () => runWithLogger(logger, started.close) };
  });
}

async function start({ dataDir, port, host = '127.0.0.1', settings: initial = {}, ollamaUrl = OLLAMA_URL, hubUrl = HUB_URL, hubCache, replyInactivityMs, countersignTimeoutMs, loadedCheckMs, paymentConfirmationMs, sanctionsRefreshMs, pipelineWorkerCommand = null, hfCacheDir, shell = null }: Omit<StartAppOptions, 'logger'>): Promise<StartedApp> {
  await mkdir(dataDir, { recursive: true, mode: 0o700 });
  const identity = await loadOrCreateIdentity(join(dataDir, 'identity.json'));
  const settings = await SettingsStore.open(join(dataDir, 'settings.json'), { secretBox: shell?.secretBox ?? null });
  const cashier = await Cashier.open({ identity, settings, dataDir, confirmationTimeoutMs: paymentConfirmationMs, sanctionsRefreshMs });
  if (Object.keys(initial).length) {
    // Settings given at the start pass the same gate as those from the page: no payments without the accepted disclosure.
    // Only what was given is judged: a switch left on in the file by an owner who has not accepted
    // simply does nothing, and must not stop the node over an unrelated setting.
    const judged = await cashier.objections(settings.preview(initial));
    const objections = Object.fromEntries(Object.entries(judged).filter(([key]) => Object.hasOwn(initial, key)));
    if (Object.keys(objections).length) throw new InvalidSettingsError(objections);
    await settings.update(initial);
    await cashier.sync();
  }
  const ledger = await Ledger.open(join(dataDir, 'ledger.json'));
  const receipts = await ReceiptStore.open(join(dataDir, 'receipts.jsonl'), identity.peerId);
  const remembered = await RememberedPeers.open(join(dataDir, 'peers.json'));
  const groups = await Groups.open(join(dataDir, 'groups.json'), identity);
  const spotChecks = await SpotChecks.open(join(dataDir, 'spot-checks.json'), settings);
  const memory = await NetworkMemory.open(join(dataDir, 'network-memory.json'));
  const facts = await ModelFacts.open(join(dataDir, 'model-facts.json'), { hubCache, lookup: { baseUrl: hubUrl, enabled: () => settings.get('license_lookup') } });
  // Each engine is sent its own key only, so one engine never learns another's.
  const keyOf = url => settings.get('engine_keys')[url];
  // A cluster's engine is the node's own, and names no folder of a container.
  const registry = new EngineRegistry(keyOf, facts, url => settings.get('engine_paths')[url] ?? {});
  const loaded = new LoadedModels({ registry, keyOf, intervalMs: loadedCheckMs });
  // Both files are the owner's own statements, read once: a change takes effect when the node starts again.
  const licenseOverrides = await loadLicenseOverrides(join(dataDir, 'licenses.json'));
  const licenses = model => licenseOf(model, licenseOverrides);
  const moderator = createModerator({
    blockedTerms: await loadBlockedTerms(join(dataDir, 'blocked-terms.txt')),
    model: () => settings.get('moderation_model') || null,
    classify: async (model, messages, { signal }: { signal?: AbortSignal } = {}) => {
      const local = registry.find(model);
      if (!local) throw new EngineError(`No engine serves the moderation model "${model}"`);
      const verdict = new Reply();
      const timeout = AbortSignal.timeout(MODERATION_TIMEOUT_MS);
      const combined = signal ? AbortSignal.any([signal, timeout]) : timeout;
      await local.engine.infer(local.model.name, { kind: 'chat', messages, max_tokens: VERDICT_TOKENS, temperature: 0, thinking: false }, {
        signal: combined,
        onDelta: delta => verdict.add(delta),
      });
      return verdict.text;
    },
  });
  const accounting = new Accounting({ identity, ledger, receipts, settings, countersignTimeoutMs, bought: peerId => cashier.boughtBy(peerId) });
  // Credit counts from the moment the journal holds a settled payment, however the node came to know of it.
  cashier.on('sold', () => accounting.purchased());
  const modelsDir = join(dataDir, 'models');
  const library = new ModelLibrary({ defaultDir: modelsDir, settings, facts });
  const transfers = new ModelTransfers({ defaultDir: modelsDir, settings });
  const network = new PeerNetwork({ identity, settings, registry, accounting, receipts, remembered, moderator, licenses, cashier, loaded, groups, spotChecks, memory, transfers, library, facts, replyInactivityMs });
  const sharing = new SharingGate(settings, shell);
  network.admits = () => sharing.admits();
  const starter = new Starter({ engineUrl: ollamaUrl });
  const cluster = new Cluster({ settings, network });
  const pipelineEnv = new PipelineEnvManager({ dataDir });
  pipelineEnv.probe().catch(() => {});
  const pipeline = new PipelineCluster({ settings, network, modelsDir: () => transfers.modelsDir(), ...(hfCacheDir !== undefined ? { hfCacheDir } : {}), workerCommand: pipelineWorkerCommand, envManager: pipelineEnv });
  pipeline.admits = () => sharing.admits();
  network.gpuPoolAdvertisement = peerId => pipeline.poolInfoForPeer(peerId);
  const gpuPoolAdKey = () => JSON.stringify({
    pub: pipeline.publicPoolInfo(),
    busy: pipeline.state().helping.length > 0,
    helper: Boolean(settings.get('pipeline_helper')),
  });
  let lastGpuPoolAd = gpuPoolAdKey();
  const syncGpuPoolAd = () => {
    const nextAd = gpuPoolAdKey();
    if (nextAd !== lastGpuPoolAd) {
      lastGpuPoolAd = nextAd;
      network.republish();
    }
  };
  pipeline.on('changed', syncGpuPoolAd);
  sharing.on('changed', () => {
    pipeline.settingsChanged().catch(() => {});
    syncGpuPoolAd();
    syncBitTorrentSeeds();
  });
  const managedEngine = new ManagedEngine({ dataDir, modelsDir: () => transfers.modelsDir() });
  const torrentIndex = new TorrentIndex({
    dataDir,
    modelsDir: () => transfers.modelsDir(),
    hubUrl,
    maySeed: () => Boolean(
      settings.get('share_model_files')
      && !settings.get('privacy_relay_only')
      && sharing.admits()
      && settings.get('dht_bootstrap').length > 0,
    ),
    isModelUnseeded: ({ repo, name }: { repo?: string; name?: string } = {}) => {
      const list = settings.get('unseeded_models') ?? [];
      if (!list.length) return false;
      const lower = new Set(list.map(v => String(v).toLowerCase()));
      return Boolean((name && (list.includes(name) || lower.has(String(name).toLowerCase())))
        || (repo && (list.includes(repo) || lower.has(String(repo).toLowerCase()))));
    },
    isPrivacyRelayOnly: () => Boolean(settings.get('privacy_relay_only')),
    getTorrentLimits: () => settings.get('torrent_limits') ?? {},
    onModelReady: async dl => {
      await Promise.allSettled([
        library.scan().catch(e => log.error('[library] could not rescan after PirateFace download:', e)),
        managedEngine.refresh().catch(e => log.error('[managed-engine] could not rescan after PirateFace download:', e)),
      ]);
      if (dl?.model_id && dl?.path && facade) {
        await facade.onDownloadCompleted(dl).catch(e => log.error('[managed-engine] auto-start after BitTorrent failed:', e));
      }
    },
  });
  await torrentIndex.init();
  const apiKeys = await ApiKeys.open(join(dataDir, 'api-keys.json'));
  // The facade is made before its keyed server, which answers through it.
  let facade = null;
  const keyListener = new KeyListener(() => createKeyServer(facade));
  facade = new NodeFacade({ identity, settings, accounting, registry, network, moderator, licenses, starter, sharing, cashier, cluster, pipeline, groups, loaded, apiKeys, keyListener, transfers, library, managedEngine, torrentIndex, hubUrl, shell });

  // A fingerprint that took time to work out changes the model's id, and a license that was looked up
  // changes what may be shared and sold; peers and the page are then told.
  const reidentify = () => Promise.all([
    facade.refreshEngines().catch(e => log.error('[models] could not refresh engines:', e)),
    library.scan().catch(e => log.error('[library] could not scan models folder:', e)),
  ]);
  const completedDownloads = new Set();
  const onTransferChanged = () => {
    const newlyCompleted = [];
    for (const dl of transfers.list()) {
      if (dl.status === 'completed' && !completedDownloads.has(dl.model_id)) {
        completedDownloads.add(dl.model_id);
        newlyCompleted.push(dl);
      }
    }
    if (newlyCompleted.length) {
      library.scan().catch(e => log.error('[library] could not rescan after download:', e));
      managedEngine.refresh().catch(e => log.error('[managed-engine] could not rescan after download:', e));
      for (const dl of newlyCompleted) {
        facade.onDownloadCompleted(dl).catch(e => log.error('[managed-engine] auto-start failed:', e));
      }
    }
  };
  const syncBitTorrentSeeds = () => facade.syncBitTorrentSeeds();
  const onLibraryChanged = () => {
    managedEngine.refresh().catch(() => {});
    network.republish();
    syncBitTorrentSeeds();
    facade.emit('changed');
  };
  // Beyond loopback, the page and the control API need the token kept in the data directory.
  const controlToken = isLoopbackAddress(host) ? null : await loadOrCreateControlToken(join(dataDir, 'control-token'));
  const server = createHttpServer(facade, { controlToken });
  let closing = null;
  const shutDown = async () => {
    facts.off('changed', reidentify);
    transfers.off('changed', onTransferChanged);
    library.off('changed', onLibraryChanged);
    await facts.close();
    if (server.listening) {
      server.closeAllConnections();
      await new Promise(resolve => server.close(resolve));
    }
    await facade.stop();
    // The process may exit as soon as this resolves.
    await Promise.allSettled([torrentIndex.close(), transfers.close(), accounting.close(), memory.close(), apiKeys.close(), cashier.close(), spotChecks.close(), groups.close()]);
  };
  try {
    facts.on('changed', reidentify);
    transfers.on('changed', onTransferChanged);
    library.on('changed', onLibraryChanged);
    await network.start();
    await Promise.all([facade.refreshEngines(), library.scan(), managedEngine.refresh()]);
    if (settings.get('dht_bootstrap').length > 0) {
      if (!settings.get('privacy_relay_only')) torrentIndex.startBackgroundCrawl();
      torrentIndex.syncIndex().then(() => {
        syncBitTorrentSeeds();
        if (!settings.get('privacy_relay_only')) torrentIndex.startBackgroundCrawl();
      }).catch(() => {});
    }
    syncBitTorrentSeeds();
    await new Promise<void>((resolve, reject) => server.once('error', reject).listen(port, host, resolve));
    if (controlToken !== null) {
      log.info(`[control] listening on ${host}: from another machine, open http://<this machine>:${(server.address() as AddressInfo).port}/?token=${controlToken} once (the token is also in ${join(dataDir, 'control-token')})`);
    }
    // A keyed listener that cannot have its address leaves the rest of the node running; the page says why.
    try {
      await keyListener.listen(settings.get('api_listen'));
    } catch (e) {
      if (e.syscall !== 'listen') throw e;
      log.error(`[api keys] the keyed API is not listening: ${e.message}`);
    }
  } catch (e) {
    await (closing ??= shutDown());
    throw e;
  }
  return {
    facade,
    sidecar: facade,
    url: `http://localhost:${(server.address() as AddressInfo).port}`,
    close: () => (closing ??= shutDown()),
  };
}
