// Multi-peer pipeline-parallel inference cluster (Apple MLX + NVIDIA CUDA + AMD ROCm)
// over µSwarm's authenticated secondary iroh QUIC streams ("SP01").
//
// - Helpers are the owner's paired machines (`own_machines`), a private group's GPUs, or, on the
//   public network, any peer offering its GPU (`cluster/collect-auto-helpers.ts` picks them).
// - Helper side: accepts "SP01" binary QUIC streams from paired peers, verifies the requested
//   model revision exists locally inside allowed folders, spawns a local stage worker on a
//   private Unix socket, and pumps OP_INFO / OP_OPEN / OP_FORWARD / OP_TRUNCATE / OP_CLOSE frames.
// - Head side: probes each paired helper's GPU profile (`OP_INFO`), splits layers proportionally
//   to memory bandwidth/VRAM (`computeLayerSplits`), spawns Stage 0 locally, opens secondary QUIC
//   streams to each remote stage, and exposes a standard local OpenAI-compatible HTTP server
//   (`/v1/models`, `/v1/chat/completions`) that the node's EngineRegistry lists and fingerprints
//   like any other local engine.
// - Designed for monotonic compute scaling:
//   * Multi-stage weighted layer sharding (faster GPUs take more layers).
//   * Head-node speculative drafting + shared-seed local sampling on the final stage + piggybacked
//     `truncate_to` + MXFP8 multi-position wire compression.
//   * Replica-aware pool: when multiple independent pipelines/replicas are active, concurrent
//     requests are routed least-in-flight so total tok/s scales linearly with added GPUs.
//
// This file is the coordinator; the parts live in `cluster/`: the helper side (`helper-host.ts`),
// the head side (`head-coordinator.ts` with `layer-plan.ts`, `remote-stage-opener.ts` and
// `stage-assembly.ts`), a running replica (`pipeline-replica.ts` with `stage-forwarder.ts`,
// `prefill.ts`, `decode-loop.ts`, `speculative-decoding.ts` and `decode-batcher.ts`), the HTTP
// endpoints (`openai-bridge.ts`, `coop-access.ts`), stage workers (`stage-worker.ts`,
// `remote-stage-client.ts`) and failover (`failover.ts`).

import { EventEmitter } from 'node:events';
import { freemem, homedir, totalmem } from 'node:os';
import { join } from 'node:path';

import { ClusterError } from '../cluster/cluster-error.ts';
import { answerCoopStream } from './cluster/coop-access.ts';
import { handleHelperFailover } from './cluster/failover.ts';
import { HeadCoordinator } from './cluster/head-coordinator.ts';
import { HelperHost } from './cluster/helper-host.ts';
import { effectiveModelBytes, isMoeModel } from './cluster/model-dir.ts';
import { startOpenAiBridge } from './cluster/openai-bridge.ts';
import { loadPoolModel, resolveStartOptions } from './cluster/resolve-start-options.ts';
import { withHelperProgress } from './cluster/start-progress.ts';
import type { PipelineProgressMessage } from './cluster/start-progress.ts';
import { DEFAULT_STAGE_SERVER } from './cluster/stage-worker.ts';
import { collectAutoHelpers } from './cluster/collect-auto-helpers.ts';
import { clearShardCache, listCachedShardRepos } from './pipeline-shards.ts';
import { formatGpuNames } from './pipeline-env.ts';
import { COOP_MAGIC, PIPELINE_MAGIC } from './pipeline-wire.ts';
import type { PeerMessage } from '../../shared/protocol/protocol.ts';

export { describeModelDir, isMoeModel } from './cluster/model-dir.ts';
export { findBestPrefixMatch } from './cluster/prefix-cache.ts';
export { bucketPromptWithDecoys, privacyShieldProfile } from './cluster/privacy-shield.ts';
export { validateRemoteShardOrigin, validateRemoteShardPath } from './cluster/remote-shard-paths.ts';
export { buildLocalTpWorkerCommand, DEFAULT_STAGE_SERVER, sanitizedWorkerEnv, spawnStageWorker } from './cluster/stage-worker.ts';
export { aggregateStartProgress } from './cluster/start-progress.ts';
export { ThinkingStreamParser } from './cluster/thinking-stream-parser.ts';

// What a caller asks `start` for: the API body or the CLI options, read field by field
// (camelCase or snake_case) by `resolveStartOptions`.
type StartRequest = Record<string, any>;

const STATUS = { stopped: 'stopped', waiting: 'waiting', starting: 'starting', running: 'running', failed: 'failed' };
// The pool's log: the events kept for `GET /api/pipeline/log` (oldest dropped past this), and the
// newest of them pushed with every state, so that the state stays small.
const LOG_EVENTS = 1000;
const STATE_EVENTS = 50;

// Coordinates both the Helper side (answering "SP01" iroh QUIC streams from paired peers) and the
// Head side (orchestrating 2..N stages + exposing a local OpenAI engine URL to µSwarm).
export class PipelineCluster extends EventEmitter {
  #settings;
  #network;
  #modelsDir;
  #hfCacheDir;
  #workerCommand;
  #envManager;
  // Gate shared with SharingGate so pausing sharing also pauses Public Swarm GPU lending.
  admits = () => true;
  #status = STATUS.stopped;
  #error = null;
  #run = null; // { bridge, replicas, modelInfo, helpers, standbyHelpers, startOpts, failoverCount, recoveryPromise }
  #waiting = null; // { modelInfo, swarm, isGroupScope, startOpts, neededGb, localGb }
  #starting = null; // { model, repo, helpers, phase, progress }
  #startAbort = null; // AbortController for canceling in-flight shard downloads on stop()
  #events = []; // [{ ts, text, tone }] — live status timeline for GPU Pool UI
  #promoting = false;
  #promoteTimer = null;
  #promoteBlockedUntil = 0;
  #recentlyReleased = new Map<string, number>(); // peerId -> ts (wait briefly for busy->false catalog republish on fast model switch)
  #cachedModels = []; // HF repo IDs already having .safetensors shards warm on disk
  #lastStats = null; // { tokens_per_second, first_token_ms, speculative_accept_rate }
  #helping = new Map(); // peerId -> { worker, abort, donePromise, reportPeer, attemptId, start_layer, end_layer, model, backend, device }
  #lastGpuPolicyKey = '';
  #vramTimer: ReturnType<typeof setInterval> | null = null;
  #queue = Promise.resolve();
  #helperHost;
  #head;

  constructor({
    settings,
    network,
    modelsDir = () => '',
    hfCacheDir = join(homedir(), '.cache', 'huggingface', 'hub'),
    workerCommand = null,
    envManager = null,
  }) {
    super();
    this.#settings = settings;
    this.#network = network;
    this.#modelsDir = typeof modelsDir === 'function' ? modelsDir : () => modelsDir;
    this.#hfCacheDir = hfCacheDir;
    this.#workerCommand = workerCommand;
    this.#envManager = envManager;
    this.#lastGpuPolicyKey = this.#gpuPolicyKey();
    this.#envManager?.on('changed', () => {
      this.#network.republish?.();
      this.emit('changed');
    });

    this.#helperHost = new HelperHost({
      settings,
      network,
      admits: () => this.admits(),
      helping: this.#helping,
      emit: event => this.emit(event),
      maxVramMb: (scope: 'own' | 'private' | 'public' = 'private') => this.#maxVramMbForScope(scope),
      visibleDevices: (scope: 'own' | 'private' | 'public' = 'private') => this.#visibleDevicesForScope(scope),
      allowsScope: (scope: 'own' | 'public' | 'private') => this.#allowsLendScope(scope),
      isLocalBusy: (scope: 'own' | 'public' | 'private') => this.#isLocalBusyForScope(scope),
      ramOffload: () => this.#ramOffload(),
      maxShardCacheBytes: () => this.#maxShardCacheBytes(),
      resolveWorkerCommand: options => this.#resolveWorkerCommand(options),
      refreshCachedModels: () => this.#refreshCachedModels(),
      modelsDir: this.#modelsDir,
      hfCacheDir,
      allowLocalTestOrigin: Boolean(workerCommand),
    });
    this.#head = new HeadCoordinator({
      network,
      maxVramMb: () => this.#maxVramMbForScope('local'),
      visibleDevices: () => this.#visibleDevicesForScope('local'),
      ramOffload: () => this.#ramOffload(),
      maxShardCacheBytes: () => this.#maxShardCacheBytes(),
      modelsDir: this.#modelsDir,
      resolveWorkerCommand: options => this.#resolveWorkerCommand(options),
      refreshCachedModels: () => this.#refreshCachedModels(),
      pushEvent: (text, tone) => this.#pushEvent(text, tone),
      emitChanged: () => this.emit('changed'),
      startAbort: () => this.#startAbort,
      getStarting: () => this.#starting,
      setStarting: next => { this.#starting = next; },
      onStats: stats => {
        this.#lastStats = {
          ...(this.#lastStats ?? {}),
          ...stats,
          tokens_per_second: stats.tokens_per_second ?? this.#lastStats?.tokens_per_second ?? null,
        };
        this.emit('changed');
      },
    });

    network.handleStream(PIPELINE_MAGIC, (peerId, stream) => this.handleStream(peerId, stream));
    network.handleStream(COOP_MAGIC, (peerId, stream) => this.#handleCoopStream(peerId, stream));
    network.handle?.('pipeline_progress', (peerId, msg) => this.#onHelperProgress(peerId, msg));
    network.handle?.('pipeline_cancel', (peerId, msg) => this.#onHelperCancel(peerId, msg));
    network.on('gone', peerId => this.#peerGone(peerId));
    network.on('changed', () => this.#maybePromoteWaiting());
    this.#refreshCachedModels().catch(() => {});
    if (this.#envManager?.refreshFreeVram) {
      this.#vramTimer = setInterval(() => {
        if (this.#helping.size > 0 || this.#run || this.#starting) return;
        const helperOn = this.#allowsLendScope('own')
          || (this.#allowsLendScope('public') && Boolean(this.#settings.get('public_network')) && this.admits());
        if (helperOn) this.#envManager.refreshFreeVram().catch(() => {});
      }, 30_000);
      this.#vramTimer.unref?.();
    }
  }

  // A pool head stopped or switched models: abort whatever this machine is loading or serving for it.
  #onHelperCancel(fromPeerId: string, msg: { attempt_id?: string }) {
    const targetAttempt = typeof msg?.attempt_id === 'string' ? msg.attempt_id : '';
    for (const [keyPeer, entry] of this.#helping.entries()) {
      const matchesPeer = keyPeer === fromPeerId || entry.reportPeer === fromPeerId;
      const matchesAttempt = !targetAttempt || (Boolean(entry.attemptId) && entry.attemptId === targetAttempt);
      if (matchesPeer && matchesAttempt) {
        entry.abort?.abort(new Error('Canceled by pool head'));
      }
    }
  }

  // A helper of the start under way reported its shard download / load progress.
  #onHelperProgress(peerId: string, msg: PipelineProgressMessage) {
    if (!this.#starting || this.#starting.attemptId !== msg?.attempt_id) return;
    this.#starting = withHelperProgress(this.#starting, peerId, msg);
    this.emit('changed');
  }

  #maxShardCacheBytes() {
    const gb = Number(this.#settings.get('pipeline_max_shard_cache_gb') ?? 50);
    return Number.isFinite(gb) && gb > 0 ? Math.round(gb * (1024 ** 3)) : 0;
  }

  async #refreshCachedModels() {
    const dirs = [this.#modelsDir?.(), this.#hfCacheDir].filter(Boolean);
    const next = await listCachedShardRepos(dirs, 16);
    const changed = next.length !== this.#cachedModels.length || next.some((v, i) => v !== this.#cachedModels[i]);
    this.#cachedModels = next;
    if (changed) {
      this.#network.republish?.();
      this.emit('changed');
    }
    return next;
  }

  async installEnv() {
    if (!this.#envManager) throw new ClusterError(409, 'Managed GPU runtime is not available');
    return this.#envManager.install();
  }

  async uninstallEnv() {
    if (!this.#envManager) throw new ClusterError(409, 'Managed GPU runtime is not available');
    if (this.#status === STATUS.running || this.#status === STATUS.starting || this.#helping.size > 0) {
      throw new ClusterError(409, 'Stop active pipeline sessions before uninstalling the GPU runtime');
    }
    return this.#envManager.uninstall();
  }

  get url() {
    return this.#status === STATUS.running ? this.#run?.bridge.url ?? null : null;
  }

  engineUrls() {
    const urls = [];
    if (this.url) urls.push(this.url);
    for (const h of this.#helping.values()) {
      if (h.coopBridge?.url) urls.push(h.coopBridge.url);
    }
    return urls;
  }

  engineAt(url) {
    if (!url) return null;
    if (url === this.url && this.#run) {
      const desc = this.#run.replicas[0]?.describe();
      return {
        mode: 'pipeline',
        shielded: Boolean(desc?.shielded),
        helpers: this.#run.helpers.map(peerId => ({ peer_id: peerId })),
        stages: desc?.stages ?? [],
        payout_shares: desc?.payout_shares ?? [],
      };
    }
    for (const [peerId, h] of this.#helping.entries()) {
      if (h.coopBridge?.url === url) {
        return {
          mode: 'pipeline-coop',
          head_peer_id: peerId,
          model: h.model,
          shielded: Boolean(h.shielded),
        };
      }
    }
    return null;
  }

  #pushEvent(text, tone = 'info', emit = true) {
    if (!text) return;
    const last = this.#events.at(-1);
    if (last && last.text === text && last.tone === tone && Date.now() - last.ts < 1500) return;
    this.#events.push({ ts: Date.now(), text: String(text), tone });
    if (this.#events.length > LOG_EVENTS) this.#events.splice(0, this.#events.length - LOG_EVENTS);
    if (emit) this.emit('changed');
  }

  // The whole log as text, oldest first: one line per event, its time in UTC ISO 8601 and its tone.
  log() {
    return this.#events.map(event => `${new Date(event.ts).toISOString()} ${String(event.tone || 'info').toUpperCase().padEnd(5)} ${event.text}`).join('\n') + (this.#events.length ? '\n' : '');
  }

  // Deletes the layer shards cached in this node's models folder (`clearShardCache` in
  // pipeline-shards.ts), keeping those of the model a pool runs, starts or waits to start here and
  // of the models this machine helps a pool with. Pass `repo` to delete only that model's shards.
  async clearShardCache(repo: string | null = null) {
    let targetRepo: string | null = null;
    if (repo !== null && repo !== undefined && String(repo).trim() !== '') {
      const cleaned = String(repo).trim();
      if (cleaned.length > 200 || cleaned.includes('..') || cleaned.includes('\0') || !/^[\w.-]+\/[\w.-]+$/.test(cleaned)) {
        throw new ClusterError(400, 'repo must be a Hugging Face repository id such as org/model');
      }
      targetRepo = cleaned;
    }
    const inUse = [
      this.#run?.replicas[0]?.describe()?.repo,
      this.#starting?.repo,
      this.#waiting?.modelInfo?.repo,
      ...[...this.#helping.values()].map(h => h.model),
    ].filter(Boolean);
    const cleared = await clearShardCache({ modelsDir: this.#modelsDir(), hfCacheDir: this.#hfCacheDir, keepRepos: inUse, repo: targetRepo });
    if (cleared.removed.length) {
      this.#pushEvent(
        targetRepo
          ? `Deleted cached shards for ${targetRepo} from disk`
          : `Cleared the shard cache: ${cleared.removed.length} cached model${cleared.removed.length === 1 ? '' : 's'} deleted`,
        'info',
        false,
      );
    }
    await this.#refreshCachedModels();
    this.emit('changed');
    return cleared;
  }

  #maxVramMb() {
    const gb = Number(this.#settings.get('pipeline_max_vram_gb') || 0);
    return Number.isFinite(gb) && gb > 0 ? Math.round(gb * 1024) : 0;
  }

  #visibleDevices() {
    return String(this.#settings.get('pipeline_gpu_devices') || '').trim();
  }

  #gpuConfigs(): Record<string, { use?: boolean; lend?: 'off' | 'own' | 'private' | 'public'; max_vram_gb?: number }> {
    const raw = this.#settings.get('pipeline_gpu_configs');
    return raw && typeof raw === 'object' && !Array.isArray(raw) ? raw : {};
  }

  #hasGpuConfigs() {
    return Object.keys(this.#gpuConfigs()).length > 0;
  }

  #gpuPolicyKey() {
    return JSON.stringify([this.#visibleDevices(), this.#gpuConfigs()]);
  }

  #allowsLendScope(scope: 'own' | 'public' | 'private') {
    if (this.#hasGpuConfigs()) {
      const cfgs = Object.values(this.#gpuConfigs());
      if (scope === 'public') return cfgs.some(c => c?.lend === 'public');
      if (scope === 'private') return cfgs.some(c => c?.lend === 'private' || c?.lend === 'public');
      return cfgs.some(c => c?.lend === 'own' || c?.lend === 'private' || c?.lend === 'public');
    }
    if (scope === 'public') return Boolean(this.#settings.get('pipeline_public_helper'));
    if (scope === 'private') return Boolean(this.#settings.get('pipeline_helper') || this.#settings.get('pipeline_public_helper'));
    return Boolean(this.#settings.get('pipeline_own_helper') || this.#settings.get('pipeline_helper') || this.#settings.get('pipeline_public_helper'));
  }

  #selectedGpusForScope(scope: 'local' | 'own' | 'private' | 'public') {
    const gpus = this.#envManager?.state()?.gpus;
    if (!Array.isArray(gpus) || gpus.length === 0) return null;
    if (this.#hasGpuConfigs()) {
      const cfgs = this.#gpuConfigs();
      const picked = gpus.filter(g => {
        const c = cfgs[String(g.index)];
        if (scope === 'local') return c?.use !== false;
        if (scope === 'public') return c?.lend === 'public';
        if (scope === 'private') return c?.lend === 'private' || c?.lend === 'public';
        return c?.lend === 'own' || c?.lend === 'private' || c?.lend === 'public';
      });
      return picked;
    }
    if (gpus.length <= 1) return null;
    const raw = this.#visibleDevices();
    if (!raw) return null;
    const want = new Set(raw.split(',').map(s => Number.parseInt(s.trim(), 10)).filter(n => Number.isFinite(n) && n >= 0));
    if (!want.size) return null;
    const picked = gpus.filter(g => want.has(Number(g.index)));
    if (!picked.length || picked.length === gpus.length) return null;
    return picked;
  }

  #isLocalBusyForScope(scope: 'own' | 'private' | 'public') {
    if (!this.#run && !this.#starting) return false;
    if (!this.#hasGpuConfigs()) return true;
    const localGpus = this.#selectedGpusForScope('local');
    const lendGpus = this.#selectedGpusForScope(scope);
    if (!localGpus || !lendGpus || !localGpus.length || !lendGpus.length) return true;
    const localIdx = new Set(localGpus.map(g => Number(g.index)));
    return lendGpus.some(g => localIdx.has(Number(g.index)));
  }

  #advertisedCachedModels(forOwn: boolean) {
    if (forOwn) return this.#cachedModels;
    const raw = this.#settings.get('pipeline_helper_models');
    const allow = Array.isArray(raw) ? raw.map(m => String(m).trim().toLowerCase()).filter(Boolean) : [];
    if (!allow.length) return this.#cachedModels;
    return this.#cachedModels.filter(r => allow.includes(String(r).trim().toLowerCase()));
  }

  #visibleDevicesForScope(scope: 'local' | 'own' | 'private' | 'public') {
    const envGpus = this.#envManager?.state()?.gpus;
    if (this.#hasGpuConfigs() && Array.isArray(envGpus) && envGpus.length > 0) {
      const picked = this.#selectedGpusForScope(scope) ?? [];
      if (!picked.length || picked.length === envGpus.length) return '';
      return picked.map(g => String(g.index)).join(',');
    }
    if (this.#hasGpuConfigs()) {
      const entries = Object.entries(this.#gpuConfigs()).filter(([, c]) => (
        scope === 'local'
          ? c?.use !== false
          : scope === 'public'
            ? c?.lend === 'public'
            : scope === 'private'
              ? (c?.lend === 'private' || c?.lend === 'public')
              : (c?.lend === 'own' || c?.lend === 'private' || c?.lend === 'public')
      ));
      return entries.map(([idx]) => idx).join(',');
    }
    return this.#visibleDevices();
  }

  #maxVramMbForScope(scope: 'local' | 'own' | 'private' | 'public') {
    const globalCap = this.#maxVramMb();
    if (!this.#hasGpuConfigs()) return globalCap;
    const cfgs = this.#gpuConfigs();
    const picked = this.#selectedGpusForScope(scope);
    if (!picked || !picked.length) return globalCap;
    let hasPerCardCap = false;
    let sumMb = 0;
    for (const g of picked) {
      const c = cfgs[String(g.index)];
      const cardCapGb = Number(c?.max_vram_gb || 0);
      const cardMb = Number(g.vram_mb || 0);
      if (cardCapGb > 0) {
        hasPerCardCap = true;
        const capMb = Math.round(cardCapGb * 1024);
        sumMb += cardMb > 0 ? Math.min(capMb, cardMb) : capMb;
      } else {
        sumMb += cardMb;
      }
    }
    if (!hasPerCardCap) return globalCap;
    return globalCap > 0 ? Math.min(globalCap, sumMb) : sumMb;
  }

  #advertisedLabel(scope: 'local' | 'own' | 'private' | 'public' = 'local') {
    const env = this.#envManager?.state();
    const picked = this.#selectedGpusForScope(scope);
    if (!picked || !picked.length || (Array.isArray(env?.gpus) && picked.length === env.gpus.length)) {
      return env?.label || 'GPU';
    }
    const names = formatGpuNames(picked.map(g => g.name));
    if (env?.profile === 'cuda') return `NVIDIA CUDA (${names})`;
    if (env?.profile === 'rocm') return `AMD ROCm (${names})`;
    return names || env?.label || 'GPU';
  }

  #ramOffload() {
    return this.#settings.get('pipeline_ram_offload') !== false;
  }

  #advertisedOffloadRamMb() {
    if (process.platform === 'darwin' && process.arch === 'arm64') return 0;
    if (!this.#ramOffload()) return 0;
    return Math.floor(freemem() / (1024 * 1024));
  }

  #advertisedVramMb(scope: 'local' | 'own' | 'private' | 'public' = 'local') {
    const cap = this.#maxVramMbForScope(scope);
    if (process.platform === 'darwin') {
      const totalMb = Math.floor(totalmem() / (1024 * 1024));
      if (cap > 0) return Math.min(cap, Math.floor(totalMb * 0.90));
      return Math.floor(totalMb * 0.75);
    }
    const env = this.#envManager?.state();
    const picked = this.#selectedGpusForScope(scope);
    const detected = picked
      ? picked.reduce((sum, g) => sum + Number(g.vram_mb || 0), 0)
      : Number(env?.vram_mb || 0);
    // When idle (not currently holding our own GPU Pool session), prefer live free VRAM so another
    // resident engine (Radiance, vLLM, Ollama) isn't over-advertised to GPU Pool peers.
    const rawFreeMb = picked
      ? picked.reduce((sum, g) => sum + Number(g.free_vram_mb ?? g.vram_mb ?? 0), 0)
      : (typeof env?.free_vram_mb === 'number' ? env.free_vram_mb : null);
    const freeMb = this.#helping.size === 0 && rawFreeMb !== null ? rawFreeMb : null;
    const avail = freeMb !== null ? Math.min(detected || freeMb, freeMb) : detected;
    if (cap > 0) return avail > 0 ? Math.min(cap, avail) : cap;
    return avail;
  }

  #seekingInfoFor(forPublic: boolean, peerId: string | null = null) {
    const w = this.#waiting;
    const repo = typeof w?.modelInfo?.repo === 'string' ? w.modelInfo.repo.trim() : '';
    if (!w || !repo || !/^[\w.-]+\/[\w.-]+$/.test(repo)) return null;
    const swarm = w.swarm || 'auto';
    if (forPublic) {
      if ((swarm !== 'public' && swarm !== 'auto') || !this.#settings.get('public_network')) return null;
    } else if (peerId) {
      const isOwn = this.#settings.get('own_machines').includes(peerId);
      if (swarm === 'private') {
        if (!isOwn) return null;
      } else if (swarm !== 'public' && swarm !== 'auto') {
        if (!this.#network.sharesGroupWith?.(peerId, swarm)) return null;
      } else if (!this.#settings.get('public_network') && !isOwn && !this.#network.sharesGroupWith?.(peerId)) {
        return null;
      }
    }
    return {
      model: repo,
      needed_gb: Math.max(0, Math.round(Number(w.neededGb) || 0)),
      have_gb: Math.max(0, Math.round(Number(w.localGb) || 0)),
    };
  }

  publicPoolInfo() {
    const seeking = this.#seekingInfoFor(true);
    const lendingPublic = Boolean(this.#allowsLendScope('public') && this.#settings.get('public_network') && this.admits());
    if (!lendingPublic && !seeking) return null;
    const env = this.#envManager?.state();
    return {
      public: lendingPublic,
      private: false,
      label: this.#advertisedLabel('public'),
      backend: env?.profile || 'auto',
      vram_mb: lendingPublic ? this.#advertisedVramMb('public') : 0,
      busy: lendingPublic ? (this.#helping.size > 0 || this.#isLocalBusyForScope('public')) : false,
      cached_models: lendingPublic ? this.#advertisedCachedModels(false) : [],
      ...(seeking ? { seeking } : {}),
    };
  }

  poolInfoForPeer(peerId) {
    const pub = this.publicPoolInfo();
    const seeking = this.#seekingInfoFor(false, peerId);
    const isOwn = peerId && this.#settings.get('own_machines').includes(peerId);
    const inGroup = peerId && Boolean(this.#network.sharesGroupWith?.(peerId));
    const peerScope: 'own' | 'private' | null = isOwn ? 'own' : inGroup ? 'private' : null;
    // When per-GPU configs assign extra cards to My Devices or Friends beyond Public, advertise the
    // full scope-appropriate card set to own/group peers.
    if (pub && !(this.#hasGpuConfigs() && peerScope)) {
      return seeking && !pub.seeking ? { ...pub, seeking } : pub;
    }
    const lendingPrivate = Boolean(peerScope && this.#allowsLendScope(peerScope) && this.admits());
    if (!lendingPrivate && !seeking) return pub ? (seeking && !pub.seeking ? { ...pub, seeking } : pub) : null;
    const env = this.#envManager?.state();
    const adScope = peerScope ?? 'private';
    return {
      public: Boolean(pub?.public),
      private: lendingPrivate,
      label: this.#advertisedLabel(adScope),
      backend: env?.profile || 'auto',
      vram_mb: lendingPrivate ? this.#advertisedVramMb(adScope) : 0,
      busy: lendingPrivate ? (this.#helping.size > 0 || this.#isLocalBusyForScope(adScope)) : false,
      cached_models: lendingPrivate ? this.#advertisedCachedModels(Boolean(isOwn)) : [],
      ...(seeking ? { seeking } : {}),
    };
  }

  state() {
    const firstReplica = this.#run?.replicas[0]?.describe() ?? null;
    const w = this.#waiting;
    return {
      status: this.#status,
      error: this.#error,
      url: this.url,
      swarm: this.#run?.swarm ?? w?.swarm ?? (this.#settings.get('pipeline_swarm') || 'auto'),
      waiting: w ? {
        model: w.modelInfo.modelName,
        swarm: w.swarm,
        needed_gb: w.neededGb,
        local_gb: Math.max(1, Math.round((this.#advertisedVramMb() || 16384) / 1024)),
      } : null,
      starting: this.#starting ? {
        model: this.#starting.model,
        repo: this.#starting.repo,
        helpers: this.#starting.helpers,
        phase: this.#starting.phase,
        attemptId: this.#starting.attemptId,
        num_layers: this.#starting.num_layers,
        helperStates: this.#starting.helperStates ? { ...this.#starting.helperStates } : {},
        planned_stages: Array.isArray(this.#starting.planned_stages) ? this.#starting.planned_stages.map(s => ({ ...s })) : [],
        progress: this.#starting.progress ? { ...this.#starting.progress } : null,
        head_progress: this.#starting.head_progress ? { ...this.#starting.head_progress } : null,
      } : null,
      events: this.#events.slice(-STATE_EVENTS),
      // How many events the whole log holds (`log()`), of which `events` are the newest.
      events_total: this.#events.length,
      max_vram_gb: Number(this.#settings.get('pipeline_max_vram_gb') || 0),
      max_shard_cache_gb: Number(this.#settings.get('pipeline_max_shard_cache_gb') ?? 50),
      ram_offload: this.#ramOffload(),
      cached_models: [...this.#cachedModels],
      system_memory_gb: Math.round(totalmem() / (1024 ** 3)),
      unified_memory: process.platform === 'darwin' && process.arch === 'arm64',
      model: firstReplica?.model ?? w?.modelInfo.modelName ?? this.#starting?.model ?? null,
      model_name: firstReplica?.model ?? w?.modelInfo.modelName ?? this.#starting?.model ?? null,
      repo: firstReplica?.repo ?? w?.modelInfo.repo ?? this.#starting?.repo ?? null,
      revision: firstReplica?.revision ?? w?.modelInfo.revision ?? null,
      speculative: Boolean(firstReplica?.speculative),
      speculative_mode: firstReplica?.speculative_mode ?? 'off',
      ring_chained: Boolean(firstReplica?.ring_chained),
      direct_transport: Boolean(firstReplica?.direct_transport),
      shielded: Boolean(firstReplica?.shielded),
      all_cloud: Boolean(firstReplica?.all_cloud),
      symmetric_access: Boolean(this.#run?.symmetricAccess),
      payout_shares: firstReplica?.payout_shares ?? [],
      ring_rtt_ms: firstReplica?.ring_rtt_ms ?? null,
      wire_dtype: firstReplica?.wire_dtype ?? null,
      tuner: firstReplica?.tuner ?? null,
      failover_count: this.#run?.failoverCount ?? 0,
      replicas: this.#run?.replicas.length ?? 0,
      stages: firstReplica?.stages ?? [],
      metrics: this.#lastStats,
      env: this.#envManager?.state() ?? null,
      helping: [...this.#helping.entries()].map(([peer_id, h]) => ({
        peer_id,
        model: h.model,
        start_layer: h.start_layer,
        end_layer: h.end_layer,
        backend: h.backend,
        device: h.device,
        shielded: Boolean(h.shielded),
        coop_url: h.coopBridge?.url ?? null,
      })),
    };
  }

  // Head side: answers "SP02" (COOP_MAGIC) chat streams from helpers contributing layers to our
  // active pipeline so every contributor automatically gets full access to chat with the pooled model!
  async #handleCoopStream(peerId, stream) {
    await answerCoopStream({
      peerId,
      stream,
      run: this.#run && this.#status === STATUS.running ? this.#run : null,
      ownMachines: () => this.#settings.get('own_machines'),
    });
  }

  async #resolveWorkerCommand({ autoInstall = false } = {}) {
    if (this.#workerCommand) return this.#workerCommand;
    const explicit = this.#settings.get('pipeline_python');
    if (explicit) return [explicit, DEFAULT_STAGE_SERVER];
    if (this.#envManager) {
      if (this.#envManager.ready) return [this.#envManager.pythonPath, DEFAULT_STAGE_SERVER];
      if (autoInstall) {
        const py = await this.#envManager.ensureInstalled();
        return [py, DEFAULT_STAGE_SERVER];
      }
    }
    const py = process.platform === 'win32' ? 'python' : 'python3';
    return [py, DEFAULT_STAGE_SERVER];
  }

  // Helper side: handles an inbound "SP01" binary QUIC stream from an authenticated peer.
  async handleStream(peerId, stream) {
    await this.#helperHost.handleStream(peerId, stream);
  }

  start(opts: StartRequest = {}) {
    return this.#serially(() => this.#start(opts));
  }

  stop() {
    const cancelTargets = new Set<string>([
      ...(this.#starting?.helpers ?? []),
      ...(this.#run?.helpers ?? []),
    ]);
    const cancelAttempt = this.#starting?.attemptId || '';
    const now = Date.now();
    for (const peerId of cancelTargets) {
      this.#recentlyReleased.set(peerId, now);
      this.#network.sendTo?.(peerId, { type: 'pipeline_cancel', attempt_id: cancelAttempt } satisfies PeerMessage<'pipeline_cancel'>);
    }
    this.#startAbort?.abort(new Error('Stopped by user'));
    return this.#serially(async () => {
      const hadHead = this.#status !== 'stopped' || Boolean(this.#run) || Boolean(this.#starting) || Boolean(this.#waiting);
      await this.#stopNow(null);
      if (!hadHead && this.#helping.size > 0) {
        await this.stopHelping();
      }
    });
  }

  // Drops every active helper session (aborting in-flight shard downloads, closing streams, and stopping workers).
  async stopHelping(peerId?: string) {
    const entries = peerId
      ? (this.#helping.has(peerId) ? [[peerId, this.#helping.get(peerId)]] : [])
      : [...this.#helping.entries()];
    if (!entries.length) return;
    let closedBridge = false;
    for (const [id, entry] of entries) {
      this.#helping.delete(id);
      try { entry.abort?.abort(new Error('Stopped by user')); } catch {}
      if (entry.coopBridge) {
        await entry.coopBridge.close().catch(() => {});
        closedBridge = true;
      }
      await entry.worker?.stop?.().catch?.(() => {});
    }
    if (closedBridge) this.emit('engines');
    this.emit('changed');
  }

  async settingsChanged() {
    const own = this.#settings.get('own_machines');
    const ownHelperOn = this.#allowsLendScope('own');
    const privateHelperOn = this.#allowsLendScope('private') && this.admits();
    const publicHelperOn = this.#allowsLendScope('public') && Boolean(this.#settings.get('public_network')) && this.admits();
    if ((ownHelperOn || privateHelperOn || publicHelperOn) && this.#helping.size === 0) {
      this.#envManager?.refreshFreeVram?.().catch(() => {});
    }
    // Seamlessly auto-provision the isolated GPU runtime in the background the moment helper mode is enabled.
    if ((ownHelperOn || privateHelperOn || publicHelperOn) && !this.#workerCommand && !this.#settings.get('pipeline_python') && this.#envManager && this.#envManager.state().status === 'idle') {
      this.#envManager.install().catch(() => {});
    }
    const nextPolicy = this.#gpuPolicyKey();
    if (nextPolicy !== this.#lastGpuPolicyKey) {
      this.#lastGpuPolicyKey = nextPolicy;
      if (this.#helping.size > 0) {
        await this.stopHelping();
      }
    }
    const rawAllowedModels = this.#settings.get('pipeline_helper_models');
    const allowedModels = Array.isArray(rawAllowedModels)
      ? rawAllowedModels.map(m => String(m).trim().toLowerCase()).filter(Boolean)
      : [];
    for (const [peerId, entry] of [...this.#helping.entries()]) {
      const isOwnPeer = own.includes(peerId);
      const isFriendPeer = !isOwnPeer && Boolean(this.#network.sharesGroupWith?.(peerId));
      const scopeAllowed = isOwnPeer
        ? ownHelperOn
        : isFriendPeer
          ? privateHelperOn
          : publicHelperOn;
      const modelAllowed = isOwnPeer
        || allowedModels.length === 0
        || !entry.model
        || allowedModels.includes(String(entry.model).trim().toLowerCase());
      if (!scopeAllowed || !modelAllowed) {
        this.#helping.delete(peerId);
        try { entry.abort?.abort(new Error(scopeAllowed ? 'Model no longer allowed by GPU owner' : 'GPU lending disabled')); } catch {}
        if (entry.coopBridge) {
          await entry.coopBridge.close().catch(() => {});
          this.emit('engines');
        }
        await entry.worker.stop().catch(() => {});
        this.emit('changed');
      }
    }
    if (this.#run) {
      const helpers = this.#settings.get('pipeline_helpers');
      const allowPublic = Boolean(this.#run.usedPublicSwarm) && Boolean(this.#settings.get('public_network'));
      const disallowed = this.#run.helpers.some(peerId => {
        if (own.includes(peerId)) return helpers.length > 0 && !helpers.includes(peerId);
        return !allowPublic;
      });
      if (disallowed) await this.stop();
    }
  }

  async #peerGone(peerId) {
    const helping = this.#helping.get(peerId);
    if (helping) {
      this.#helping.delete(peerId);
      if (helping.coopBridge) {
        await helping.coopBridge.close().catch(() => {});
        this.emit('engines');
      }
      await helping.worker.stop().catch(() => {});
      this.emit('changed');
    }
    if (this.#run?.helpers.includes(peerId)) {
      await this.#serially(() => this.#handleHelperFailover(peerId));
    }
  }

  async #handleHelperFailover(failedPeerId) {
    await handleHelperFailover({
      run: this.#run,
      failedPeerId,
      network: this.#network,
      currentRun: () => this.#run,
      buildReplicas: opts => this.#head.buildReplicas(opts),
      stopNow: reason => this.#stopNow(reason),
      emitChanged: () => this.emit('changed'),
    });
  }

  #serially(task) {
    const run = this.#queue.then(task);
    this.#queue = run.then(() => {}, () => {});
    return run;
  }

  #maybePromoteWaiting() {
    if (!this.#waiting || this.#promoting || this.#run) return;
    if (Date.now() < this.#promoteBlockedUntil) return;
    const w0 = this.#waiting;
    const found = collectAutoHelpers({ settings: this.#settings, network: this.#network, swarmScope: w0.swarm, targetRepo: w0.modelInfo?.repo ?? w0.modelInfo?.modelName });
    if (!found.length) return;
    // When multiple cloud GPUs connect in the same discovery burst, wait briefly (~2s) if
    // the first GPU alone doesn't cover the model's VRAM yet so sibling GPUs can join the split.
    const helperVramGb = found.reduce((sum, peerId) => {
      const info = this.#network.gpuPoolInfoOf?.(peerId)
        ?? (this.#network.publicGpuPoolPeers?.() ?? []).find(p => p.peer_id === peerId)?.gpu_pool;
      return sum + Math.round((Number(info?.vram_mb) || 24576) / 1024);
    }, 0);
    const availGb = w0.startOpts?.allCloud ? helperVramGb : ((w0.localGb || 0) + helperVramGb);
    const minFitGb = Math.max(1, Math.ceil((w0.neededGb || 0) * 0.55));
    if (availGb < minFitGb && !this.#promoteTimer) {
      this.#promoteTimer = setTimeout(() => {
        this.#promoteTimer = null;
        this.#runPromoteWaiting();
      }, 2000);
      this.#promoteTimer.unref?.();
      return;
    }
    if (availGb >= minFitGb && this.#promoteTimer) {
      clearTimeout(this.#promoteTimer);
      this.#promoteTimer = null;
    }
    if (this.#promoteTimer) return;
    this.#runPromoteWaiting();
  }

  #runPromoteWaiting() {
    if (!this.#waiting || this.#promoting || this.#run) return;
    if (Date.now() < this.#promoteBlockedUntil) return;
    const found = collectAutoHelpers({ settings: this.#settings, network: this.#network, swarmScope: this.#waiting.swarm, targetRepo: this.#waiting.modelInfo?.repo ?? this.#waiting.modelInfo?.modelName });
    if (!found.length) return;
    this.#promoting = true;
    this.#serially(async () => {
      try {
        const w = this.#waiting;
        if (!w || this.#run) return;
        let helpers = collectAutoHelpers({ settings: this.#settings, network: this.#network, swarmScope: w.swarm, targetRepo: w.modelInfo?.repo ?? w.modelInfo?.modelName });
        if (!helpers.length) return;
        const standbyHelpers = [];
        if (!w.startOpts.stagesPerReplica && helpers.length > 4) {
          standbyHelpers.push(...helpers.slice(4));
          helpers = helpers.slice(0, 4);
        }
        const own = this.#settings.get('own_machines');
        const hasPublicHelper = helpers.some(peerId => !own.includes(peerId));
        const allCloud = Boolean(w.startOpts.allCloud);
        const shielded = allCloud ? false : (hasPublicHelper ? true : w.startOpts.shielded);
        this.#waiting = null;
        this.#starting = { model: w.modelInfo.modelName, repo: w.modelInfo.repo ?? null, helpers: [...helpers], phase: 'probing', progress: null };
        this.#startAbort = new AbortController();
        this.#status = STATUS.starting;
        this.#error = null;
        this.emit('changed');
        try {
          await this.#launchRun({
            modelInfo: w.modelInfo,
            swarmScope: w.swarm,
            helpers,
            standbyHelpers,
            hasPublicHelper,
            startOpts: { ...w.startOpts, shielded },
          });
        } catch (err) {
          const aborted = this.#startAbort?.signal?.aborted;
          this.#starting = null;
          if (aborted) {
            this.#waiting = null;
            this.#status = STATUS.stopped;
            this.#error = null;
            this.#pushEvent('Start canceled.', 'info', false);
          } else {
            // Helper dropped mid-handshake: keep the swarm open in waiting state with short backoff.
            this.#promoteBlockedUntil = Date.now() + 2500;
            this.#waiting = w;
            this.#status = STATUS.waiting;
            this.#error = null;
          }
          this.emit('changed');
        } finally {
          this.#startAbort = null;
        }
      } finally {
        this.#promoting = false;
      }
    }).catch(() => {});
  }

  async #launchRun({ modelInfo, swarmScope, helpers, standbyHelpers, hasPublicHelper, startOpts }) {
    const { replicas, activeHelpers } = await this.#head.buildReplicas({ ...startOpts, helpers, modelInfo });
    const runObj = {
      bridge: null,
      replicas,
      modelInfo,
      swarm: swarmScope,
      helpers: activeHelpers,
      usedPublicSwarm: hasPublicHelper,
      standbyHelpers: [...standbyHelpers],
      startOpts,
      symmetricAccess: Boolean(startOpts.symmetricAccess),
      failoverCount: 0,
      recoveryPromise: null,
    };
    const bridge = await startOpenAiBridge({
      modelInfo,
      getReplicas: () => runObj.replicas,
      awaitRecovery: async () => {
        if (!runObj.recoveryPromise) await new Promise(r => setTimeout(r, 80));
        return runObj.recoveryPromise ? await runObj.recoveryPromise : false;
      },
    });
    runObj.bridge = bridge;
    this.#run = runObj;
    this.#waiting = null;
    this.#starting = null;
    this.#status = STATUS.running;
    this.#error = null;
    const readyDesc = replicas[0]?.describe();
    const specLabel = readyDesc?.speculative_mode && readyDesc.speculative_mode !== 'off' ? ` · ${readyDesc.speculative_mode.toUpperCase()}` : '';
    const ringLabel = readyDesc?.direct_transport ? ' · Direct TLS 1.3' : readyDesc?.ring_chained ? ' · Ring QUIC' : '';
    this.#pushEvent(`Ready · ${modelInfo.modelName} live across ${readyDesc?.stages?.length ?? 1} stages${ringLabel}${specLabel}`, 'ok', false);
    this.emit('engines');
    this.emit('changed');
    return this.state();
  }

  async #start(opts: StartRequest = {}) {
    if (this.#run || this.#waiting) throw new ClusterError(409, 'Pipeline cluster is already running');
    await this.#envManager?.refreshFreeVram?.().catch(() => {});
    const { modelDir, swarmScope, isGroupScope, helpers, standbyHelpers, hasPublicHelper, shardOrigin, startOpts } = await resolveStartOptions({
      opts,
      settings: this.#settings,
      network: this.#network,
      recentlyReleased: this.#recentlyReleased,
    });
    const modelInfo = await loadPoolModel({ modelDir, revision: opts.revision, modelsDir: this.#modelsDir, hfCacheDir: this.#hfCacheDir, shardOrigin });
    const { allCloud, quantizeBits } = startOpts;

    // Solo / Seed-first swarm support:
    // If no remote helper GPUs are online yet (or wait_for_helpers is explicitly set), NEVER dead-end:
    // - If the model fits in this device's memory budget, boot immediately as a 1-node local swarm.
    // - If the model is too large for this device alone, open the swarm in `waiting` state and
    //   advertise `gpu_pool.seeking` to peers so they see it in GPU Pool and auto-launch when enough GPUs join!
    if (helpers.length === 0 || opts.wait_for_helpers) {
      const localMb = allCloud ? 0 : (this.#advertisedVramMb() || 16384);
      const helperMb = helpers.reduce((sum, pid) => sum + Math.max(0, Number(this.#network.gpuPoolInfoOf?.(pid)?.vram_mb) || 0), 0);
      const baseVramBudgetBytes = Math.round((localMb + helperMb) * 1024 * 1024 * 0.90);
      const offloadRamMb = !allCloud && isMoeModel(modelInfo) ? this.#advertisedOffloadRamMb() : 0;
      const localBudgetBytes = baseVramBudgetBytes + Math.round(offloadRamMb * 1024 * 1024 * 0.75);
      // When MoE RAM offload is available and quantization is Auto (0), auto-INT4 halves expert weight bytes.
      const neededBytes = effectiveModelBytes(modelInfo, quantizeBits || (offloadRamMb > 0 ? 4 : 0));
      const fitsLocally = !allCloud && !opts.wait_for_helpers && (neededBytes === 0 || neededBytes <= localBudgetBytes);
      if (!fitsLocally) {
        this.#waiting = {
          modelInfo,
          swarm: swarmScope,
          isGroupScope,
          startOpts,
          neededGb: Math.max(1, Math.ceil(neededBytes / (1024 ** 3))),
          localGb: Math.max(0, Math.round((localMb + helperMb) / 1024)),
        };
        this.#status = STATUS.waiting;
        this.#error = null;
        this.#pushEvent(`Swarm open for ${modelInfo.modelName} (~${this.#waiting.neededGb} GB needed, ${this.#waiting.localGb} GB ready) — waiting for helper GPUs`, 'warn', false);
        this.emit('changed');
        return this.state();
      }
    }

    this.#starting = { model: modelInfo.modelName, repo: modelInfo.repo ?? null, helpers: [...helpers], phase: 'probing', progress: null };
    this.#startAbort = new AbortController();
    this.#status = STATUS.starting;
    this.#error = null;
    this.#lastStats = null;
    this.#pushEvent(`Starting ${modelInfo.modelName} (${helpers.length ? `${helpers.length} helper${helpers.length === 1 ? '' : 's'}` : 'local GPU'})…`, 'info', false);
    this.emit('changed');

    try {
      return await this.#launchRun({ modelInfo, swarmScope, helpers, standbyHelpers, hasPublicHelper, startOpts });
    } catch (err) {
      const aborted = this.#startAbort?.signal?.aborted;
      this.#starting = null;
      this.#status = aborted ? STATUS.stopped : STATUS.failed;
      this.#error = aborted ? null : err.message;
      this.#pushEvent(aborted ? 'Start canceled.' : `Failed: ${err.message}`, aborted ? 'info' : 'err', false);
      this.emit('changed');
      if (!aborted) throw err;
      return this.state();
    } finally {
      this.#startAbort = null;
    }
  }

  async #stopNow(reason) {
    if (this.#promoteTimer) { clearTimeout(this.#promoteTimer); this.#promoteTimer = null; }
    const run = this.#run;
    this.#run = null;
    this.#waiting = null;
    this.#starting = null;
    if (run) {
      await run.bridge.close().catch(() => {});
      await Promise.allSettled(run.replicas.map(r => r.stop()));
    }
    const wasRunning = this.#status === STATUS.running;
    const prevStatus = this.#status;
    this.#status = reason ? STATUS.failed : STATUS.stopped;
    this.#error = reason;
    if (reason) this.#pushEvent(`Stopped: ${reason}`, 'err', false);
    else if (prevStatus !== STATUS.stopped) this.#pushEvent('GPU Pool stopped.', 'info', false);
    if (wasRunning || run) this.emit('engines');
    this.emit('changed');
  }

  async stopAll() {
    if (this.#vramTimer) {
      clearInterval(this.#vramTimer);
      this.#vramTimer = null;
    }
    await this.stop();
    const nextPolicy = this.#gpuPolicyKey();
    if (nextPolicy !== this.#lastGpuPolicyKey) {
      this.#lastGpuPolicyKey = nextPolicy;
      if (this.#helping.size > 0) {
        await this.stopHelping();
      }
    }
    for (const [peerId, entry] of [...this.#helping.entries()]) {
      this.#helping.delete(peerId);
      if (entry.coopBridge) await entry.coopBridge.close().catch(() => {});
      await entry.worker.stop().catch(() => {});
    }
  }
}
