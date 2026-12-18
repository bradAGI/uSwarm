// Head side: builds the replicas of a pipeline. For each replica it spawns Stage 0 locally, probes
// each helper's GPU profile (`OP_INFO`), plans the layer split, loads the head's and the helpers'
// layers in parallel (downloading only the shards each needs), and wires the stages together.

import { randomUUID } from 'node:crypto';
import { isAbsolute } from 'node:path';

import { ClusterError } from '../../cluster/cluster-error.ts';
import { OP_FORWARD, OP_INFO, OP_OPEN } from '../pipeline-wire.ts';
import { enforceShardDiskCap, ensureStageShards } from '../pipeline-shards.ts';
import { extractHost } from './direct-hosts.ts';
import { planLayers, planReplicas } from './layer-plan.ts';
import { effectiveModelBytes, isMoeModel } from './model-dir.ts';
import { PipelineReplica } from './pipeline-replica.ts';
import { openRemoteStages } from './remote-stage-opener.ts';
import { RemoteStageClient } from './remote-stage-client.ts';
import { assembleStages } from './stage-assembly.ts';
import { StartProgress } from './start-progress.ts';
import { spawnStageWorker } from './stage-worker.ts';

export class HeadCoordinator {
  #network;
  #maxVramMb;
  #visibleDevices;
  #ramOffload;
  #maxShardCacheBytes;
  #modelsDir;
  #resolveWorkerCommand;
  #refreshCachedModels;
  #pushEvent;
  #emitChanged;
  #startAbort;
  #getStarting;
  #setStarting;
  #onStats;

  // Everything but `network` reads or changes the cluster's own state: `startAbort()` is the
  // AbortController of the start under way (or null), `getStarting()` / `setStarting(next)` its
  // `starting` state, and `onStats(stats)` takes each replica's figures after a generation.
  constructor({ network, maxVramMb, visibleDevices = () => '', ramOffload = () => true, maxShardCacheBytes, modelsDir, resolveWorkerCommand, refreshCachedModels, pushEvent, emitChanged, startAbort, getStarting, setStarting, onStats }) {
    this.#network = network;
    this.#maxVramMb = maxVramMb;
    this.#visibleDevices = visibleDevices;
    this.#ramOffload = ramOffload;
    this.#maxShardCacheBytes = maxShardCacheBytes;
    this.#modelsDir = modelsDir;
    this.#resolveWorkerCommand = resolveWorkerCommand;
    this.#refreshCachedModels = refreshCachedModels;
    this.#pushEvent = pushEvent;
    this.#emitChanged = emitChanged;
    this.#startAbort = startAbort;
    this.#getStarting = getStarting;
    this.#setStarting = setStarting;
    this.#onStats = onStats;
  }

  // Resolves to { replicas, activeHelpers }; on failure closes whatever it opened and throws a ClusterError.
  async buildReplicas({
    helpers,
    modelInfo,
    draftDir,
    backend,
    wireDtype,
    speculativeMode,
    explicitSplit,
    stagesPerReplica,
    quantizeBits,
    directRing,
    directTransport,
    shielded,
    allCloud = false,
    privacyShield = 'standard',
    symmetricAccess,
    allowRelayed,
    autoDownload,
    shardOrigin,
    autoEagle3 = true,
    autoSelect = false,
  }) {
    const attemptId = randomUUID();
    const attemptAbort = new AbortController();
    const onParentAbort = () => attemptAbort.abort(this.#startAbort()?.signal?.reason ?? new Error('Aborted'));
    this.#startAbort()?.signal?.addEventListener('abort', onParentAbort, { once: true });
    if (this.#startAbort()?.signal?.aborted) attemptAbort.abort(this.#startAbort().signal.reason);
    const progress = new StartProgress({
      attemptId,
      getStarting: this.#getStarting,
      setStarting: this.#setStarting,
      emitChanged: this.#emitChanged,
    });
    progress.begin();
    const replicaGroups = helpers.length ? planReplicas(helpers, stagesPerReplica) : [[]];
    const replicas = [];
    const usedHelpers: string[] = [];
    const openedWorkers = [];
    const openedRemotes = [];
    attemptAbort.signal.addEventListener('abort', () => {
      for (const r of openedRemotes) { try { r.close('Start aborted'); } catch {} }
      for (const w of openedWorkers) { w.stop().catch(() => {}); }
    }, { once: true });
    try {
      const workerCmd = (allCloud && !shielded && helpers.length > 0) ? null : await this.#resolveWorkerCommand({ autoInstall: true });
      const headMaxVramMb = this.#maxVramMb();
      for (const groupHelpers of replicaGroups) {
        const useAllCloud = Boolean(allCloud) && !shielded && groupHelpers.length > 0;
        let headWorker = null;
        let headInfo = null;
        if (!useAllCloud) {
          headWorker = await spawnStageWorker({ command: workerCmd, backend, maxVramMb: headMaxVramMb, ramOffload: this.#ramOffload(), visibleDevices: this.#visibleDevices() });
          openedWorkers.push(headWorker);
          headInfo = { ...(await headWorker.client.request(OP_INFO, {})).meta };
          if (headMaxVramMb > 0 && Number(headInfo.vram_mb) > 0) headInfo.vram_mb = Math.min(Number(headInfo.vram_mb), headMaxVramMb);
        }
        const localModelBytes = effectiveModelBytes(modelInfo, quantizeBits);
        const localInt4Bytes = !quantizeBits && modelInfo.totalBytes > 0 ? effectiveModelBytes(modelInfo, 4) : localModelBytes;
        const headVramBytes = Math.max(0, Number(headInfo?.vram_mb) || 0) * 1024 * 1024;
        const headFitsLocally = headVramBytes > 0 && (
          localModelBytes <= 0
          || headVramBytes * 0.96 >= localModelBytes
          || (localInt4Bytes > 0 && headVramBytes * 0.96 >= localInt4Bytes)
          || (this.#ramOffload() && isMoeModel(modelInfo) && headVramBytes >= 8 * 1024 * 1024 * 1024)
        );
        const canRunLocally = Boolean(!useAllCloud && autoSelect && headInfo && !explicitSplit && !stagesPerReplica && headFitsLocally);
        const probed = [];
        let lastProbeErr: unknown = null;
        for (const peerId of groupHelpers) {
          try {
            probed.push(await this.#probeHelper(peerId, { allowRelayed, openedRemotes, progress }));
          } catch (err) {
            if (attemptAbort.signal.aborted || (!canRunLocally && groupHelpers.length <= 1)) throw err;
            lastProbeErr = err;
            this.#pushEvent(`Skipped ${peerId.slice(0, 8)}: ${err instanceof Error ? err.message : String(err)}`, 'warn');
          }
        }
        if (groupHelpers.length > 0 && probed.length === 0 && !canRunLocally) {
          if (useAllCloud && lastProbeErr instanceof Error && /helper mode is turned off/i.test(lastProbeErr.message)) {
            throw new ClusterError(502, `${lastProbeErr.message}. Turn All Cloud off to use this device's GPUs, or enable Lend GPU on a paired machine.`);
          }
          throw lastProbeErr ?? new ClusterError(502, 'No helper GPU answered');
        }

        const {
          effectiveQuantizeBits,
          orderedRemotes,
          standby,
          shieldProf,
          useShielded,
          headSplit,
          remoteSplits,
          tailSplit,
          estimatedRingRttMs,
        } = planLayers({ modelInfo, headInfo, probed, quantizeBits, autoSelect, explicitSplit, stagesPerReplica, useAllCloud, shielded, privacyShield, directRing, ramOffload: this.#ramOffload() });
        for (const extra of standby) {
          try { await extra.client.close(); } catch {}
        }
        for (const r of orderedRemotes) usedHelpers.push(r.peerId);
        this.#showPlan(progress, { modelInfo, orderedRemotes, remoteSplits, headSplit, tailSplit, useAllCloud });
        const splitDesc = [
          ...(!useAllCloud && headSplit ? [`Head [${headSplit.start_layer}..${headSplit.end_layer})`] : []),
          ...remoteSplits.map((s, idx) => `${useAllCloud && idx === 0 ? 'Cloud Head ' : ''}${orderedRemotes[idx].peerId.slice(0, 8)} [${s.start_layer}..${s.end_layer})`),
          ...(tailSplit ? [`Tail [${tailSplit.start_layer}..${tailSplit.end_layer})`] : []),
        ].join(' → ');
        this.#pushEvent(`Layer split (${modelInfo.numLayers}L${useAllCloud ? ', all-cloud' : useShielded ? ', shielded' : ''}${effectiveQuantizeBits ? `, INT${effectiveQuantizeBits}` : ''}): ${splitDesc}`);

        // Auto-discover a verified DFlash2 / EAGLE-3 draft head or tiny matching MLX draft model
        // BEFORE launching shard downloads so Head and all Remote Helpers download & open IN PARALLEL!
        let eagle3Repo = null;
        let eagle3TapLayers = null;
        let autoDraftRepo = null;
        const lastStageBackend = tailSplit ? headInfo?.backend : orderedRemotes.at(-1)?.info?.backend;
        const discoverClient = headWorker?.client ?? orderedRemotes.at(-1)?.client ?? null;
        if (discoverClient && !draftDir && speculativeMode !== 'off' && autoEagle3 !== false && lastStageBackend === 'torch') {
          try {
            const disc = (await discoverClient.request(OP_FORWARD, {
              helper: 'discover_eagle3',
              model_dir: modelInfo.dir,
              repo_id: modelInfo.repo,
              num_layers: modelInfo.numLayers,
              hidden_size: modelInfo.hiddenSize,
              vocab_size: Number(modelInfo.config?.vocab_size || 0),
            })).meta;
            if (disc?.found && disc.repo_id && Array.isArray(disc.tap_layers) && disc.tap_layers.length >= 1) {
              eagle3Repo = disc.repo_id;
              eagle3TapLayers = disc.tap_layers;
            }
          } catch { /* offline, unsupported model, or fake worker — proceed without DFlash2/EAGLE-3 */ }
        }
        if (headWorker && !draftDir && !eagle3Repo && speculativeMode !== 'off' && autoEagle3 !== false && orderedRemotes.length > 0 && headInfo?.backend === 'mlx') {
          try {
            const disc = (await headWorker.client.request(OP_FORWARD, {
              helper: 'discover_auto_draft',
              model_dir: modelInfo.dir,
              repo_id: modelInfo.repo,
            })).meta;
            if (disc?.found && disc.repo_id) autoDraftRepo = disc.repo_id;
          } catch { /* offline or unsupported model — fall back to Prompt-Lookup Tree Spec */ }
        }

        // Shared metadata for automatic per-layer shard downloads, shielded privacy flag, & symmetric co-op access!
        const shardMeta = {
          num_layers: modelInfo.numLayers,
          tie_word_embeddings: Boolean(modelInfo.config?.tie_word_embeddings),
          ...(autoDownload ? { auto_download: true } : {}),
          ...(shardOrigin ? { shard_origin: shardOrigin } : {}),
          ...(eagle3TapLayers ? { eagle3_tap_layers: eagle3TapLayers } : {}),
          enable_direct: directTransport !== false,
          shielded: useShielded,
          ...(symmetricAccess !== false
            ? {
                coop_access: true,
                coop_head_peer: this.#network.peerId,
                coop_model_name: modelInfo.modelName,
              }
            : {}),
        };

        // Run Head's 4x-parallel selective shard download + Stage 0/Tail load IN PARALLEL with
        // Remote Helpers' selective shard download + stage load so neither side waits idle!
        const headPrepPromise = useAllCloud ? Promise.resolve(null) : this.#prepareHead({
          headWorker,
          headInfo,
          modelInfo,
          headSplit,
          tailSplit,
          draftDir,
          autoDraftRepo,
          effectiveQuantizeBits,
          eagle3Repo,
          eagle3TapLayers,
          shardOrigin,
          workerCmd,
          backend,
          headMaxVramMb,
          openedWorkers,
          attemptAbort,
          progress,
        }).then(prepared => {
          headWorker = prepared.headWorker;
          return prepared.openMeta;
        });

        // Lets each helper report its shard download / load progress to this head (`pipeline_progress`).
        const progressMeta = {
          attempt_id: attemptId,
          ...(this.#network.peerId ? { report_to_peer_id: this.#network.peerId } : {}),
        };
        const remoteOpenPromise = openRemoteStages({
          network: this.#network,
          orderedRemotes,
          remoteSplits,
          tailSplit,
          modelInfo,
          shardMeta,
          progressMeta,
          effectiveQuantizeBits,
          eagle3Repo,
          directRing,
          openedRemotes,
          progress,
          pushEvent: (text, tone) => this.#pushEvent(text, tone),
        });

        const [headOpen, remoteOutcome] = await Promise.all([
          headPrepPromise.catch(err => { attemptAbort.abort(err); throw err; }),
          remoteOpenPromise.then(res => {
            for (let idx = 0; idx < orderedRemotes.length; idx++) {
              progress.setHelperPhase(orderedRemotes[idx].peerId, `Ready · Layers ${remoteSplits[idx].start_layer}–${remoteSplits[idx].end_layer}`);
            }
            return res;
          }).catch(err => { attemptAbort.abort(err); throw err; }),
        ]);

        const tailStageEntry = tailSplit
          ? {
              role: 'local-tail',
              peerId: this.#network.peerId,
              client: headWorker.client,
              ...tailSplit,
              info: headOpen.tail_info ?? headOpen,
            }
          : null;

        const { stages, execStages, ringChained, usedDirectTransport, estimatedRingRttMs: tunedRingRttMs } = await assembleStages({
          network: this.#network,
          remoteOutcome,
          orderedRemotes,
          remoteSplits,
          headSplit,
          tailStageEntry,
          headWorker,
          headOpen,
          useAllCloud,
          useShielded,
          directTransport,
          estimatedRingRttMs,
          pushEvent: (text, tone) => this.#pushEvent(text, tone),
        });

        const replicaHeadWorker = useAllCloud ? { client: orderedRemotes[0].client, stop: async () => {} } : headWorker;
        const headMetaInfo = useAllCloud ? (stages[0]?.info ?? {}) : (headOpen ?? {});
        replicas.push(new PipelineReplica({
          headWorker: replicaHeadWorker,
          stages,
          execStages,
          ringChained,
          directTransport: usedDirectTransport,
          shielded: useShielded,
          allCloud: useAllCloud,
          privacyShield: shieldProf.mode,
          modelInfo,
          wireDtype,
          speculativeMode,
          eosIds: headMetaInfo.eos_token_ids ?? [],
          hasDraft: Boolean(headMetaInfo.has_draft),
          initialRttMs: tunedRingRttMs,
          initialLinkMbps: usedDirectTransport ? 5000 : 180,
          onStats: this.#onStats,
        }));
      }
      return { replicas, activeHelpers: usedHelpers };
    } catch (err) {
      attemptAbort.abort(err);
      for (const r of openedRemotes) r.close();
      await Promise.allSettled(openedWorkers.map(w => w.stop()));
      throw err instanceof ClusterError ? err : new ClusterError(502, err?.message || String(err));
    } finally {
      this.#startAbort()?.signal?.removeEventListener('abort', onParentAbort);
    }
  }

  // Opens a stream to a helper and reads its GPU profile and round-trip time.
  async #probeHelper(peerId, { allowRelayed, openedRemotes, progress }) {
    progress.setHelperPhase(peerId, 'Probing GPU…');
    const conn = this.#network.connectionOf(peerId);
    if (!conn) throw new ClusterError(409, `Machine ${peerId.slice(0, 8)} is not connected`);
    if (conn.kind === 'relayed' && allowRelayed === false) {
      throw new ClusterError(409, `Machine ${peerId.slice(0, 8)} is connected via a relay; pass allow_relayed: true or open a direct path`);
    }
    const peerTag = `Helper ${peerId.slice(0, 8)}`;
    let remoteInfo;
    let rttMs = 0;
    try {
      const stream = await this.#network.openStreamTo(peerId);
      const remote = new RemoteStageClient(stream);
      await remote.init();
      openedRemotes.push(remote);
      // 1st OP_INFO wakes/boots remote worker; 2nd OP_INFO measures true live network RTT (not Python boot time!).
      remoteInfo = (await remote.request(OP_INFO, {})).meta;
      const tPing = performance.now();
      await remote.request(OP_INFO, {});
      rttMs = Number((performance.now() - tPing).toFixed(2));
      const hosts = [...new Set([extractHost(conn.address), ...(this.#network.directAddressesOf?.(peerId) ?? []).map(extractHost)].filter(Boolean))];
      const profile = { peerId, client: remote, info: remoteInfo, rttMs, host: hosts[0] ?? null, hosts };
      const devName = remoteInfo.device_name || remoteInfo.device || remoteInfo.backend || 'GPU';
      const vramGb = remoteInfo.vram_mb ? `${Math.round(Number(remoteInfo.vram_mb) / 1024)} GB` : '';
      progress.setHelperPhase(peerId, `Connected (${rttMs} ms RTT)`);
      this.#pushEvent(`Probed ${peerId.slice(0, 8)} · ${devName}${vramGb ? ` (${vramGb})` : ''} · ${rttMs} ms RTT`);
      return profile;
    } catch (err) {
      const rawMsg = err instanceof Error ? err.message : String(err);
      const cleanMsg = rawMsg.includes(peerId.slice(0, 8)) ? rawMsg : `${peerTag}: ${rawMsg.replace(/on this machine/i, 'on that machine')}`;
      throw err instanceof ClusterError ? new ClusterError(err.status, cleanMsg) : new ClusterError(502, cleanMsg);
    }
  }

  // Shows the planned stages and each helper's layers in the `starting` state.
  #showPlan(progress, { modelInfo, orderedRemotes, remoteSplits, headSplit, tailSplit, useAllCloud }) {
    if (!progress.isCurrent()) return;
    const starting = this.#getStarting();
    const hs = { ...(starting.helperStates || {}) };
    for (let idx = 0; idx < orderedRemotes.length; idx++) {
      hs[orderedRemotes[idx].peerId] = `Loading layers ${remoteSplits[idx].start_layer}–${remoteSplits[idx].end_layer}…`;
    }
    const headInitialStatus = useAllCloud ? 'loading' : (modelInfo.shardOnly && modelInfo.repo ? 'downloading' : 'loading');
    const plannedStages = [
      ...(!useAllCloud && headSplit ? [{ role: 'local', peer_id: this.#network.peerId, start_layer: headSplit.start_layer, end_layer: headSplit.end_layer, status: headInitialStatus }] : []),
      ...orderedRemotes.map((r, idx) => ({
        role: useAllCloud && idx === 0 ? 'remote-head' : 'remote',
        peer_id: r.peerId,
        start_layer: remoteSplits[idx].start_layer,
        end_layer: remoteSplits[idx].end_layer,
        status: 'loading',
      })),
      ...(tailSplit ? [{ role: 'local-tail', peer_id: this.#network.peerId, start_layer: tailSplit.start_layer, end_layer: tailSplit.end_layer, status: headInitialStatus }] : []),
    ];
    progress.update({
      num_layers: modelInfo.numLayers,
      helpers: orderedRemotes.map(r => r.peerId),
      helperStates: hs,
      planned_stages: plannedStages,
      phase: headInitialStatus,
    });
  }

  // Downloads the head's (and tail's) shards when the model is shard-only, then loads those layers
  // into the head worker (respawning it if it stopped meanwhile). Resolves to { headWorker, openMeta }.
  async #prepareHead({ headWorker, headInfo, modelInfo, headSplit, tailSplit, draftDir, autoDraftRepo, effectiveQuantizeBits, eagle3Repo, eagle3TapLayers, shardOrigin, workerCmd, backend, headMaxVramMb, openedWorkers, attemptAbort, progress }) {
    if (modelInfo.shardOnly && modelInfo.repo) {
      const tie = Boolean(modelInfo.config?.tie_word_embeddings);
      const maxCacheBytes = this.#maxShardCacheBytes();
      if (this.#modelsDir() && maxCacheBytes > 0) {
        await enforceShardDiskCap({ modelsDir: this.#modelsDir(), maxBytes: maxCacheBytes, preserveDir: modelInfo.dir }).catch(() => {});
      }
      let lastProgEmit = 0;
      const onHeadProgress = (label, p) => {
        if (!progress.isCurrent() || attemptAbort.signal.aborted) return;
        const now = Date.now();
        if (p.done_files < p.total_files && now - lastProgEmit < 250) return;
        lastProgEmit = now;
        progress.setLocalDownload(label, p);
      };
      await ensureStageShards({
        repo: modelInfo.repo,
        revision: modelInfo.revision || 'main',
        targetDir: modelInfo.dir,
        startLayer: headSplit.start_layer,
        endLayer: headSplit.end_layer,
        extraRanges: tailSplit ? [tailSplit] : [],
        numLayers: modelInfo.numLayers,
        tieWordEmbeddings: tie,
        includeTokenizer: true,
        signal: attemptAbort.signal,
        concurrency: 4,
        ...(shardOrigin ? { origin: shardOrigin } : {}),
        onProgress: p => onHeadProgress(tailSplit ? 'Head + Tail shards' : 'Head shards', p),
      });
      if (this.#modelsDir() && maxCacheBytes > 0) {
        await enforceShardDiskCap({ modelsDir: this.#modelsDir(), maxBytes: maxCacheBytes, preserveDir: modelInfo.dir }).catch(() => {});
      }
      this.#refreshCachedModels().catch(() => {});
    }
    if (attemptAbort.signal.aborted) throw new Error('Start aborted');
    progress.setLocalLoading();
    progress.setPlannedStageStatus(s => s.role === 'local' || s.role === 'local-tail', 'loading');
    const envTp = Math.max(0, Math.min(8, Math.floor(Number(process.env.USWARM_LOCAL_TP || 0) || 0)));
    const gpuCount = Number(headInfo?.gpu_count || 1);
    const isMistral5 = Boolean(modelInfo.config?.hybrid_layer_pattern && modelInfo.config?.residual?.wide_residual);
    let desiredTp = envTp > 0 ? envTp : 1;
    if (desiredTp === 1 && envTp === 0 && isMistral5 && backend !== 'mlx' && headInfo?.supports_tp && gpuCount >= 2 && !tailSplit) {
      let pow2 = 1;
      while (pow2 * 2 <= Math.min(gpuCount, 8)) pow2 *= 2;
      desiredTp = pow2;
    }
    const curTp = Number(headWorker.info?.tp_size || 1);
    if (headWorker.client.closed || (desiredTp > 1 && curTp !== desiredTp)) {
      this.#pushEvent(
        desiredTp > 1 && curTp !== desiredTp
          ? `Enabling local Tensor Parallel TP=${desiredTp} across ${gpuCount} GPUs…`
          : 'Local GPU worker restarted after download — reloading…',
      );
      await headWorker.stop().catch(() => {});
      headWorker = await spawnStageWorker({ command: workerCmd, backend, tpSize: desiredTp, maxVramMb: headMaxVramMb, ramOffload: this.#ramOffload(), visibleDevices: this.#visibleDevices() });
      openedWorkers.push(headWorker);
    }
    this.#pushEvent(`Loading Head layers [${headSplit.start_layer}..${headSplit.end_layer})${tailSplit ? ` + Tail [${tailSplit.start_layer}..${tailSplit.end_layer})` : ''} onto local GPU…`);
    const explicitDraftIsRepo = Boolean(draftDir && !isAbsolute(draftDir) && /^[\w.-]+\/[\w.-]+$/.test(draftDir));
    const openMeta = { ...(await headWorker.client.request(OP_OPEN, {
      model_dir: modelInfo.dir,
      start_layer: headSplit.start_layer,
      end_layer: headSplit.end_layer,
      enable_direct: false,
      ...(tailSplit ? { tail_start_layer: tailSplit.start_layer, tail_end_layer: tailSplit.end_layer } : {}),
      ...(draftDir && !explicitDraftIsRepo ? { draft_dir: draftDir } : {}),
      ...(explicitDraftIsRepo ? { draft_repo: draftDir } : (autoDraftRepo ? { draft_repo: autoDraftRepo } : {})),
      ...(effectiveQuantizeBits ? { quantize_bits: effectiveQuantizeBits } : {}),
      ...(eagle3TapLayers ? { eagle3_tap_layers: eagle3TapLayers } : {}),
      ...(tailSplit && eagle3Repo ? { eagle3_repo: eagle3Repo } : {}),
    })).meta };
    if (headMaxVramMb > 0 && Number(openMeta.vram_mb) > 0) openMeta.vram_mb = Math.min(Number(openMeta.vram_mb), headMaxVramMb);
    if (headMaxVramMb > 0 && openMeta.tail_info && Number(openMeta.tail_info.vram_mb) > 0) {
      openMeta.tail_info = { ...openMeta.tail_info, vram_mb: Math.min(Number(openMeta.tail_info.vram_mb), headMaxVramMb) };
    }
    progress.setPlannedStageStatus(s => s.role === 'local' || s.role === 'local-tail', 'ready');
    this.#pushEvent(`Head layers [${headSplit.start_layer}..${headSplit.end_layer})${tailSplit ? ` + Tail [${tailSplit.start_layer}..${tailSplit.end_layer})` : ''} ready on local GPU`, 'ok');
    return { headWorker, openMeta };
  }
}
