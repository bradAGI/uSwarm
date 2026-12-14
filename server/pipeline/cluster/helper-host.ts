// Helper side: answers "SP01" binary QUIC streams from authenticated peers. Checks the peer may use
// this machine, spawns a local stage worker, verifies (or downloads the shards of) the requested
// model, and pumps OP_INFO / OP_OPEN / OP_FORWARD / OP_TRUNCATE / OP_CLOSE frames between the
// stream and the worker, chaining on to the next helper of a ring when the head asks for it.

import { isRepoId } from '../../models/hf-snapshot.ts';
import {
  OP_CLOSE,
  OP_ERROR,
  OP_FORWARD,
  OP_FORWARD_BATCH,
  OP_INFO,
  OP_OK,
  OP_OPEN,
  OP_TRUNCATE,
  readIrohFrame,
  writeIrohFrame,
} from '../pipeline-wire.ts';
import type { FrameMeta } from '../pipeline-wire.ts';
import { enforceShardDiskCap, ensureStageShards, hasAllStageShards } from '../pipeline-shards.ts';
import { startCoopOpenAiBridge } from './coop-access.ts';
import { extractHost, localDirectHosts } from './direct-hosts.ts';
import { describeModelDir, resolveHelperModelDir } from './model-dir.ts';
import { RemoteStageClient } from './remote-stage-client.ts';
import { validateRemoteShardOrigin, validateRemoteShardPath } from './remote-shard-paths.ts';
import { spawnStageWorker } from './stage-worker.ts';

const NOT_OWN = 'This machine helps only machines its owner paired with it';

// The meta fields a ring hop passes on to the next stage of an OP_FORWARD.
const FORWARDED_META_KEYS = [
  'token_ids', 'truncate_to', 'compact_tree', 'tree_parents', 'tree_tokens',
  'draft_ids', 'spec_verify', 'temperature', 'top_p', 'seed', 'sample_pos', 'prefill_only',
  'eagle3_k', 'eagle3_lookahead_k', 'eagle3_tree', 'eagle3_prompt_tail',
  'eagle3_adaptive', 'eagle3_min_prob', 'eagle3_max_k', 'eos_token_ids',
  'lookahead', 'expect_kv_len', 'prefix_restore', 'save_prefix_id',
  'out_wire_dtype',
];

export class HelperHost {
  #settings;
  #network;
  #admits;
  #helping;
  #emit;
  #maxVramMb;
  #maxShardCacheBytes;
  #resolveWorkerCommand;
  #refreshCachedModels;
  #modelsDir;
  #hfCacheDir;
  #allowLocalTestOrigin;

  // `helping` is the cluster's map of the peers this machine is helping (peerId -> entry), which
  // this host keeps; `emit(event)` emits on the cluster; the rest read the cluster's settings.
  constructor({ settings, network, admits, helping, emit, maxVramMb, maxShardCacheBytes, resolveWorkerCommand, refreshCachedModels, modelsDir, hfCacheDir, allowLocalTestOrigin }) {
    this.#settings = settings;
    this.#network = network;
    this.#admits = admits;
    this.#helping = helping;
    this.#emit = emit;
    this.#maxVramMb = maxVramMb;
    this.#maxShardCacheBytes = maxShardCacheBytes;
    this.#resolveWorkerCommand = resolveWorkerCommand;
    this.#refreshCachedModels = refreshCachedModels;
    this.#modelsDir = modelsDir;
    this.#hfCacheDir = hfCacheDir;
    this.#allowLocalTestOrigin = allowLocalTestOrigin;
  }

  // Handles an inbound "SP01" binary QUIC stream from an authenticated peer.
  async handleStream(peerId, stream) {
    const reject = async msg => {
      await writeIrohFrame(stream.send, OP_ERROR, { error: msg }).catch(() => {});
      await stream.send.finish().catch(() => {});
    };
    const isOwn = this.#settings.get('own_machines').includes(peerId);
    const groupAllowed = !isOwn
      && Boolean(this.#settings.get('pipeline_helper'))
      && this.#admits()
      && Boolean(this.#network.sharesGroupWith?.(peerId));
    const publicAllowed = !isOwn
      && !groupAllowed
      && Boolean(this.#settings.get('pipeline_public_helper'))
      && Boolean(this.#settings.get('public_network'))
      && this.#admits();
    if (!isOwn && !groupAllowed && !publicAllowed) {
      await reject(!this.#admits() && (this.#settings.get('pipeline_public_helper') || this.#settings.get('pipeline_helper')) ? 'Sharing is paused on this machine' : NOT_OWN);
      return;
    }
    if (isOwn && !this.#settings.get('pipeline_helper') && !this.#settings.get('pipeline_public_helper')) {
      await reject('Pipeline helper mode is turned off on this machine');
      return;
    }
    if (!isOwn && this.#helping.size >= 1) {
      await reject('This swarm GPU is currently busy helping another pool');
      return;
    }

    // What this stream holds: the local worker, the next ring hop and the co-op bridge it started.
    const session = { peerId, stream, worker: null, command: null, nextRemote: null, ownCoopBridge: null, backend: null, maxVramMb: 0 };
    try {
      session.backend = this.#settings.get('pipeline_backend') || 'auto';
      session.maxVramMb = this.#maxVramMb();

      for (;;) {
        let frame;
        try {
          frame = await readIrohFrame(stream.recv);
        } catch {
          break;
        }
        try {
          if (frame.op === OP_INFO && frame.meta?.ping) {
            await writeIrohFrame(stream.send, OP_OK, { pong: true });
            continue;
          }
          await this.#ensureWorker(session);
          if (frame.op === OP_INFO) {
            await this.#answerInfo(session, frame);
            continue;
          }
          if (frame.op === OP_OPEN) {
            await this.#answerOpen(session, frame);
            continue;
          }
          if (frame.op === OP_FORWARD || frame.op === OP_FORWARD_BATCH) {
            if (!(await this.#answerForward(session, frame))) break;
            continue;
          }
          if (frame.op === OP_TRUNCATE || frame.op === OP_CLOSE) {
            const [localReply] = await Promise.all([
              session.worker.client.request(frame.op, frame.meta, frame.payload),
              session.nextRemote ? session.nextRemote.request(frame.op, frame.meta, null, { timeoutMs: 15_000 }).catch(() => {}) : Promise.resolve(),
            ]);
            await writeIrohFrame(stream.send, OP_OK, localReply.meta, localReply.payload);
            continue;
          }
          await writeIrohFrame(stream.send, OP_ERROR, { error: `Unknown pipeline op ${frame.op}` });
        } catch (err) {
          console.warn(`[pipeline-helper] op=${frame.op} error: ${err?.message || err}`);
          await writeIrohFrame(stream.send, OP_ERROR, { error: err.message });
        }
      }
    } catch (err) {
      await reject(err.message);
    } finally {
      await this.#closeSession(session);
    }
  }

  async #ensureWorker(session) {
    if (session.worker) return session.worker;
    session.command ??= await this.#resolveWorkerCommand({ autoInstall: true });
    session.worker = await spawnStageWorker({ command: session.command, backend: session.backend, maxVramMb: session.maxVramMb });
    this.#helping.set(session.peerId, {
      worker: session.worker,
      model: null,
      start_layer: null,
      end_layer: null,
      backend: session.worker.info.backend ?? session.backend,
      device: session.worker.info.device ?? 'unknown',
    });
    this.#emit('changed');
    return session.worker;
  }

  #mayChainTo(nextPeer) {
    return this.#settings.get('own_machines').includes(nextPeer)
      || Boolean(this.#network.sharesGroupWith?.(nextPeer))
      || Boolean(this.#network.isPublicGpuPoolPeer?.(nextPeer));
  }

  async #answerInfo(session, frame) {
    const { worker, maxVramMb, stream } = session;
    const reply = await worker.client.request(OP_INFO, {});
    const meta = { ...reply.meta };
    if (maxVramMb > 0 && Number(meta.vram_mb) > 0) meta.vram_mb = Math.min(Number(meta.vram_mb), maxVramMb);
    if (frame.meta?.probe_next_peer_id) {
      const nextPeer = String(frame.meta.probe_next_peer_id);
      const nextConn = this.#network.connectionOf(nextPeer);
      const nextAllowed = this.#mayChainTo(nextPeer);
      let nextReachable = false;
      let nextRttMs = null;
      if (nextAllowed && nextConn && nextConn.kind === 'direct') {
        let probeClient = null;
        try {
          const s = await Promise.race([
            this.#network.openStreamTo(nextPeer),
            new Promise((_, rej) => { const t = setTimeout(() => rej(new Error('ring probe open timeout')), 2500); t.unref?.(); }),
          ]);
          probeClient = new RemoteStageClient(s);
          await probeClient.init({ timeoutMs: 2500 });
          // Zero-spawn 64 KB burst ping: verifies multi-packet MTU / NAT stability in ~1 ms on LAN/same-DC
          // without spawning a throwaway Python worker, and catches symmetric cloud NAT blackholes in 2s!
          const burst = Buffer.alloc(64 * 1024);
          const tBurst0 = performance.now();
          await probeClient.request(OP_INFO, { ping: true }, burst, { timeoutMs: 2000 });
          nextRttMs = Number((performance.now() - tBurst0).toFixed(1));
          nextReachable = nextRttMs <= 300;
          if (!nextReachable) {
            console.warn(`[pipeline-helper] Ring probe -> ${nextPeer.slice(0, 8)} too slow for 64KB burst (${nextRttMs} ms) — using Star QUIC`);
          }
        } catch (probeErr) {
          console.warn(`[pipeline-helper] Ring probe -> ${nextPeer.slice(0, 8)} unreachable: ${probeErr?.message || probeErr}`);
        } finally {
          probeClient?.close();
        }
      }
      meta.next_reachable = nextReachable;
      meta.next_rtt_ms = nextRttMs;
    }
    await writeIrohFrame(stream.send, OP_OK, meta);
  }

  async #answerOpen(session, frame) {
    const { peerId, stream, maxVramMb } = session;
    const startLayer = Number(frame.meta.start_layer);
    const endLayer = Number(frame.meta.end_layer);
    const tOpen0 = Date.now();
    console.warn(`[pipeline-helper] OP_OPEN ${frame.meta.repo || 'local'} [${startLayer}..${endLayer}) next=${frame.meta.next_peer_id ? String(frame.meta.next_peer_id).slice(0, 8) : 'none'}`);
    // Optional direct stage-to-stage ring chaining: kick off `next_open` IN PARALLEL with our
    // own shard download & GPU weight load so all N helpers in a ring boot simultaneously (Nx faster)!
    const nextChainPromise = this.#openNextInChain(frame);
    const ownOpenPromise = this.#openOwnStage(session, frame, startLayer, endLayer);

    const [{ modelInfo, reply }, nextOutcome] = await Promise.all([ownOpenPromise, nextChainPromise]);
    console.warn(`[pipeline-helper] OP_OPEN ready ${modelInfo.modelName} [${startLayer}..${endLayer}) in ${((Date.now() - tOpen0) / 1000).toFixed(1)}s chained=${Boolean(nextOutcome)}`);
    let chained = false;
    let chainDirect = false;
    let chainInfos = [];
    if (nextOutcome) {
      const { candidate, nextPeer, nextConn, nextReply } = nextOutcome;
      session.nextRemote = candidate;
      chained = true;
      chainInfos = [nextReply.meta, ...(nextReply.meta.chain_infos ?? [])];
      // Attempt zero-copy pinned TLS 1.3 tensor lane from our Python worker -> next peer's Python worker!
      const nextHost = extractHost(nextConn.address);
      const nextHosts = [...new Set([
        ...(Array.isArray(nextReply.meta.direct_hosts) ? nextReply.meta.direct_hosts : []),
        nextHost,
        ...(this.#network.directAddressesOf?.(nextPeer) ?? []).map(extractHost),
      ].filter(Boolean))];
      if (
        frame.meta.enable_direct !== false
        && nextHosts.length
        && nextReply.meta.direct_port
        && nextReply.meta.direct_cert_sha256
        && nextReply.meta.direct_auth_token
        && (nextReply.meta.chain_direct !== false)
      ) {
        try {
          const dc = await session.worker.client.request(OP_FORWARD, {
            helper: 'connect_direct',
            host: nextHosts[0],
            hosts: nextHosts,
            port: nextReply.meta.direct_port,
            cert_sha256: nextReply.meta.direct_cert_sha256,
            auth_token: nextReply.meta.direct_auth_token,
            needs_ple_ids: Boolean(nextReply.meta.needs_ple_ids),
          });
          chainDirect = Boolean(dc.meta.direct_connected);
        } catch {}
      }
    }
    let coopBridge = session.ownCoopBridge ?? this.#helping.get(peerId)?.coopBridge ?? null;
    if (frame.meta.coop_access && !coopBridge) {
      const coopHeadPeer = String(frame.meta.coop_head_peer || peerId);
      const coopModelName = String(frame.meta.coop_model_name || modelInfo.modelName);
      try {
        coopBridge = await startCoopOpenAiBridge({
          modelName: coopModelName,
          modelDir: modelInfo.dir,
          headPeerId: coopHeadPeer,
          network: this.#network,
        });
        session.ownCoopBridge = coopBridge;
      } catch {
        coopBridge = null;
      }
    }
    this.#helping.set(peerId, {
      worker: session.worker,
      model: modelInfo.modelName,
      start_layer: startLayer,
      end_layer: endLayer,
      backend: reply.meta.backend ?? session.worker.info.backend,
      device: reply.meta.device ?? session.worker.info.device,
      shielded: Boolean(frame.meta.shielded),
      coopBridge,
    });
    if (coopBridge) this.#emit('engines');
    this.#emit('changed');
    const openMeta = { ...reply.meta };
    if (maxVramMb > 0 && Number(openMeta.vram_mb) > 0) openMeta.vram_mb = Math.min(Number(openMeta.vram_mb), maxVramMb);
    if (!this.#settings.get('privacy_relay_only') && openMeta.direct_port) {
      openMeta.direct_hosts = localDirectHosts();
    }
    await writeIrohFrame(stream.send, OP_OK, {
      ...openMeta,
      chained,
      ...(chained ? { chain_direct: chainDirect, chain_infos: chainInfos } : {}),
    });
  }

  // Opens the next helper of a ring (`next_peer_id` / `next_open`) over a direct path; null when
  // there is none to open or it cannot be reached, so this helper answers alone.
  async #openNextInChain(frame) {
    if (!frame.meta.next_peer_id || !frame.meta.next_open) return null;
    const nextPeer = String(frame.meta.next_peer_id);
    const nextConn = this.#network.connectionOf(nextPeer);
    const nextAllowed = this.#mayChainTo(nextPeer);
    if (!nextAllowed || !nextConn || nextConn.kind !== 'direct') {
      console.warn(`[pipeline-helper] Ring skip -> ${nextPeer.slice(0, 8)} allowed=${nextAllowed} conn=${nextConn?.kind || 'none'}`);
      return null;
    }
    let candidate = null;
    try {
      const openWithTimeout = (p, ms, label) => Promise.race([
        p,
        new Promise((_, rej) => { const t = setTimeout(() => rej(new Error(label)), ms); t.unref?.(); }),
      ]);
      const nextStream = await openWithTimeout(this.#network.openStreamTo(nextPeer), 2500, 'ring openStreamTo timeout');
      candidate = new RemoteStageClient(nextStream);
      await candidate.init({ timeoutMs: 2500 });
      // Zero-spawn fast ping before OP_OPEN so blackholed cloud NAT fails in 2s instead of 180s!
      await candidate.request(OP_INFO, { ping: true }, null, { timeoutMs: 2500 });
      const nextReply = await candidate.request(OP_OPEN, frame.meta.next_open, null, { timeoutMs: 180_000 });
      return { candidate, nextPeer, nextConn, nextReply };
    } catch (ringErr) {
      console.warn(`[pipeline-helper] Ring chain -> ${nextPeer.slice(0, 8)} fallback: ${ringErr?.message || ringErr}`);
      candidate?.close();
      return null;
    }
  }

  // Finds (or downloads the shards of) the requested model and loads layers [startLayer, endLayer)
  // into the local worker, respawning the worker if it stopped meanwhile.
  async #openOwnStage(session, frame, startLayer, endLayer) {
    let resolvedInfo = null;
    try {
      resolvedInfo = await resolveHelperModelDir({
        repo: frame.meta.repo ?? null,
        revision: frame.meta.revision ?? null,
        configuredDir: this.#settings.get('pipeline_model_dir') || '',
        modelsDir: this.#modelsDir(),
        hfCacheDir: this.#hfCacheDir,
      });
    } catch (missingErr) {
      if (!frame.meta.auto_download || !frame.meta.repo || !(Number(frame.meta.num_layers) > 0)) {
        throw missingErr;
      }
    }
    // Automatic Per-Layer .safetensors Shard Download (also tops up any partial cached
    // snapshot when a helper is later assigned a different layer slice!).
    const needsDownload = !resolvedInfo
      || !(await hasAllStageShards({
        dir: resolvedInfo.dir,
        startLayer,
        endLayer,
        numLayers: Number(frame.meta.num_layers),
        tieWordEmbeddings: Boolean(frame.meta.tie_word_embeddings),
      }));
    if (needsDownload && frame.meta.auto_download && frame.meta.repo && Number(frame.meta.num_layers) > 0) {
      const targetBase = this.#modelsDir() || this.#hfCacheDir;
      const { cleanRepo, cleanRev, targetDir } = validateRemoteShardPath(targetBase, frame.meta.repo, frame.meta.revision || 'main');
      const destDir = resolvedInfo?.dir ?? targetDir;
      const safeOrigin = validateRemoteShardOrigin(frame.meta.shard_origin, {
        allowLocalTestOrigin: this.#allowLocalTestOrigin,
      });
      const maxCacheBytes = this.#maxShardCacheBytes();
      if (this.#modelsDir() && maxCacheBytes > 0) {
        await enforceShardDiskCap({ modelsDir: this.#modelsDir(), maxBytes: maxCacheBytes, preserveDir: destDir }).catch(() => {});
      }
      await ensureStageShards({
        repo: cleanRepo,
        revision: cleanRev,
        targetDir: destDir,
        startLayer,
        endLayer,
        numLayers: Number(frame.meta.num_layers),
        tieWordEmbeddings: Boolean(frame.meta.tie_word_embeddings),
        includeTokenizer: startLayer === 0,
        origin: safeOrigin,
      });
      if (this.#modelsDir() && maxCacheBytes > 0) {
        await enforceShardDiskCap({ modelsDir: this.#modelsDir(), maxBytes: maxCacheBytes, preserveDir: destDir }).catch(() => {});
      }
      this.#refreshCachedModels().catch(() => {});
      resolvedInfo = await describeModelDir(destDir);
    }
    if (session.worker.client.closed) {
      console.warn('[pipeline-helper] Stage worker closed before OP_OPEN — respawning cleanly…');
      await session.worker.stop().catch(() => {});
      session.worker = await spawnStageWorker({ command: session.command, backend: session.backend, maxVramMb: session.maxVramMb });
      const cur = this.#helping.get(session.peerId);
      if (cur) this.#helping.set(session.peerId, { ...cur, worker: session.worker });
    }
    const relayOnly = Boolean(this.#settings.get('privacy_relay_only'));
    const safeEagleRepo = frame.meta.eagle3_repo && isRepoId(String(frame.meta.eagle3_repo)) ? String(frame.meta.eagle3_repo) : null;
    const openReply = await session.worker.client.request(OP_OPEN, {
      model_dir: resolvedInfo.dir,
      start_layer: startLayer,
      end_layer: endLayer,
      enable_direct: !relayOnly && frame.meta.enable_direct !== false,
      ...(frame.meta.max_seq_len ? { max_seq_len: Number(frame.meta.max_seq_len) } : {}),
      ...(frame.meta.quantize_bits ? { quantize_bits: Number(frame.meta.quantize_bits) } : {}),
      ...(frame.meta.tp_size ? { tp_size: Number(frame.meta.tp_size) } : {}),
      ...(Array.isArray(frame.meta.eagle3_tap_layers) ? { eagle3_tap_layers: frame.meta.eagle3_tap_layers } : {}),
      ...(safeEagleRepo ? { eagle3_repo: safeEagleRepo } : {}),
    });
    return { modelInfo: resolvedInfo, reply: openReply };
  }

  // Runs a forward through the local worker and, on a ring, on through the next helper. Resolves to
  // false when the next hop failed (the error is sent and the stream should end), else true.
  async #answerForward(session, frame) {
    const { worker, nextRemote, stream } = session;
    const tFwd0 = Date.now();
    const fwdTag = frame.meta?.helper || (frame.meta?.token_ids ? `tok=${frame.meta.token_ids.length}` : `seq=${frame.meta?.seq_len}`);
    const slowLocal = setTimeout(() => console.warn(`[pipeline-helper] STUCK >15s in local worker: ${fwdTag} meta=${JSON.stringify(frame.meta).slice(0, 240)}`), 15_000);
    slowLocal.unref?.();
    let localReply;
    try {
      localReply = await worker.client.request(frame.op, frame.meta, frame.payload);
    } finally {
      clearTimeout(slowLocal);
    }
    const tLocal = Date.now() - tFwd0;
    if (nextRemote && !frame.meta?.helper && !localReply.meta?.direct_chained && !localReply.meta?.skipped_lookahead && !localReply.meta?.prefix_miss) {
      // Forward activations directly to next stage over our direct iroh QUIC ring link!
      const nextMeta = frame.op === OP_FORWARD_BATCH
        ? {
            session_ids: frame.meta.session_ids,
            batch_size: frame.meta.batch_size,
            seq_len: 1,
            wire_dtype: localReply.meta.wire_dtype,
            ...(frame.meta.token_ids ? { token_ids: frame.meta.token_ids } : {}),
            ...(frame.meta.temperatures ? { temperatures: frame.meta.temperatures } : {}),
            ...(frame.meta.top_ps ? { top_ps: frame.meta.top_ps } : {}),
            ...(frame.meta.seeds ? { seeds: frame.meta.seeds } : {}),
            ...(frame.meta.out_wire_dtype ? { out_wire_dtype: frame.meta.out_wire_dtype } : {}),
          }
        : (() => {
            const m: FrameMeta = {
              session_id: frame.meta.session_id,
              seq_len: localReply.meta.seq_len,
              wire_dtype: localReply.meta.wire_dtype,
            };
            if (localReply.meta.main_bytes !== undefined) {
              m.main_bytes = localReply.meta.main_bytes;
              m.aux_taps = localReply.meta.aux_taps;
            }
            for (const k of FORWARDED_META_KEYS) {
              if (frame.meta[k] !== undefined && frame.meta[k] !== null) m[k] = frame.meta[k];
            }
            return m;
          })();
      const tNext0 = Date.now();
      let downstream;
      try {
        downstream = await nextRemote.request(frame.op, nextMeta, localReply.payload, { timeoutMs: 45_000 });
      } catch (ringFwdErr) {
        console.warn(`[pipeline-helper] downstream ring hop failed: ${ringFwdErr?.message || ringFwdErr}`);
        await writeIrohFrame(stream.send, OP_ERROR, { error: ringFwdErr?.message || 'Downstream ring stage failed' }).catch(() => {});
        return false;
      }
      const tNext = Date.now() - tNext0;
      if (tLocal + tNext > 2000) console.warn(`[pipeline-helper] slow fwd ${fwdTag} local=${tLocal}ms next=${tNext}ms`);
      const mergedMeta = {
        ...downstream.meta,
        ...(localReply.meta?.decoded_delta ? { decoded_delta: localReply.meta.decoded_delta } : {}),
        ...(localReply.meta?.decoded_deltas ? { decoded_deltas: localReply.meta.decoded_deltas } : {}),
      };
      await writeIrohFrame(stream.send, OP_OK, mergedMeta, downstream.payload);
    } else {
      if (tLocal > 2000) console.warn(`[pipeline-helper] slow local ${fwdTag} local=${tLocal}ms`);
      await writeIrohFrame(stream.send, OP_OK, localReply.meta, localReply.payload);
    }
    return true;
  }

  async #closeSession(session) {
    const { peerId, worker } = session;
    console.warn(`[pipeline-helper] stream closed for ${peerId.slice(0, 8)}`);
    if (session.nextRemote) session.nextRemote.close();
    const entry = this.#helping.get(peerId);
    if (entry?.worker === worker) {
      this.#helping.delete(peerId);
      if (entry.coopBridge) {
        await entry.coopBridge.close().catch(() => {});
        if (session.ownCoopBridge === entry.coopBridge) session.ownCoopBridge = null;
        this.#emit('engines');
      }
      this.#emit('changed');
    }
    if (session.ownCoopBridge) {
      await session.ownCoopBridge.close().catch(() => {});
      session.ownCoopBridge = null;
    }
    if (worker) await worker.stop().catch(() => {});
  }
}
