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
import { enforceShardDiskCap, ensureStageShards, hasAllStageShards, resolveShardRevision } from '../pipeline-shards.ts';
import { startCoopOpenAiBridge } from './coop-access.ts';
import { extractHost, localDirectHosts } from './direct-hosts.ts';
import { describeModelDir, resolveHelperModelDir } from './model-dir.ts';
import { RemoteStageClient } from './remote-stage-client.ts';
import { validateRemoteShardOrigin, validateRemoteShardPath } from './remote-shard-paths.ts';
import { spawnStageWorker } from './stage-worker.ts';
import type { PeerMessage } from '../../../shared/protocol/protocol.ts';
import { log } from '../../core/logger.ts';

const NOT_OWN = 'This machine helps only machines its owner paired with it';

// What one "SP01" stream holds: the local worker, the next ring hop (and the ring hop still being
// opened), the co-op bridge it started, and how it is aborted. `reportPeer` / `attemptId` name the
// pool head and start attempt that progress is reported to (`pipeline_progress`) and that a
// `pipeline_cancel` names; `done` resolves once the stream's cleanup is over.
type HelperSession = {
  peerId: string;
  stream: any;
  worker: any;
  command: string[] | null;
  nextRemote: RemoteStageClient | null;
  ringCandidate: RemoteStageClient | null;
  ringNextPeer: string | null;
  ownCoopBridge: any;
  backend: string | null;
  isOwn: boolean;
  scope: 'own' | 'public' | 'private';
  maxVramMb: number;
  visibleDevices: string;
  tpSize?: number;
  abort: AbortController;
  done: Promise<void>;
  resolveDone: () => void;
  reportPeer: string;
  attemptId: string;
};

// Sends this helper's shard download / load progress to the pool head of the attempt.
type ProgressReporter = {
  last: NodeProgressReport | null;
  send(phase: 'downloading' | 'loading' | 'ready', prog?: NodeProgressReport | null): void;
};

type NodeProgressReport = { done_files?: number; total_files?: number; bytes_done?: number; bytes_total?: number; bps?: number };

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
  #visibleDevices;
  #allowsScope;
  #isLocalBusy;
  #ramOffload;
  #maxShardCacheBytes;
  #resolveWorkerCommand;
  #refreshCachedModels;
  #modelsDir;
  #hfCacheDir;
  #allowLocalTestOrigin;

  // `helping` is the cluster's map of the peers this machine is helping (peerId -> entry), which
  // this host keeps; `emit(event)` emits on the cluster; the rest read the cluster's settings.
  constructor({ settings, network, admits, helping, emit, maxVramMb, visibleDevices = () => '', allowsScope = null, isLocalBusy = null, ramOffload = () => true, maxShardCacheBytes, resolveWorkerCommand, refreshCachedModels, modelsDir, hfCacheDir, allowLocalTestOrigin }) {
    this.#settings = settings;
    this.#network = network;
    this.#admits = admits;
    this.#helping = helping;
    this.#emit = emit;
    this.#maxVramMb = maxVramMb;
    this.#visibleDevices = visibleDevices;
    this.#allowsScope = allowsScope;
    this.#isLocalBusy = isLocalBusy;
    this.#ramOffload = ramOffload;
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
    const ownEnabled = this.#allowsScope
      ? Boolean(this.#allowsScope('own'))
      : Boolean(this.#settings.get('pipeline_own_helper') || this.#settings.get('pipeline_helper') || this.#settings.get('pipeline_public_helper'));
    const privateEnabled = this.#allowsScope
      ? Boolean(this.#allowsScope('private'))
      : Boolean(this.#settings.get('pipeline_helper') || this.#settings.get('pipeline_public_helper'));
    const publicEnabled = this.#allowsScope
      ? Boolean(this.#allowsScope('public'))
      : Boolean(this.#settings.get('pipeline_public_helper'));
    const groupAllowed = !isOwn
      && privateEnabled
      && this.#admits()
      && Boolean(this.#network.sharesGroupWith?.(peerId));
    const publicAllowed = !isOwn
      && !groupAllowed
      && publicEnabled
      && Boolean(this.#settings.get('public_network'))
      && this.#admits();
    if (!isOwn && !groupAllowed && !publicAllowed) {
      await reject(!this.#admits() && (publicEnabled || privateEnabled) ? 'Sharing is paused on this machine' : NOT_OWN);
      return;
    }
    if (isOwn && !ownEnabled) {
      await reject('Pipeline helper mode is turned off on this machine');
      return;
    }
    const helperScope: 'own' | 'public' | 'private' = isOwn ? 'own' : groupAllowed ? 'private' : 'public';
    // If this same peer already holds a stale/previous session (e.g. rapid model switch or Stop+Start),
    // abort it and wait briefly for cleanup so the GPU is never stuck "Helping another pool" or double-allocated.
    const existingSamePeer = this.#helping.get(peerId);
    if (existingSamePeer) {
      existingSamePeer.abort?.abort(new Error('Superseded by new stream from same peer'));
      if (existingSamePeer.donePromise) {
        await Promise.race([
          existingSamePeer.donePromise,
          new Promise(r => { const t = setTimeout(r, 2500); t.unref?.(); }),
        ]);
      }
    }
    if (!isOwn && this.#helping.size >= 1) {
      await reject('This swarm GPU is currently busy helping another pool');
      return;
    }
    if (!isOwn && this.#isLocalBusy?.(helperScope)) {
      await reject('This GPU is currently busy running a local split');
      return;
    }

    let resolveDone = () => {};
    const done = new Promise<void>(r => { resolveDone = () => r(undefined); });
    const session: HelperSession = {
      peerId,
      stream,
      worker: null,
      command: null,
      nextRemote: null,
      ringCandidate: null,
      ringNextPeer: null,
      ownCoopBridge: null,
      backend: null,
      isOwn,
      scope: helperScope,
      maxVramMb: 0,
      visibleDevices: '',
      abort: new AbortController(),
      done,
      resolveDone,
      reportPeer: peerId,
      attemptId: '',
    };
    const streamAbort = session.abort;
    const onStreamAbort = () => {
      if (session.ringNextPeer) {
        this.#network.sendTo?.(session.ringNextPeer, { type: 'pipeline_cancel', attempt_id: session.attemptId } satisfies PeerMessage<'pipeline_cancel'>);
        session.ringNextPeer = null;
      }
      if (session.ringCandidate) { try { session.ringCandidate.close('Upstream stream aborted'); } catch {} session.ringCandidate = null; }
      if (session.nextRemote) { try { session.nextRemote.close('Upstream stream aborted'); } catch {} }
      if (session.worker) { session.worker.stop().catch(() => {}); }
      stream.recv.stop?.(0n)?.catch?.(() => {});
      stream.send.reset?.(0n)?.catch?.(() => {});
    };
    streamAbort.signal.addEventListener('abort', onStreamAbort, { once: true });
    // Watch peer disconnect (`gone`) alongside control-plane `pipeline_cancel` so closing,
    // switching models, or crashing Head aborts in-flight shard downloads or GPU loads immediately
    // without touching iroh's SendStream/RecvStream mutexes.
    const onPeerGone = gonePeer => {
      if ((gonePeer === peerId || gonePeer === session.reportPeer) && !streamAbort.signal.aborted) {
        streamAbort.abort(new Error(`Peer ${gonePeer.slice(0, 8)} disconnected`));
      }
    };
    this.#network.on?.('gone', onPeerGone);

    try {
      session.backend = this.#settings.get('pipeline_backend') || 'auto';
      session.maxVramMb = this.#maxVramMb(session.scope);
      session.visibleDevices = this.#visibleDevices(session.scope);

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
          if (streamAbort.signal.aborted) break;
          log.warn(`[pipeline-helper] op=${frame.op} error: ${err?.message || err}`);
          await writeIrohFrame(stream.send, OP_ERROR, { error: err.message }).catch(() => {});
        }
      }
    } catch (err) {
      if (!streamAbort.signal.aborted) await reject(err.message);
    } finally {
      this.#network.off?.('gone', onPeerGone);
      streamAbort.signal.removeEventListener('abort', onStreamAbort);
      await this.#closeSession(session);
    }
  }

  async #ensureWorker(session: HelperSession) {
    if (session.worker) return session.worker;
    if (session.abort.signal.aborted) throw new Error('Stream aborted');
    session.command ??= await this.#resolveWorkerCommand({ autoInstall: true });
    if (session.abort.signal.aborted) throw new Error('Stream aborted');
    session.worker = await spawnStageWorker({ command: session.command, backend: session.backend, maxVramMb: session.maxVramMb, ramOffload: this.#ramOffload(), visibleDevices: session.visibleDevices });
    if (session.abort.signal.aborted) {
      await session.worker.stop().catch(() => {});
      throw new Error('Stream aborted');
    }
    this.#helping.set(session.peerId, {
      worker: session.worker,
      abort: session.abort,
      donePromise: session.done,
      reportPeer: session.reportPeer,
      attemptId: session.attemptId,
      model: null,
      start_layer: null,
      end_layer: null,
      backend: session.worker.info.backend ?? session.backend,
      device: session.worker.info.device ?? 'unknown',
    });
    this.#emit('changed');
    return session.worker;
  }

  // Whether this helper may open the next helper of a ring for a session of `scope`. The next
  // helper sees the request as this machine's own, so a session may reach only peers that would
  // serve it as they serve this machine in that scope: a friend's session never reaches this
  // owner's own machines, and a stranger's reaches only public pool peers, never a friend or an
  // own machine, which would grant it what their owners give this machine alone.
  #mayChainTo(nextPeer, scope: HelperSession['scope']) {
    const own = this.#settings.get('own_machines').includes(nextPeer);
    const friend = Boolean(this.#network.sharesGroupWith?.(nextPeer));
    const publicPeer = Boolean(this.#network.isPublicGpuPoolPeer?.(nextPeer));
    if (scope === 'own') return own || friend || publicPeer;
    if (scope === 'private') return !own && (friend || publicPeer);
    return !own && !friend && publicPeer;
  }

  async #answerInfo(session, frame) {
    const { worker, maxVramMb, stream } = session;
    const reply = await worker.client.request(OP_INFO, {});
    const meta = { ...reply.meta };
    if (maxVramMb > 0 && Number(meta.vram_mb) > 0) meta.vram_mb = Math.min(Number(meta.vram_mb), maxVramMb);
    if (frame.meta?.probe_next_peer_id) {
      const nextPeer = String(frame.meta.probe_next_peer_id);
      const nextConn = this.#network.connectionOf(nextPeer);
      const nextAllowed = this.#mayChainTo(nextPeer, session.scope);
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
          // Warm-up 1-RTT ping (completes QUIC handshake/MTU discovery) followed by a 16 KB burst
          // (fits inside initial CWND so high-RTT WAN links don't pay 4-RTT slow-start and falsely
          // fail as NAT blackholes, while still catching broken/blackholed UDP paths in 2s!).
          await probeClient.request(OP_INFO, { ping: true }, null, { timeoutMs: 2500 });
          const burst = Buffer.alloc(16 * 1024);
          const tBurst0 = performance.now();
          await probeClient.request(OP_INFO, { ping: true }, burst, { timeoutMs: 2500 });
          nextRttMs = Number((performance.now() - tBurst0).toFixed(1));
          nextReachable = nextRttMs <= 800;
          if (!nextReachable) {
            log.warn(`[pipeline-helper] Ring probe -> ${nextPeer.slice(0, 8)} too slow for 16KB burst (${nextRttMs} ms) — using Star QUIC`);
          }
        } catch (probeErr) {
          log.warn(`[pipeline-helper] Ring probe -> ${nextPeer.slice(0, 8)} unreachable: ${probeErr?.message || probeErr}`);
        } finally {
          probeClient?.close();
        }
      }
      meta.next_reachable = nextReachable;
      meta.next_rtt_ms = nextRttMs;
    }
    await writeIrohFrame(stream.send, OP_OK, meta);
  }

  async #answerOpen(session: HelperSession, frame) {
    const { peerId, stream, maxVramMb } = session;
    const startLayer = Number(frame.meta.start_layer);
    const endLayer = Number(frame.meta.end_layer);
    const tOpen0 = Date.now();
    log.warn(`[pipeline-helper] OP_OPEN ${frame.meta.repo || 'local'} [${startLayer}..${endLayer}) next=${frame.meta.next_peer_id ? String(frame.meta.next_peer_id).slice(0, 8) : 'none'}`);
    // Optional direct stage-to-stage ring chaining: kick off `next_open` IN PARALLEL with our
    // own shard download & GPU weight load so all N helpers in a ring boot simultaneously (Nx faster)!
    const nextChainPromise = this.#openNextInChain(session, frame);

    const reportPeer = typeof frame.meta.report_to_peer_id === 'string' && frame.meta.report_to_peer_id
      ? frame.meta.report_to_peer_id
      : peerId;
    const reportAttemptId = typeof frame.meta.attempt_id === 'string' ? frame.meta.attempt_id : '';
    session.reportPeer = reportPeer;
    session.attemptId = reportAttemptId;
    const curHelp = this.#helping.get(peerId);
    if (curHelp?.abort === session.abort) {
      this.#helping.set(peerId, {
        ...curHelp,
        reportPeer,
        attemptId: reportAttemptId,
        model: frame.meta.repo || frame.meta.model_name || curHelp.model,
        start_layer: Number.isFinite(startLayer) ? startLayer : curHelp.start_layer,
        end_layer: Number.isFinite(endLayer) ? endLayer : curHelp.end_layer,
      });
      this.#emit('changed');
    }
    const reporter: ProgressReporter = {
      last: null,
      send: (phase, prog = null) => {
        if (!reportAttemptId || !this.#network.sendTo) return;
        const p = prog || reporter.last || {};
        this.#network.sendTo(reportPeer, {
          type: 'pipeline_progress',
          attempt_id: reportAttemptId,
          phase,
          start_layer: startLayer,
          end_layer: endLayer,
          done_files: Number(p.done_files) || 0,
          total_files: Number(p.total_files) || 0,
          bytes_done: Number(p.bytes_done) || 0,
          bytes_total: Number(p.bytes_total) || 0,
          bps: phase === 'downloading' ? (Number(p.bps) || 0) : 0,
        } satisfies PeerMessage<'pipeline_progress'>);
      },
    };

    const ownOpenPromise = this.#openOwnStage(session, frame, startLayer, endLayer, reporter);

    const [{ modelInfo, reply }, nextOutcome] = await Promise.all([ownOpenPromise, nextChainPromise]);
    log.warn(`[pipeline-helper] OP_OPEN ready ${modelInfo.modelName} [${startLayer}..${endLayer}) in ${((Date.now() - tOpen0) / 1000).toFixed(1)}s chained=${Boolean(nextOutcome)}`);
    let chained = false;
    let chainDirect = false;
    let chainInfos = [];
    if (nextOutcome) {
      const { candidate, nextPeer, nextConn, nextReply } = nextOutcome;
      const gotChainInfos = [nextReply.meta, ...(nextReply.meta.chain_infos ?? [])];
      const expectedChainLen = Number(frame.meta.expected_chain_len || 0);
      if (expectedChainLen > 0 && gotChainInfos.length < expectedChainLen) {
        // Partial ring chain (a downstream hop failed): close `candidate` immediately so its GPU
        // frees VRAM before Head falls back to Star QUIC, preventing double-worker OOM on the same GPU.
        log.warn(`[pipeline-helper] Partial ring chain (${gotChainInfos.length}/${expectedChainLen}) -> closing ${nextPeer.slice(0, 8)} before Star fallback`);
        candidate.close();
      } else {
        session.nextRemote = candidate;
        chained = true;
        chainInfos = gotChainInfos;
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
    }
    let coopBridge = session.ownCoopBridge ?? this.#helping.get(peerId)?.coopBridge ?? null;
    if (frame.meta.coop_access && !coopBridge) {
      // Never let an untrusted public peer redirect this machine's co-op bridge to a third party;
      // force `coop_head_peer` to the authenticated requesting peer unless it is a trusted own/group peer.
      const trusted = this.#settings.get('own_machines').includes(peerId) || Boolean(this.#network.sharesGroupWith?.(peerId));
      const coopHeadPeer = trusted && frame.meta.coop_head_peer ? String(frame.meta.coop_head_peer) : peerId;
      const coopModelName = String(modelInfo.modelName || frame.meta.coop_model_name || 'pool-model');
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
      abort: session.abort,
      donePromise: session.done,
      reportPeer,
      attemptId: reportAttemptId,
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
  async #openNextInChain(session: HelperSession, frame) {
    if (!frame.meta.next_peer_id || !frame.meta.next_open) return null;
    const nextPeer = String(frame.meta.next_peer_id);
    const nextConn = this.#network.connectionOf(nextPeer);
    const nextAllowed = this.#mayChainTo(nextPeer, session.scope);
    if (!nextAllowed || !nextConn || nextConn.kind !== 'direct') {
      log.warn(`[pipeline-helper] Ring skip -> ${nextPeer.slice(0, 8)} allowed=${nextAllowed} conn=${nextConn?.kind || 'none'}`);
      return null;
    }
    let candidate = null;
    try {
      const openWithTimeout = (p, ms, label) => Promise.race([
        p,
        new Promise((_, rej) => { const t = setTimeout(() => rej(new Error(label)), ms); t.unref?.(); }),
      ]);
      const nextStream: any = await openWithTimeout(this.#network.openStreamTo(nextPeer), 2500, 'ring openStreamTo timeout');
      if (session.abort.signal.aborted) {
        nextStream.send.reset?.(0n)?.catch?.(() => {});
        nextStream.recv.stop?.(0n)?.catch?.(() => {});
        return null;
      }
      candidate = new RemoteStageClient(nextStream);
      session.ringCandidate = candidate;
      session.ringNextPeer = nextPeer;
      await candidate.init({ timeoutMs: 2500 });
      // Zero-spawn fast ping before OP_OPEN so blackholed cloud NAT fails in 2s instead of stalling!
      await candidate.request(OP_INFO, { ping: true }, null, { timeoutMs: 2500 });
      const nextReply = await candidate.request(OP_OPEN, frame.meta.next_open, null, { timeoutMs: 900_000 });
      session.ringCandidate = null;
      session.ringNextPeer = null;
      return { candidate, nextPeer, nextConn, nextReply };
    } catch (ringErr) {
      session.ringCandidate = null;
      session.ringNextPeer = null;
      log.warn(`[pipeline-helper] Ring chain -> ${nextPeer.slice(0, 8)} fallback: ${ringErr?.message || ringErr}`);
      candidate?.close();
      return null;
    }
  }

  // Finds (or downloads the shards of) the requested model and loads layers [startLayer, endLayer)
  // into the local worker, respawning the worker if it stopped meanwhile.
  async #openOwnStage(session: HelperSession, frame, startLayer: number, endLayer: number, reporter: ProgressReporter) {
    // Owner-controlled guardrails for non-owner peers (friends & Public Swarm).
    const rawAllowList = this.#settings.get('pipeline_helper_models');
    const allowList = Array.isArray(rawAllowList)
      ? rawAllowList.map(m => String(m).trim().toLowerCase()).filter(Boolean)
      : [];
    if (!session.isOwn && allowList.length > 0) {
      const reqRepo = String(frame.meta.repo || '').trim().toLowerCase();
      const reqName = String(frame.meta.model_name || '').trim().toLowerCase();
      const matched = (reqRepo && allowList.includes(reqRepo)) || (reqName && allowList.includes(reqName));
      if (!matched) {
        throw new Error('This GPU only serves models approved by its owner');
      }
    }
    const cachedOnly = !session.isOwn && Boolean(this.#settings.get('pipeline_helper_cached_only'));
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
      if (cachedOnly) {
        throw new Error('This GPU only serves models already cached on disk (remote downloads are disabled)');
      }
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
    if (cachedOnly && needsDownload) {
      throw new Error('This GPU only serves models already cached on disk (remote downloads are disabled)');
    }
    if (needsDownload && frame.meta.auto_download && frame.meta.repo && Number(frame.meta.num_layers) > 0) {
      const targetBase = this.#modelsDir() || this.#hfCacheDir;
      const safeOrigin = validateRemoteShardOrigin(frame.meta.shard_origin, {
        allowLocalTestOrigin: this.#allowLocalTestOrigin,
      });
      const initialPath = validateRemoteShardPath(targetBase, frame.meta.repo, frame.meta.revision || 'main');
      const pinnedRev = await resolveShardRevision({
        origin: safeOrigin,
        repo: initialPath.cleanRepo,
        revision: initialPath.cleanRev,
        signal: session.abort.signal,
      });
      const { cleanRepo, cleanRev, targetDir } = validateRemoteShardPath(targetBase, initialPath.cleanRepo, pinnedRev);
      const destDir = resolvedInfo?.dir ?? targetDir;
      const maxCacheBytes = this.#maxShardCacheBytes();
      if (this.#modelsDir() && maxCacheBytes > 0) {
        await enforceShardDiskCap({ modelsDir: this.#modelsDir(), maxBytes: maxCacheBytes, preserveDir: destDir }).catch(() => {});
      }
      let lastProgSentAt = 0;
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
        signal: session.abort.signal,
        concurrency: 6,
        onProgress: p => {
          if (session.abort.signal.aborted) return;
          reporter.last = p;
          const now = Date.now();
          if (p.done_files < p.total_files && now - lastProgSentAt < 750) return;
          lastProgSentAt = now;
          reporter.send('downloading', p);
        },
      });
      if (session.abort.signal.aborted) throw new Error('Stream aborted');
      if (this.#modelsDir() && maxCacheBytes > 0) {
        await enforceShardDiskCap({ modelsDir: this.#modelsDir(), maxBytes: maxCacheBytes, preserveDir: destDir }).catch(() => {});
      }
      this.#refreshCachedModels().catch(() => {});
      resolvedInfo = await describeModelDir(destDir);
    }
    reporter.send('loading', reporter.last);
    const envTp = Math.max(0, Math.min(8, Math.floor(Number(process.env.USWARM_LOCAL_TP || 0) || 0)));
    const reqTp = Math.max(1, Math.min(8, Math.floor(Number(frame.meta.tp_size || envTp || 1) || 1)));
    const curTp = Number(session.worker?.info?.tp_size || session.tpSize || 1);
    if (session.worker.client.closed || (reqTp > 1 && curTp !== reqTp)) {
      log.warn(`[pipeline-helper] ${session.worker.client.closed ? 'Stage worker closed before OP_OPEN' : `Respawning stage worker with TP=${reqTp}`}…`);
      await session.worker.stop().catch(() => {});
      session.tpSize = reqTp;
      session.worker = await spawnStageWorker({ command: session.command, backend: session.backend, tpSize: reqTp, maxVramMb: session.maxVramMb, ramOffload: this.#ramOffload(), visibleDevices: session.visibleDevices });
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
      // Sizes the KV cache the worker sets aside. No head of ours sends it; another owner's peer is
      // never let set it, or one number could take all of this machine's memory.
      ...(session.isOwn && frame.meta.max_seq_len ? { max_seq_len: Number(frame.meta.max_seq_len) } : {}),
      ...(frame.meta.quantize_bits ? { quantize_bits: Number(frame.meta.quantize_bits) } : {}),
      ...(reqTp > 1 ? { tp_size: reqTp } : {}),
      ...(Array.isArray(frame.meta.eagle3_tap_layers) ? { eagle3_tap_layers: frame.meta.eagle3_tap_layers } : {}),
      ...(safeEagleRepo ? { eagle3_repo: safeEagleRepo } : {}),
    });
    reporter.send('ready', reporter.last);
    return { modelInfo: resolvedInfo, reply: openReply };
  }

  // Runs a forward through the local worker and, on a ring, on through the next helper. Resolves to
  // false when the next hop failed (the error is sent and the stream should end), else true.
  async #answerForward(session, frame) {
    const { worker, nextRemote, stream } = session;
    const tFwd0 = Date.now();
    const fwdTag = frame.meta?.helper || (frame.meta?.token_ids ? `tok=${frame.meta.token_ids.length}` : `seq=${frame.meta?.seq_len}`);
    const safeMeta = {
      helper: frame.meta?.helper ?? null,
      session_id: frame.meta?.session_id ?? null,
      seq_len: frame.meta?.seq_len ?? null,
      batch_size: frame.meta?.batch_size ?? null,
      wire_dtype: frame.meta?.wire_dtype ?? null,
    };
    const slowLocal = setTimeout(() => log.warn(`[pipeline-helper] STUCK >15s in local worker: ${fwdTag} meta=${JSON.stringify(safeMeta)}`), 15_000);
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
        log.warn(`[pipeline-helper] downstream ring hop failed: ${ringFwdErr?.message || ringFwdErr}`);
        await writeIrohFrame(stream.send, OP_ERROR, { error: ringFwdErr?.message || 'Downstream ring stage failed' }).catch(() => {});
        return false;
      }
      const tNext = Date.now() - tNext0;
      if (tLocal + tNext > 2000) log.warn(`[pipeline-helper] slow fwd ${fwdTag} local=${tLocal}ms next=${tNext}ms`);
      const mergedMeta = {
        ...downstream.meta,
        ...(localReply.meta?.decoded_delta ? { decoded_delta: localReply.meta.decoded_delta } : {}),
        ...(localReply.meta?.decoded_deltas ? { decoded_deltas: localReply.meta.decoded_deltas } : {}),
      };
      await writeIrohFrame(stream.send, OP_OK, mergedMeta, downstream.payload);
    } else {
      if (tLocal > 2000) log.warn(`[pipeline-helper] slow local ${fwdTag} local=${tLocal}ms`);
      await writeIrohFrame(stream.send, OP_OK, localReply.meta, localReply.payload);
    }
    return true;
  }

  async #closeSession(session: HelperSession) {
    const { peerId, worker } = session;
    log.warn(`[pipeline-helper] stream closed for ${peerId.slice(0, 8)}`);
    if (session.ringCandidate) { try { session.ringCandidate.close(); } catch {} session.ringCandidate = null; }
    if (session.nextRemote) session.nextRemote.close();
    const entry = this.#helping.get(peerId);
    if (entry?.abort === session.abort || entry?.worker === worker) {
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
    session.resolveDone();
  }
}
