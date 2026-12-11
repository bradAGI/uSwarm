// Multi-peer pipeline-parallel inference cluster (Apple MLX + NVIDIA CUDA + AMD ROCm)
// over Sidecar's authenticated secondary iroh QUIC streams ("SP01").
//
// - Own paired machines (`own_machines`) only for Slice 1.
// - Helper side: accepts "SP01" binary QUIC streams from paired peers, verifies the requested
//   model revision exists locally inside allowed folders, spawns a local stage worker on a
//   private Unix socket, and pumps OP_INFO / OP_OPEN / OP_FORWARD / OP_TRUNCATE / OP_CLOSE frames.
// - Head side: probes each paired helper's GPU profile (`OP_INFO`), splits layers proportionally
//   to memory bandwidth/VRAM (`computeLayerSplits`), spawns Stage 0 locally, opens secondary QUIC
//   streams to each remote stage, and exposes a standard local OpenAI-compatible HTTP server
//   (`/v1/models`, `/v1/chat/completions`) that Sidecar's EngineRegistry lists and fingerprints
//   like any other local engine.
// - Designed for monotonic compute scaling:
//   * Multi-stage weighted layer sharding (faster GPUs take more layers).
//   * Head-node speculative drafting + shared-seed local sampling on the final stage + piggybacked
//     `truncate_to` + MXFP8 multi-position wire compression.
//   * Replica-aware pool: when multiple independent pipelines/replicas are active, concurrent
//     requests are routed least-in-flight so total tok/s scales linearly with added GPUs.

import { spawn } from 'node:child_process';
import { randomInt, randomUUID } from 'node:crypto';
import { EventEmitter } from 'node:events';
import { access, constants, mkdtemp, readFile, realpath, rm } from 'node:fs/promises';
import { createServer } from 'node:http';
import { connect as connectSocket } from 'node:net';
import { homedir, tmpdir } from 'node:os';
import { basename, dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import { ClusterError } from './cluster-programs.js';
import {
  OP_CLOSE,
  OP_ERROR,
  OP_FORWARD,
  OP_INFO,
  OP_OK,
  OP_OPEN,
  OP_TRUNCATE,
  PIPELINE_MAGIC,
  SocketFrameClient,
  computeLayerSplits,
  planReplicas,
  readIrohFrame,
  writeIrohChunked,
  writeIrohFrame,
} from './pipeline-wire.js';

const HERE = dirname(fileURLToPath(import.meta.url));
const RAW_STAGE_SERVER = resolve(HERE, '../workers/pipeline/stage_server.py');
export const DEFAULT_STAGE_SERVER = RAW_STAGE_SERVER.replace(/app\.asar([\\/])/, 'app.asar.unpacked$1');

const STATUS = { stopped: 'stopped', starting: 'starting', running: 'running', failed: 'failed' };
const WORKER_READY_TIMEOUT_MS = 60_000;
const MAX_HTTP_BODY_BYTES = 10 * 1024 * 1024;
const DEFAULT_SPECULATIVE_K = 5;
const PREFILL_CHUNK_TOKENS = 512;
const NOT_OWN = 'This machine helps only machines its owner paired with it';

// Extracts `{ repo, revision }` if `dirPath` is inside a standard Hugging Face cache snapshot
// (`.../models--org--repo/snapshots/<rev>`), else derives a clean local repo id + dir name.
export async function describeModelDir(dirPath) {
  const real = await realpath(dirPath);
  const configPath = join(real, 'config.json');
  const rawConfig = JSON.parse(await readFile(configPath, 'utf8'));
  const config = rawConfig.text_config && typeof rawConfig.text_config === 'object' ? rawConfig.text_config : rawConfig;
  const numLayers = Number(config.num_hidden_layers);
  if (!Number.isInteger(numLayers) || numLayers < 1) {
    throw new ClusterError(400, `Model config at ${dirPath} is missing a valid num_hidden_layers`);
  }
  let repo = null;
  let revision = null;
  const parts = real.split(/[\\/]/);
  const snapIdx = parts.lastIndexOf('snapshots');
  if (snapIdx >= 1 && snapIdx + 1 < parts.length && parts[snapIdx - 1].startsWith('models--')) {
    repo = parts[snapIdx - 1].slice('models--'.length).replace(/--/g, '/');
    revision = parts[snapIdx + 1];
  }
  const modelName = repo || basename(real);
  return { dir: real, repo, revision, modelName, numLayers, hiddenSize: Number(config.hidden_size) || 0, config };
}

// Safely resolves a remote helper's local model directory for `{ repo, revision }`.
// Never accepts arbitrary paths from a peer: checks only explicitly allowed local roots.
async function resolveHelperModelDir({ repo, revision, configuredDir, modelsDir, hfCacheDir }) {
  const candidates = [];
  if (configuredDir) candidates.push(configuredDir);
  if (repo && revision && /^[A-Za-z0-9._-]+\/[A-Za-z0-9._-]+$/.test(repo) && /^[A-Za-z0-9._-]+$/.test(revision)) {
    const safeRepoDir = `models--${repo.replace('/', '--')}`;
    if (hfCacheDir) candidates.push(join(hfCacheDir, safeRepoDir, 'snapshots', revision));
    if (modelsDir) {
      candidates.push(join(modelsDir, safeRepoDir, 'snapshots', revision));
      candidates.push(join(modelsDir, repo.replace('/', '--')));
      candidates.push(join(modelsDir, basename(repo)));
    }
  }
  for (const cand of candidates) {
    try {
      const info = await describeModelDir(cand);
      if (repo && info.repo && info.repo !== repo) continue;
      if (revision && info.revision && info.revision !== revision) continue;
      return info;
    } catch {}
  }
  throw new ClusterError(404, `Matching model snapshot (${repo ?? 'local'}${revision ? `@${revision.slice(0, 8)}` : ''}) not found on this helper`);
}

// Spawns a stage worker subprocess on a fresh private Unix domain socket and resolves to a connected client.
async function spawnStageWorker({ command, backend = 'auto', device = 'auto', timeoutMs = WORKER_READY_TIMEOUT_MS }) {
  const dir = await mkdtemp(join(tmpdir(), 'sidecar-stage-'));
  const socketPath = join(dir, 'stage.sock');
  const [bin, ...baseArgs] = command;
  const args = [...baseArgs, '--socket', socketPath, '--backend', backend, '--device', device];
  const child = spawn(bin, args, { stdio: ['ignore', 'pipe', 'pipe'] });

  let stderrTail = '';
  child.stderr.on('data', chunk => {
    stderrTail = (stderrTail + chunk.toString('utf8')).slice(-4000);
  });

  const readyInfo = await new Promise((resolveReady, rejectReady) => {
    let stdoutBuf = '';
    const timer = setTimeout(() => {
      cleanup().catch(() => {});
      rejectReady(new ClusterError(504, `Stage worker did not become ready within ${timeoutMs}ms${stderrTail ? `: ${stderrTail.trim()}` : ''}`));
    }, timeoutMs);
    timer.unref();

    const onExit = (code, signal) => {
      clearTimeout(timer);
      rejectReady(new ClusterError(500, `Stage worker exited early (${signal ?? code})${stderrTail ? `: ${stderrTail.trim()}` : ''}`));
    };
    child.once('exit', onExit);
    child.once('error', err => {
      clearTimeout(timer);
      rejectReady(new ClusterError(500, `Could not start stage worker (${bin}): ${err.message}`));
    });
    child.stdout.on('data', chunk => {
      stdoutBuf += chunk.toString('utf8');
      const nl = stdoutBuf.indexOf('\n');
      if (nl === -1) return;
      const line = stdoutBuf.slice(0, nl).trim();
      clearTimeout(timer);
      child.off('exit', onExit);
      try {
        const parsed = JSON.parse(line);
        if (!parsed.ready) throw new Error('Missing ready flag');
        resolveReady(parsed);
      } catch (err) {
        rejectReady(new ClusterError(500, `Unexpected stage worker banner: ${line}`));
      }
    });
  });

  const socket = await new Promise((resolveSock, rejectSock) => {
    const s = connectSocket(socketPath);
    s.once('connect', () => resolveSock(s));
    s.once('error', rejectSock);
  });
  const client = new SocketFrameClient(socket);

  async function cleanup() {
    client.close();
    if (child.exitCode === null && !child.killed) {
      child.kill('SIGTERM');
      await new Promise(r => {
        const t = setTimeout(() => {
          if (child.exitCode === null) child.kill('SIGKILL');
          r();
        }, 2500);
        t.unref();
        child.once('exit', () => { clearTimeout(t); r(); });
      });
    }
    await rm(dir, { recursive: true, force: true }).catch(() => {});
  }

  return { child, client, info: readyInfo, stop: cleanup };
}

// Wraps a remote stage reachable over a secondary iroh QUIC binary stream with the exact same
// `.request(op, meta, payload)` interface as a local `SocketFrameClient`.
class RemoteStageClient {
  #stream;
  #queue = Promise.resolve();
  #closed = false;

  constructor(stream) {
    this.#stream = stream;
  }

  get closed() {
    return this.#closed;
  }

  async init() {
    await writeIrohChunked(this.#stream.send, PIPELINE_MAGIC);
  }

  request(op, meta = {}, payload = null) {
    const run = this.#queue.then(async () => {
      if (this.#closed) throw new Error('Remote stage stream is closed');
      await writeIrohFrame(this.#stream.send, op, meta, payload);
      const reply = await readIrohFrame(this.#stream.recv);
      if (reply.op === OP_ERROR) {
        throw new Error(reply.meta?.error || 'Remote pipeline stage error');
      }
      return reply;
    });
    this.#queue = run.then(() => {}, () => {});
    return run;
  }

  close() {
    if (this.#closed) return;
    this.#closed = true;
    this.#stream.send.finish().catch(() => {});
    this.#stream.recv.stop(0n).catch(() => {});
  }
}

// One active N-stage pipeline replica: Stage 0 (local) + Stages 1..N-1 (remote over iroh QUIC).
// Concurrent sessions interleave naturally across stages (while Session A is traversing iroh QUIC
// or running on Stage 1, Session B computes on Stage 0) — maximizing GPU utilization & aggregate tok/s!
class PipelineReplica {
  #headWorker;
  #stages; // [{ role: 'local' | 'remote', peerId, client, start_layer, end_layer, info }]
  #modelInfo;
  #wireDtype;
  #eosIds;
  #hasDraft;
  #needsPleIds;
  #inFlight = 0;
  #onStats;

  constructor({ headWorker, stages, modelInfo, wireDtype = 'auto', eosIds = [], hasDraft = false, onStats = null }) {
    this.#headWorker = headWorker;
    this.#stages = stages;
    this.#modelInfo = modelInfo;
    this.#wireDtype = wireDtype;
    this.#eosIds = new Set(eosIds);
    this.#hasDraft = hasDraft;
    this.#needsPleIds = stages.some(s => Boolean(s.info?.needs_ple_ids)) || Boolean(modelInfo.config?.ple_layer_ids?.length);
    this.#onStats = onStats;
  }

  get inFlight() {
    return this.#inFlight;
  }

  describe() {
    return {
      model: this.#modelInfo.modelName,
      repo: this.#modelInfo.repo,
      revision: this.#modelInfo.revision,
      num_layers: this.#modelInfo.numLayers,
      speculative: this.#hasDraft,
      stages: this.#stages.map(s => ({
        role: s.role,
        peer_id: s.peerId,
        start_layer: s.start_layer,
        end_layer: s.end_layer,
        backend: s.info?.backend ?? 'unknown',
        device: s.info?.device ?? 'unknown',
        vram_mb: s.info?.vram_mb ?? 0,
        bandwidth_gbps: s.info?.bandwidth_gbps ?? 0,
        active_mb: s.info?.active_mb ?? 0,
      })),
    };
  }

  #wireForSeqLen(seqLen) {
    if (this.#wireDtype === 'bf16' || this.#wireDtype === 'mxfp8') return this.#wireDtype;
    // Choose by frame size: lossless BF16 for single-token decode, MXFP8 for multi-token prefill/verify.
    return seqLen > 1 ? 'mxfp8' : 'bf16';
  }

  async #forwardAllStages(sessionId, { tokenIds, truncateTo = null, draftIds = null, decodePrevIds = null, temperature = 0, topP = 1, seed = null, onDecodedDelta = null }) {
    const seqLen = tokenIds.length;
    const wire = this.#wireForSeqLen(seqLen);
    const samplingFields = {
      ...(temperature > 0 ? { temperature } : {}),
      ...(topP < 1 ? { top_p: topP } : {}),
      ...(temperature > 0 && seed !== null ? { seed } : {}),
      ...(draftIds ? { draft_ids: draftIds } : {}),
    };
    let currentMeta = {
      session_id: sessionId,
      token_ids: tokenIds,
      out_wire_dtype: wire,
      ...(truncateTo !== null ? { truncate_to: truncateTo } : {}),
      ...(decodePrevIds?.length ? { decode_prev_ids: decodePrevIds } : {}),
    };
    let currentPayload = null;

    for (let i = 0; i < this.#stages.length; i++) {
      const stage = this.#stages[i];
      const isFirst = i === 0;
      const isLast = i === this.#stages.length - 1;
      const reqMeta = isFirst
        ? { ...currentMeta, ...(isLast ? samplingFields : {}) }
        : {
            session_id: sessionId,
            seq_len: currentMeta.seq_len,
            wire_dtype: currentMeta.wire_dtype,
            // Only transmit token_ids on downstream hops for models with Per-Layer Embeddings (Qwen4-MoE).
            ...(this.#needsPleIds ? { token_ids: tokenIds } : {}),
            ...(truncateTo !== null ? { truncate_to: truncateTo } : {}),
            ...(isLast ? samplingFields : { out_wire_dtype: wire }),
          };
      const reply = await stage.client.request(OP_FORWARD, reqMeta, isFirst ? null : currentPayload);
      if (isFirst && reply.meta.decoded_delta && onDecodedDelta) {
        onDecodedDelta(reply.meta.decoded_delta);
      }
      currentMeta = reply.meta;
      currentPayload = reply.payload;
    }
    return currentMeta;
  }

  async #forwardFromStage1(sessionId, stage0Meta, stage0Payload, { tokenIds, truncateTo = null, draftIds = null, temperature = 0, topP = 1, seed = null }) {
    const wire = this.#wireForSeqLen(stage0Meta.seq_len);
    const samplingFields = {
      ...(temperature > 0 ? { temperature } : {}),
      ...(topP < 1 ? { top_p: topP } : {}),
      ...(temperature > 0 && seed !== null ? { seed } : {}),
      ...(draftIds ? { draft_ids: draftIds } : {}),
    };
    let currentMeta = stage0Meta;
    let currentPayload = stage0Payload;
    for (let i = 1; i < this.#stages.length; i++) {
      const stage = this.#stages[i];
      const isLast = i === this.#stages.length - 1;
      const reqMeta = {
        session_id: sessionId,
        seq_len: currentMeta.seq_len,
        wire_dtype: currentMeta.wire_dtype,
        ...(this.#needsPleIds ? { token_ids: tokenIds } : {}),
        ...(truncateTo !== null ? { truncate_to: truncateTo } : {}),
        ...(isLast ? samplingFields : { out_wire_dtype: wire }),
      };
      const reply = await stage.client.request(OP_FORWARD, reqMeta, currentPayload);
      currentMeta = reply.meta;
      currentPayload = reply.payload;
    }
    return currentMeta;
  }

  async #closeSession(sessionId) {
    await Promise.allSettled(this.#stages.map(s => s.client.request(OP_CLOSE, { session_id: sessionId })));
  }

  // Runs one chat completion end-to-end across all stages, interleaving concurrently with other
  // sessions at the hop level (no whole-request lock!) and piggybacking streaming detokenization
  // onto Stage 0 forward calls (zero extra IPC round-trips per token!).
  async generate({ messages, maxTokens = 256, temperature = 0, topP = 1, seed = null, thinking = null, signal = null, onToken = null }) {
    this.#inFlight++;
    const sessionId = randomUUID();
    const useSeed = seed ?? randomInt(1, 0x7fffffff);
    const tStart = performance.now();
    let firstTokenMs = null;
    let specDrafted = 0;
    let specAccepted = 0;
    let specK = DEFAULT_SPECULATIVE_K;
    let specPauseSteps = 0;
    try {
      if (signal?.aborted) throw new Error('Request canceled');
      const tokRes = await this.#headWorker.client.request(OP_FORWARD, {
        helper: 'tokenize',
        messages,
        ...(thinking === false ? { thinking: false } : {}),
      });
      const promptIds = tokRes.meta.token_ids ?? [];
      if (Array.isArray(tokRes.meta.eos_token_ids)) {
        for (const id of tokRes.meta.eos_token_ids) this.#eosIds.add(id);
      }
      if (!promptIds.length) throw new Error('Empty prompt after tokenization');

      // Chunked prefill (512-token micro-chunks) keeps memory & wire frames bounded on long prompts.
      let lastReply = null;
      for (let offset = 0; offset < promptIds.length; offset += PREFILL_CHUNK_TOKENS) {
        if (signal?.aborted) throw new Error('Request canceled');
        const chunk = promptIds.slice(offset, offset + PREFILL_CHUNK_TOKENS);
        lastReply = await this.#forwardAllStages(sessionId, {
          tokenIds: chunk,
          temperature,
          topP,
          seed: useSeed,
        });
      }

      const generatedIds = [];
      let emittedText = '';
      let pendingDecodeIds = [];
      let finishReason = 'length';
      let pendingTruncate = null;
      let kvLen = promptIds.length;

      const emitDelta = delta => {
        if (!delta) return;
        emittedText += delta;
        onToken?.(delta);
      };

      const recordNewTokens = newIds => {
        const accepted = [];
        let hitStop = false;
        for (const id of newIds) {
          if (this.#eosIds.has(id)) {
            finishReason = 'stop';
            hitStop = true;
            break;
          }
          generatedIds.push(id);
          accepted.push(id);
          if (generatedIds.length >= maxTokens) {
            finishReason = 'length';
            hitStop = true;
            break;
          }
        }
        if (onToken && accepted.length) pendingDecodeIds.push(...accepted);
        return hitStop;
      };

      let firstTok = lastReply.tokens?.[0];
      if (firstTok === undefined) throw new Error('Final stage returned no token');
      firstTokenMs = Math.round(performance.now() - tStart);
      let done = recordNewTokens([firstTok]);
      let nextInputTok = firstTok;
      let draftSynced = false;

      while (!done && generatedIds.length < maxTokens) {
        if (signal?.aborted) throw new Error('Request canceled');
        const toDecode = pendingDecodeIds.length ? pendingDecodeIds : null;
        pendingDecodeIds = [];

        if (this.#hasDraft && specPauseSteps === 0 && maxTokens - generatedIds.length >= 2) {
          const k = Math.min(specK, maxTokens - generatedIds.length);
          const draftSeedTokens = draftSynced ? [nextInputTok] : [...promptIds, nextInputTok];
          // Fused draft + Stage 0 forward in ONE single local RPC (zero extra IPC hop!).
          const fused = await this.#headWorker.client.request(OP_FORWARD, {
            helper: 'draft_and_forward',
            session_id: sessionId,
            next_token: nextInputTok,
            draft_seed_tokens: draftSeedTokens,
            k,
            out_wire_dtype: this.#wireForSeqLen(1 + k),
            ...(temperature > 0 ? { temperature } : {}),
            ...(topP < 1 ? { top_p: topP } : {}),
            ...(temperature > 0 ? { seed: useSeed } : {}),
            ...(pendingTruncate !== null ? { truncate_to: pendingTruncate } : {}),
            ...(toDecode ? { decode_prev_ids: toDecode } : {}),
          });
          if (fused.meta.decoded_delta) emitDelta(fused.meta.decoded_delta);
          draftSynced = true;
          const draftIds = fused.meta.draft_ids ?? [];
          if (draftIds.length) {
            const verifyReply = await this.#forwardFromStage1(sessionId, fused.meta, fused.payload, {
              tokenIds: [nextInputTok, ...draftIds],
              truncateTo: pendingTruncate,
              draftIds,
              temperature,
              topP,
              seed: useSeed,
            });
            const accepted = Number(verifyReply.accepted_count ?? 0);
            specDrafted += draftIds.length;
            specAccepted += accepted;
            // Dynamically adapt draft length k to maximize tok/s and prevent slowdowns on low acceptance.
            const rate = accepted / draftIds.length;
            if (rate >= 0.85) specK = Math.min(8, specK + 1);
            else if (rate < 0.35) specK = Math.max(2, specK - 1);
            if (specDrafted >= 15 && (specAccepted / specDrafted) < 0.25) specPauseSteps = 8;

            const emitted = verifyReply.tokens ?? [];
            kvLen += 1 + accepted;
            pendingTruncate = accepted < draftIds.length ? kvLen : null;
            done = recordNewTokens(emitted);
            nextInputTok = emitted.at(-1);
            continue;
          }
        }
        if (specPauseSteps > 0) specPauseSteps--;

        const stepReply = await this.#forwardAllStages(sessionId, {
          tokenIds: [nextInputTok],
          truncateTo: pendingTruncate,
          decodePrevIds: toDecode,
          temperature,
          topP,
          seed: useSeed,
          onDecodedDelta: emitDelta,
        });
        kvLen += 1;
        pendingTruncate = null;
        const nextTok = stepReply.tokens?.[0];
        if (nextTok === undefined) break;
        done = recordNewTokens([nextTok]);
        nextInputTok = nextTok;
      }

      // Flush any final un-emitted token(s) once at end of generation.
      const finalDec = await this.#headWorker.client.request(OP_FORWARD, {
        helper: 'decode',
        token_ids: generatedIds,
      });
      const fullText = finalDec.meta.text ?? '';
      if (onToken && fullText.length > emittedText.length) {
        onToken(fullText.slice(emittedText.length));
      }

      const elapsedSec = Math.max(0.001, (performance.now() - tStart) / 1000);
      const tokPerSec = Number((generatedIds.length / elapsedSec).toFixed(1));
      this.#onStats?.({
        tokens_per_second: tokPerSec,
        first_token_ms: firstTokenMs,
        speculative_accept_rate: specDrafted > 0 ? Number((specAccepted / specDrafted).toFixed(2)) : null,
      });

      return {
        text: fullText,
        finishReason,
        usage: {
          prompt_tokens: promptIds.length,
          completion_tokens: generatedIds.length,
          total_tokens: promptIds.length + generatedIds.length,
        },
      };
    } finally {
      await this.#closeSession(sessionId);
      this.#inFlight--;
    }
  }

  async stop() {
    for (const s of this.#stages) {
      if (s.role === 'remote') s.client.close();
    }
    await this.#headWorker.stop();
  }
}

// Minimal loopback OpenAI-compatible HTTP server wrapping one or more PipelineReplicas.
// When multiple replicas are present, routes each incoming request to the least-in-flight replica
// so aggregate throughput scales linearly as more GPUs are added.
function startOpenAiBridge({ modelInfo, replicas }) {
  const server = createServer(async (req, res) => {
    try {
      const url = new URL(req.url, 'http://127.0.0.1');
      if (req.method === 'GET' && url.pathname === '/v1/models') {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({
          object: 'list',
          data: [{
            id: modelInfo.modelName,
            object: 'model',
            owned_by: 'sidecar-pipeline',
            root: modelInfo.dir,
          }],
        }));
        return;
      }
      if (req.method === 'POST' && url.pathname === '/v1/chat/completions') {
        const chunks = [];
        let size = 0;
        for await (const chunk of req) {
          size += chunk.length;
          if (size > MAX_HTTP_BODY_BYTES) {
            res.writeHead(413, { 'content-type': 'application/json' });
            res.end(JSON.stringify({ error: { message: 'Request too large' } }));
            return;
          }
          chunks.push(chunk);
        }
        const body = JSON.parse(Buffer.concat(chunks).toString('utf8'));
        const messages = Array.isArray(body.messages) ? body.messages : [];
        const maxTokens = Math.max(1, Math.min(Number(body.max_tokens) || 256, 8192));
        const temperature = typeof body.temperature === 'number' ? body.temperature : 0;
        const topP = typeof body.top_p === 'number' ? body.top_p : 1;
        const seed = Number.isInteger(body.seed) ? body.seed : null;
        const thinking = body.chat_template_kwargs?.enable_thinking === false || body.reasoning_effort === 'none' ? false : null;
        const stream = Boolean(body.stream);

        // Pick least-in-flight replica so added GPU pipelines increase aggregate throughput monotonically.
        const replica = replicas.reduce((best, r) => (r.inFlight < best.inFlight ? r : best), replicas[0]);
        const controller = new AbortController();
        res.on('close', () => {
          if (!res.writableEnded) controller.abort();
        });

        const completionId = `chatcmpl-${randomUUID().slice(0, 12)}`;
        const created = Math.floor(Date.now() / 1000);

        if (stream) {
          res.writeHead(200, {
            'content-type': 'text/event-stream',
            'cache-control': 'no-cache',
            connection: 'keep-alive',
          });
          const result = await replica.generate({
            messages,
            maxTokens,
            temperature,
            topP,
            seed,
            thinking,
            signal: controller.signal,
            onToken: delta => {
              if (res.writableEnded || controller.signal.aborted) return;
              res.write(`data: ${JSON.stringify({
                id: completionId,
                object: 'chat.completion.chunk',
                created,
                model: modelInfo.modelName,
                choices: [{ index: 0, delta: { role: 'assistant', content: delta }, finish_reason: null }],
              })}\n\n`);
            },
          });
          if (!res.writableEnded) {
            res.write(`data: ${JSON.stringify({
              id: completionId,
              object: 'chat.completion.chunk',
              created,
              model: modelInfo.modelName,
              choices: [{ index: 0, delta: {}, finish_reason: result.finishReason }],
              usage: result.usage,
            })}\n\n`);
            res.write('data: [DONE]\n\n');
            res.end();
          }
          return;
        }

        const result = await replica.generate({
          messages,
          maxTokens,
          temperature,
          topP,
          seed,
          thinking,
          signal: controller.signal,
        });
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({
          id: completionId,
          object: 'chat.completion',
          created,
          model: modelInfo.modelName,
          choices: [{ index: 0, message: { role: 'assistant', content: result.text }, finish_reason: result.finishReason }],
          usage: result.usage,
        }));
        return;
      }

      res.writeHead(404, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ error: { message: 'Not found' } }));
    } catch (err) {
      if (!res.headersSent) {
        res.writeHead(500, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ error: { message: err.message } }));
      } else if (!res.writableEnded) {
        res.end();
      }
    }
  });

  return new Promise((resolveSrv, rejectSrv) => {
    server.once('error', rejectSrv);
    server.listen(0, '127.0.0.1', () => {
      const { port } = server.address();
      resolveSrv({
        url: `http://127.0.0.1:${port}/v1`,
        close: () => new Promise(r => server.close(() => r())),
      });
    });
  });
}

// Coordinates both the Helper side (answering "SP01" iroh QUIC streams from paired peers) and the
// Head side (orchestrating 2..N stages + exposing a local OpenAI engine URL to Sidecar).
export class PipelineCluster extends EventEmitter {
  #settings;
  #network;
  #modelsDir;
  #hfCacheDir;
  #workerCommand;
  #status = STATUS.stopped;
  #error = null;
  #run = null; // { bridge, replicas, modelInfo, helpers }
  #lastStats = null; // { tokens_per_second, first_token_ms, speculative_accept_rate }
  #helping = new Map(); // peerId -> { worker, start_layer, end_layer, model, backend, device }
  #queue = Promise.resolve();

  constructor({
    settings,
    network,
    modelsDir = () => '',
    hfCacheDir = join(homedir(), '.cache', 'huggingface', 'hub'),
    workerCommand = null,
  }) {
    super();
    this.#settings = settings;
    this.#network = network;
    this.#modelsDir = typeof modelsDir === 'function' ? modelsDir : () => modelsDir;
    this.#hfCacheDir = hfCacheDir;
    this.#workerCommand = workerCommand;

    network.handleStream(PIPELINE_MAGIC, (peerId, stream) => this.handleStream(peerId, stream));
    network.on('gone', peerId => this.#peerGone(peerId));
  }

  get url() {
    return this.#status === STATUS.running ? this.#run?.bridge.url ?? null : null;
  }

  engineUrls() {
    return this.url ? [this.url] : [];
  }

  engineAt(url) {
    if (!url || url !== this.url || !this.#run) return null;
    return {
      mode: 'pipeline',
      helpers: this.#run.helpers.map(peerId => ({ peer_id: peerId })),
      stages: this.#run.replicas[0]?.describe().stages ?? [],
    };
  }

  state() {
    const firstReplica = this.#run?.replicas[0]?.describe() ?? null;
    return {
      status: this.#status,
      error: this.#error,
      url: this.url,
      model: firstReplica?.model ?? null,
      repo: firstReplica?.repo ?? null,
      revision: firstReplica?.revision ?? null,
      speculative: Boolean(firstReplica?.speculative),
      replicas: this.#run?.replicas.length ?? 0,
      stages: firstReplica?.stages ?? [],
      metrics: this.#lastStats,
      helping: [...this.#helping.entries()].map(([peer_id, h]) => ({
        peer_id,
        model: h.model,
        start_layer: h.start_layer,
        end_layer: h.end_layer,
        backend: h.backend,
        device: h.device,
      })),
    };
  }

  #resolveWorkerCommand() {
    if (this.#workerCommand) return this.#workerCommand;
    const py = this.#settings.get('pipeline_python') || 'python3';
    return [py, DEFAULT_STAGE_SERVER];
  }

  // Helper side: handles an inbound "SP01" binary QUIC stream from an authenticated peer.
  async handleStream(peerId, stream) {
    const reject = async msg => {
      await writeIrohFrame(stream.send, OP_ERROR, { error: msg }).catch(() => {});
      await stream.send.finish().catch(() => {});
    };
    if (!this.#settings.get('own_machines').includes(peerId)) {
      await reject(NOT_OWN);
      return;
    }
    if (!this.#settings.get('pipeline_helper')) {
      await reject('Pipeline helper mode is turned off on this machine');
      return;
    }

    let worker = null;
    try {
      const backend = this.#settings.get('pipeline_backend') || 'auto';
      worker = await spawnStageWorker({ command: this.#resolveWorkerCommand(), backend });
      this.#helping.set(peerId, {
        worker,
        model: null,
        start_layer: null,
        end_layer: null,
        backend: worker.info.backend ?? backend,
        device: worker.info.device ?? 'unknown',
      });
      this.emit('changed');

      for (;;) {
        let frame;
        try {
          frame = await readIrohFrame(stream.recv);
        } catch {
          break;
        }
        try {
          if (frame.op === OP_INFO) {
            const reply = await worker.client.request(OP_INFO, {});
            await writeIrohFrame(stream.send, OP_OK, reply.meta);
            continue;
          }
          if (frame.op === OP_OPEN) {
            const modelInfo = await resolveHelperModelDir({
              repo: frame.meta.repo ?? null,
              revision: frame.meta.revision ?? null,
              configuredDir: this.#settings.get('pipeline_model_dir') || '',
              modelsDir: this.#modelsDir(),
              hfCacheDir: this.#hfCacheDir,
            });
            const startLayer = Number(frame.meta.start_layer);
            const endLayer = Number(frame.meta.end_layer);
            const reply = await worker.client.request(OP_OPEN, {
              model_dir: modelInfo.dir,
              start_layer: startLayer,
              end_layer: endLayer,
              ...(frame.meta.max_seq_len ? { max_seq_len: Number(frame.meta.max_seq_len) } : {}),
              ...(frame.meta.quantize_bits ? { quantize_bits: Number(frame.meta.quantize_bits) } : {}),
            });
            this.#helping.set(peerId, {
              worker,
              model: modelInfo.modelName,
              start_layer: startLayer,
              end_layer: endLayer,
              backend: reply.meta.backend ?? worker.info.backend,
              device: reply.meta.device ?? worker.info.device,
            });
            this.emit('changed');
            await writeIrohFrame(stream.send, OP_OK, reply.meta);
            continue;
          }
          if (frame.op === OP_FORWARD || frame.op === OP_TRUNCATE || frame.op === OP_CLOSE) {
            const reply = await worker.client.request(frame.op, frame.meta, frame.payload);
            await writeIrohFrame(stream.send, OP_OK, reply.meta, reply.payload);
            continue;
          }
          await writeIrohFrame(stream.send, OP_ERROR, { error: `Unknown pipeline op ${frame.op}` });
        } catch (err) {
          await writeIrohFrame(stream.send, OP_ERROR, { error: err.message });
        }
      }
    } catch (err) {
      await reject(err.message);
    } finally {
      const entry = this.#helping.get(peerId);
      if (entry?.worker === worker) {
        this.#helping.delete(peerId);
        this.emit('changed');
      }
      if (worker) await worker.stop().catch(() => {});
    }
  }

  start(opts = {}) {
    return this.#serially(() => this.#start(opts));
  }

  stop() {
    return this.#serially(() => this.#stopNow(null));
  }

  async settingsChanged() {
    const own = this.#settings.get('own_machines');
    // Stop helping any peer removed from own_machines or when helper mode is turned off.
    const helperOn = this.#settings.get('pipeline_helper');
    for (const [peerId, entry] of [...this.#helping.entries()]) {
      if (!helperOn || !own.includes(peerId)) {
        this.#helping.delete(peerId);
        await entry.worker.stop().catch(() => {});
        this.emit('changed');
      }
    }
    if (this.#run) {
      const helpers = this.#settings.get('pipeline_helpers');
      const disallowed = this.#run.helpers.some(peerId => !own.includes(peerId) || !helpers.includes(peerId));
      if (disallowed) await this.stop();
    }
  }

  async #peerGone(peerId) {
    const helping = this.#helping.get(peerId);
    if (helping) {
      this.#helping.delete(peerId);
      await helping.worker.stop().catch(() => {});
      this.emit('changed');
    }
    if (this.#run?.helpers.includes(peerId)) {
      await this.#serially(() => this.#stopNow(`Pipeline helper ${peerId.slice(0, 8)} disconnected`));
    }
  }

  #serially(task) {
    const run = this.#queue.then(task);
    this.#queue = run.then(() => {}, () => {});
    return run;
  }

  async #start(opts = {}) {
    if (this.#run) throw new ClusterError(409, 'Pipeline cluster is already running');
    const own = this.#settings.get('own_machines');
    const helpers = opts.helpers ?? this.#settings.get('pipeline_helpers');
    const modelDir = opts.modelDir ?? this.#settings.get('pipeline_model_dir');
    const draftDir = opts.draftDir ?? this.#settings.get('pipeline_draft_dir');
    const backend = opts.backend ?? this.#settings.get('pipeline_backend') ?? 'auto';
    const wireDtype = opts.wireDtype ?? this.#settings.get('pipeline_wire_dtype') ?? 'auto';
    const explicitSplit = Number(opts.splitLayer ?? 0);
    const stagesPerReplica = Number(opts.stagesPerReplica ?? 0);
    const quantizeBits = Number(opts.quantizeBits ?? 0);

    if (!modelDir) throw new ClusterError(400, 'Choose the local model folder (.safetensors snapshot) to run');
    if (!helpers.length) throw new ClusterError(400, 'Choose at least one paired machine to serve remote stages');
    for (const peerId of helpers) {
      if (!own.includes(peerId)) throw new ClusterError(403, `Machine ${peerId.slice(0, 8)} is not one of your paired machines`);
    }

    await access(modelDir, constants.R_OK).catch(() => {
      throw new ClusterError(400, `Cannot read model folder ${modelDir}`);
    });
    const modelInfo = await describeModelDir(modelDir);

    this.#status = STATUS.starting;
    this.#error = null;
    this.#lastStats = null;
    this.emit('changed');

    const replicaGroups = planReplicas(helpers, stagesPerReplica);
    const replicas = [];
    const openedWorkers = [];
    const openedRemotes = [];
    try {
      for (const groupHelpers of replicaGroups) {
        const headWorker = await spawnStageWorker({ command: this.#resolveWorkerCommand(), backend });
        openedWorkers.push(headWorker);
        const headInfo = (await headWorker.client.request(OP_INFO, {})).meta;
        const profiles = [headInfo];
        const remotes = [];

        for (const peerId of groupHelpers) {
          const conn = this.#network.connectionOf(peerId);
          if (!conn) throw new ClusterError(409, `Machine ${peerId.slice(0, 8)} is not connected`);
          if (conn.kind === 'relayed' && opts.allowRelayed !== true) {
            throw new ClusterError(409, `Machine ${peerId.slice(0, 8)} is connected via a relay; pipeline stages require a direct link`);
          }
          const stream = await this.#network.openStreamTo(peerId);
          const remote = new RemoteStageClient(stream);
          await remote.init();
          openedRemotes.push(remote);
          const remoteInfo = (await remote.request(OP_INFO, {})).meta;
          remotes.push({ peerId, client: remote, info: remoteInfo });
          profiles.push(remoteInfo);
        }

        // Weighted proportional layer sharding so faster GPUs carry more layers (monotonic scaling).
        const splits = computeLayerSplits(modelInfo.numLayers, profiles, explicitSplit);

        // Open Stage 0 locally (plus optional local draft model for head-node speculative decoding).
        const headOpen = (await headWorker.client.request(OP_OPEN, {
          model_dir: modelInfo.dir,
          start_layer: splits[0].start_layer,
          end_layer: splits[0].end_layer,
          ...(draftDir ? { draft_dir: draftDir } : {}),
          ...(quantizeBits ? { quantize_bits: quantizeBits } : {}),
        })).meta;

        // Open Stages 1..N-1 in parallel across all helpers in this replica!
        const remoteOpens = await Promise.all(remotes.map((r, idx) =>
          r.client.request(OP_OPEN, {
            repo: modelInfo.repo,
            revision: modelInfo.revision,
            start_layer: splits[idx + 1].start_layer,
            end_layer: splits[idx + 1].end_layer,
            ...(quantizeBits ? { quantize_bits: quantizeBits } : {}),
          }).then(reply => ({ ...r, ...splits[idx + 1], info: reply.meta })),
        ));

        const stages = [
          { role: 'local', peerId: this.#network.peerId, client: headWorker.client, ...splits[0], info: headOpen },
          ...remoteOpens.map(r => ({ role: 'remote', peerId: r.peerId, client: r.client, start_layer: r.start_layer, end_layer: r.end_layer, info: r.info })),
        ];

        replicas.push(new PipelineReplica({
          headWorker,
          stages,
          modelInfo,
          wireDtype,
          eosIds: headOpen.eos_token_ids ?? [],
          hasDraft: Boolean(headOpen.has_draft),
          onStats: stats => {
            this.#lastStats = stats;
            this.emit('changed');
          },
        }));
      }

      const bridge = await startOpenAiBridge({ modelInfo, replicas });
      const activeHelpers = replicaGroups.flat();
      this.#run = { bridge, replicas, modelInfo, helpers: activeHelpers };
      this.#status = STATUS.running;
      this.#error = null;
      this.emit('engines');
      this.emit('changed');
      return this.state();
    } catch (err) {
      for (const r of openedRemotes) r.close();
      await Promise.allSettled(openedWorkers.map(w => w.stop()));
      this.#status = STATUS.failed;
      this.#error = err.message;
      this.emit('changed');
      throw err;
    }
  }

  async #stopNow(reason) {
    const run = this.#run;
    this.#run = null;
    if (run) {
      await run.bridge.close().catch(() => {});
      await Promise.allSettled(run.replicas.map(r => r.stop()));
    }
    const wasRunning = this.#status === STATUS.running;
    this.#status = reason ? STATUS.failed : STATUS.stopped;
    this.#error = reason;
    if (wasRunning || run) this.emit('engines');
    this.emit('changed');
  }

  async stopAll() {
    await this.stop();
    for (const [peerId, entry] of [...this.#helping.entries()]) {
      this.#helping.delete(peerId);
      await entry.worker.stop().catch(() => {});
    }
  }
}
