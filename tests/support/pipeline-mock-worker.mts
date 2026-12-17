#!/usr/bin/env node
// Deterministic zero-dependency mock stage worker for fast CI testing of µSwarm's
// multi-peer pipeline cluster (binary UDS framing, proportional layer splitting,
// speculative draft verification, piggybacked truncate_to, and iroh QUIC transport).

import { timingSafeEqual } from 'node:crypto';
import { appendFileSync, readFileSync, unlinkSync, existsSync } from 'node:fs';
import { createServer } from 'node:net';
import type { AddressInfo } from 'node:net';
import { join } from 'node:path';
import {
  OP_CLOSE,
  OP_ERROR,
  OP_FORWARD,
  OP_FORWARD_BATCH,
  OP_INFO,
  OP_OK,
  OP_OPEN,
  OP_TRUNCATE,
  encodeFrame,
} from '../../src/server/pipeline/pipeline-wire.ts';

// A frame's header, read here as the Python workers read it: 1 op + 1 flags + 4 meta_len + 4 payload_len.
const FRAME_HEADER_BYTES = 10;
const argv = process.argv.slice(2);
const arg = name => {
  const i = argv.indexOf(name);
  return i >= 0 ? argv[i + 1] : null;
};

const socketPath = arg('--socket');
const tcpPortArg = arg('--tcp-port');
const useTcp = tcpPortArg !== null;
const ipcToken = process.env.USWARM_IPC_TOKEN ? Buffer.from(process.env.USWARM_IPC_TOKEN, 'hex') : null;
const backend = arg('--backend') || 'mock';
// With `--record <file>`, a line for each frame a middle stage (neither the first layers nor the
// last) forwards, saying whether it carried token ids, so a test can show a shielded helper ran
// and never saw them.
const recordPath = arg('--record');
const recordMiddle = (sensitive: boolean) => { if (recordPath) appendFileSync(recordPath, sensitive ? 'tokens\n' : 'activations\n'); };
const device = arg('--device') || process.env.MOCK_STAGE_DEVICE || 'mock-gpu';
const bandwidthGbps = Number(process.env.MOCK_STAGE_BANDWIDTH_GBPS || 400);
const vramMb = Number(process.env.MOCK_STAGE_VRAM_MB || 16384);

// Tiny vocabulary for deterministic token-by-token verification.
const VOCAB = ['<eos>', 'µSwarm', ' runs', ' fast', ' across', ' GPUs', '!'];
const EOS = 0;

let state = {
  loaded: false,
  start_layer: 0,
  end_layer: 0,
  num_layers: 0,
  hidden_size: 32,
  has_draft: false,
  shielded: false,
  tail_start_layer: null,
  tail_end_layer: null,
  saw_sensitive_tokens: false,
  sessions: new Map(), // sid -> { len }
  tail_sessions: new Map(), // sid -> { len }
};

function handle(op, meta, payload) {
  if (op === OP_INFO) {
    return [OP_OK, {
      backend,
      device,
      vram_mb: vramMb,
      bandwidth_gbps: bandwidthGbps,
      measured_gbps: bandwidthGbps,
      supports_batch: true,
      wire_dtypes: ['bf16', 'mxfp8'],
      loaded: state.loaded,
      start_layer: state.start_layer,
      end_layer: state.end_layer,
      num_layers: state.num_layers,
      hidden_size: state.hidden_size,
      eos_token_ids: [EOS],
      has_draft: state.has_draft,
      shielded: state.shielded,
      saw_sensitive_tokens: state.saw_sensitive_tokens,
    }, null];
  }

  if (op === OP_OPEN) {
    const cfg = JSON.parse(readFileSync(join(meta.model_dir, 'config.json'), 'utf8'));
    state.loaded = true;
    state.start_layer = Number(meta.start_layer);
    state.end_layer = Number(meta.end_layer);
    state.num_layers = Number(cfg.num_hidden_layers);
    state.hidden_size = Number(cfg.hidden_size) || 32;
    state.has_draft = Boolean(meta.draft_dir);
    state.shielded = meta.tail_start_layer !== undefined && meta.tail_start_layer !== null;
    state.tail_start_layer = state.shielded ? Number(meta.tail_start_layer) : null;
    state.tail_end_layer = state.shielded ? Number(meta.tail_end_layer) : null;
    state.saw_sensitive_tokens = false;
    state.sessions.clear();
    state.tail_sessions.clear();
    const [, infoMeta] = handle(OP_INFO, {}, null);
    if (state.shielded) {
      infoMeta.tail_info = { ...infoMeta, start_layer: state.tail_start_layer, end_layer: state.tail_end_layer };
    }
    return [OP_OK, infoMeta, null];
  }

  if (op === OP_CLOSE) {
    state.sessions.delete(meta.session_id);
    state.tail_sessions.delete(meta.session_id);
    return [OP_OK, { session_id: meta.session_id, closed: true }, null];
  }

  if (op === OP_TRUNCATE) {
    const s = state.sessions.get(meta.session_id) ?? { len: 0 };
    s.len = Number(meta.new_len);
    state.sessions.set(meta.session_id, s);
    if (state.shielded) {
      const ts = state.tail_sessions.get(meta.session_id) ?? { len: 0 };
      ts.len = Number(meta.new_len);
      state.tail_sessions.set(meta.session_id, ts);
    }
    return [OP_OK, { session_id: meta.session_id, seq_len: s.len }, null];
  }

  if (op === OP_FORWARD_BATCH) {
    const sids = meta.session_ids ?? [];
    const B = sids.length;
    const isTail = Boolean(meta.tail_stage);
    const isFirst = !isTail && state.start_layer === 0;
    const isLast = isTail || state.end_layer === state.num_layers;
    if (!isFirst && !isLast) {
      const sensitive = Boolean(meta.token_ids || meta.draft_ids || meta.tree_tokens);
      if (sensitive) state.saw_sensitive_tokens = true;
      recordMiddle(sensitive);
    }
    const stride = payload && B > 0 ? Math.floor(payload.length / B) : 0;
    const chunks = [];
    const tokens = [];
    for (let i = 0; i < B; i++) {
      const subMeta = {
        session_id: sids[i],
        seq_len: 1,
        wire_dtype: meta.wire_dtype || 'bf16',
        out_wire_dtype: meta.out_wire_dtype || meta.wire_dtype || 'bf16',
        ...(isTail ? { helper: 'tail_forward' } : {}),
        ...(isFirst ? { token_ids: [meta.token_ids[i]] } : {}),
      };
      const subPay = isFirst ? null : payload.subarray(i * stride, (i + 1) * stride);
      const [, rm, rp] = handle(OP_FORWARD, subMeta, subPay);
      if (isLast) tokens.push(rm.tokens[0]);
      else chunks.push(rp);
    }
    if (isLast) return [OP_OK, { session_ids: sids, sampled: true, tokens }, null];
    return [OP_OK, { session_ids: sids, batch_size: B, seq_len: 1, hidden_size: state.hidden_size, wire_dtype: meta.out_wire_dtype || meta.wire_dtype || 'bf16' }, Buffer.concat(chunks)];
  }

  if (op === OP_FORWARD) {
    if (meta.helper === 'tokenize') {
      const text = (meta.messages ?? []).map(m => m.content).join(' ');
      const promptIds = [10, 11, 12, Math.max(1, text.length % 7)];
      return [OP_OK, { token_ids: promptIds, eos_token_ids: [EOS] }, null];
    }
    if (meta.helper === 'decode') {
      const text = (meta.token_ids ?? []).map(id => VOCAB[id] ?? '').join('');
      return [OP_OK, { text }, null];
    }
    if (meta.helper === 'draft') {
      // Propose [2, 3, 99] so first 2 drafts match target sequence [1, 2, 3, 4, 5, 6, 0] and 3rd rejects!
      return [OP_OK, { draft_ids: [2, 3, 99] }, null];
    }
    if (meta.helper === 'draft_and_forward') {
      const draftIds = [2, 3, 99];
      const [rop, rmeta, rpay] = handle(OP_FORWARD, {
        session_id: meta.session_id,
        token_ids: [meta.next_token, ...draftIds],
        out_wire_dtype: meta.out_wire_dtype || 'mxfp8',
        ...(meta.truncate_to !== undefined ? { truncate_to: meta.truncate_to } : {}),
      }, null);
      return [rop, { ...rmeta, draft_ids: draftIds }, rpay];
    }

    const isTail = meta.helper === 'tail_forward';
    const sid = meta.session_id;
    const sessMap = isTail ? state.tail_sessions : state.sessions;
    const sess = sessMap.get(sid) ?? { len: 0 };
    if (meta.truncate_to !== undefined && meta.truncate_to !== null) {
      sess.len = Number(meta.truncate_to);
    }
    const isFirst = !isTail && state.start_layer === 0;
    const isLast = isTail || state.end_layer === state.num_layers;
    if (!isFirst && !isLast) {
      const sensitive = Boolean(meta.token_ids || meta.draft_ids || meta.tree_tokens);
      if (sensitive) state.saw_sensitive_tokens = true;
      recordMiddle(sensitive);
    }
    const seqLen = isFirst ? (meta.token_ids?.length ?? 1) : Number(meta.seq_len ?? 1);
    const outWire = meta.out_wire_dtype || meta.wire_dtype || (seqLen > 1 ? 'mxfp8' : 'bf16');

    // Deterministic activation bytes carrying the current step count across stages.
    const startLen = sess.len;
    sess.len += seqLen;
    sessMap.set(sid, sess);

    if (!isLast) {
      const bytesPerTok = outWire === 'mxfp8' ? state.hidden_size + (state.hidden_size / 32) : state.hidden_size * 2;
      const outBuf = Buffer.alloc(seqLen * bytesPerTok);
      // Stamp startLen and layer end so downstream stage verifies real binary transport occurred.
      outBuf.writeUInt16BE((startLen + state.end_layer) & 0xffff, 0);
      return [OP_OK, {
        session_id: sid,
        seq_len: seqLen,
        hidden_size: state.hidden_size,
        wire_dtype: outWire,
        cache_len: sess.len,
      }, outBuf];
    }

    // Final stage: deterministic target sequence [1, 2, 3, 4, 5, 6, 0].
    const targetSeq = [1, 2, 3, 4, 5, 6, 0];
    // Prompt is 4 tokens, so generated token index is (startLen - 4).
    if (Array.isArray(meta.draft_ids)) {
      const genPos = Math.max(0, startLen - 3);
      const accepted = [];
      for (let i = 0; i < meta.draft_ids.length; i++) {
        const expected = targetSeq[Math.min(genPos + i, targetSeq.length - 1)];
        if (meta.draft_ids[i] === expected) {
          accepted.push(expected);
        } else {
          return [OP_OK, { session_id: sid, sampled: true, cache_len: sess.len, accepted_count: accepted.length, tokens: [...accepted, expected] }, null];
        }
      }
      const bonus = targetSeq[Math.min(genPos + accepted.length, targetSeq.length - 1)];
      return [OP_OK, { session_id: sid, sampled: true, cache_len: sess.len, accepted_count: accepted.length, tokens: [...accepted, bonus] }, null];
    }

    const genIdx = Math.max(0, sess.len - 4);
    const nextTok = targetSeq[Math.min(genIdx, targetSeq.length - 1)];
    return [OP_OK, { session_id: sid, sampled: true, tokens: [nextTok], accepted_count: 0, cache_len: sess.len }, null];
  }

  return [OP_ERROR, { error: `Unknown op ${op}` }, null];
}

if (!useTcp && socketPath && existsSync(socketPath)) unlinkSync(socketPath);
const server = createServer(sock => {
  let buf = Buffer.alloc(0);
  let authed = !useTcp || !ipcToken;
  sock.on('data', chunk => {
    buf = buf.length ? Buffer.concat([buf, chunk]) : chunk;
    if (!authed) {
      if (buf.length < ipcToken.length) return;
      const got = buf.subarray(0, ipcToken.length);
      if (!timingSafeEqual(got, ipcToken)) {
        sock.destroy();
        return;
      }
      buf = buf.subarray(ipcToken.length);
      authed = true;
    }
    while (buf.length >= FRAME_HEADER_BYTES) {
      const op = buf.readUInt8(0);
      const metaLen = buf.readUInt32BE(2);
      const payloadLen = buf.readUInt32BE(6);
      const total = FRAME_HEADER_BYTES + metaLen + payloadLen;
      if (buf.length < total) break;
      const meta = metaLen ? JSON.parse(buf.subarray(FRAME_HEADER_BYTES, FRAME_HEADER_BYTES + metaLen).toString('utf8')) : {};
      const payload = buf.subarray(FRAME_HEADER_BYTES + metaLen, total);
      buf = buf.subarray(total);
      try {
        const [rop, rmeta, rpay] = handle(op, meta, payload);
        sock.write(encodeFrame(rop, rmeta, rpay));
      } catch (err) {
        sock.write(encodeFrame(OP_ERROR, { error: err.message }));
      }
    }
  });
});

if (useTcp) {
  server.listen(Number(tcpPortArg), '127.0.0.1', () => {
    const addr = server.address() as AddressInfo;
    process.stdout.write(`${JSON.stringify({ ready: true, tcp_port: addr.port, backend, device, vram_mb: vramMb, bandwidth_gbps: bandwidthGbps })}\n`);
  });
} else {
  server.listen(socketPath, () => {
    process.stdout.write(`${JSON.stringify({ ready: true, socket: socketPath, backend, device, vram_mb: vramMb, bandwidth_gbps: bandwidthGbps })}\n`);
  });
}

const shutdown = () => {
  server.close(() => {
    try { if (!useTcp && socketPath && existsSync(socketPath)) unlinkSync(socketPath); } catch {}
    process.exit(0);
  });
};
process.on('SIGTERM', shutdown);
process.on('SIGINT', shutdown);
