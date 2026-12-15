// Runs one forward pass through a replica's stages: builds each stage's frame meta, sends the
// activations on, and returns the last stage's reply. Every way of passing tokens through the
// pipeline (one step, a step after a fused head request, a pipelined prefill chunk, a decode
// batch, closing a session) goes through here.

import { OP_CLOSE, OP_FORWARD, OP_FORWARD_BATCH } from '../pipeline-wire.ts';
import type { FrameMeta } from '../pipeline-wire.ts';
import { privacyShieldProfile } from './privacy-shield.ts';
import { log } from '../../core/logger.ts';

export class StageForwarder {
  #stages;
  #execStages;
  #ringChained;
  #needsPleIds;
  #shielded;
  #privacyShield;
  #modelInfo;
  #wireDtype;
  #eosIds;
  #tuner;

  // `stages` is the whole replica; `execStages` the stages this node sends to itself (only the
  // first when stages chain to each other directly).
  constructor({ stages, execStages, ringChained, needsPleIds, shielded, privacyShield, modelInfo, wireDtype, eosIds, tuner }) {
    this.#stages = stages;
    this.#execStages = execStages;
    this.#ringChained = ringChained;
    this.#needsPleIds = needsPleIds;
    this.#shielded = shielded;
    this.#privacyShield = privacyShield;
    this.#modelInfo = modelInfo;
    this.#wireDtype = wireDtype;
    this.#eosIds = eosIds;
    this.#tuner = tuner;
  }

  wireForSeqLen(seqLen) {
    const hidden = this.#stages[0]?.info?.hidden_size || this.#modelInfo.hiddenSize || 1024;
    const allSupportInt8 = this.#stages.length > 0 && this.#stages.every(s => Array.isArray(s.info?.wire_dtypes) && s.info.wire_dtypes.includes('int8'));
    const allSupportInt4 = this.#stages.length > 0 && this.#stages.every(s => Array.isArray(s.info?.wire_dtypes) && s.info.wire_dtypes.includes('int4'));
    const hasTorchStage = this.#stages.some(s => s.info?.backend === 'torch');
    return this.#tuner.chooseWireDtype(this.#wireDtype, seqLen, hidden, {
      preferInt8: allSupportInt8 && hasTorchStage,
      allowInt4: allSupportInt4,
    });
  }

  stage0NoiseStd() {
    if (!this.#shielded || this.#stages.length < 2) return 0;
    return privacyShieldProfile(this.#privacyShield).noiseStd;
  }

  async forwardAllStages(sessionId, { tokenIds, samplePos = null, truncateTo = null, compactTree = null, treeParents = null, treeTokens = null, draftIds = null, decodePrevIds = null, temperature = 0, topP = 1, seed = null, eagle3K = 0, eagle3LookaheadK = 0, eagle3Tree = null, eagle3PromptTail = null, lookahead = false, expectKvLen = null, prefixRestore = null, savePrefixId = null, prefillOnly = false, onDecodedDelta = null }) {
    const seqLen = tokenIds.length;
    const wire = this.wireForSeqLen(seqLen);
    const noiseStd = this.stage0NoiseStd();
    const samplingFields = prefillOnly
      ? { prefill_only: true }
      : {
          ...(samplePos !== null ? { sample_pos: samplePos } : {}),
          ...(temperature > 0 ? { temperature } : {}),
          ...(topP < 1 ? { top_p: topP } : {}),
          ...(temperature > 0 && seed !== null ? { seed } : {}),
          ...(draftIds ? { draft_ids: draftIds } : {}),
          ...(treeTokens ? { tree_tokens: treeTokens } : {}),
          ...(treeParents ? { tree_parents: treeParents } : {}),
          ...(eagle3Tree ? { eagle3_tree: eagle3Tree, eos_token_ids: [...this.#eosIds] } : {}),
          ...(eagle3K > 0 ? { eagle3_k: eagle3K, eos_token_ids: [...this.#eosIds] } : {}),
          ...(eagle3LookaheadK > 0 ? { eagle3_lookahead_k: eagle3LookaheadK } : {}),
          ...(eagle3PromptTail ? { eagle3_prompt_tail: eagle3PromptTail } : {}),
        };
    let currentMeta: FrameMeta = {
      session_id: sessionId,
      token_ids: tokenIds,
      out_wire_dtype: wire,
      ...(noiseStd > 0 ? { privacy_noise_std: noiseStd } : {}),
      ...(truncateTo !== null ? { truncate_to: truncateTo } : {}),
      ...(compactTree ? { compact_tree: compactTree } : {}),
      ...(treeParents ? { tree_parents: treeParents } : {}),
      ...(draftIds || treeTokens || lookahead ? { spec_verify: true } : {}),
      ...(decodePrevIds?.length ? { decode_prev_ids: decodePrevIds } : {}),
      ...(lookahead ? { lookahead: true, ...(expectKvLen !== null ? { expect_kv_len: expectKvLen } : {}) } : {}),
      ...(prefixRestore ? { prefix_restore: prefixRestore } : {}),
      ...(savePrefixId ? { save_prefix_id: savePrefixId } : {}),
      ...(prefillOnly ? { prefill_only: true } : {}),
    };
    let currentPayload = null;

    const t0 = performance.now();
    let wireBytes = 0;
    for (let i = 0; i < this.#execStages.length; i++) {
      const stage = this.#execStages[i];
      const isFirst = i === 0;
      const isLast = i === this.#execStages.length - 1;
      const isTail = stage.role === 'local-tail';
      const reqMeta = isFirst
        ? { ...currentMeta, ...(isLast ? samplingFields : {}) }
        : {
            ...(isTail ? { helper: 'tail_forward' } : {}),
            session_id: sessionId,
            seq_len: currentMeta.seq_len,
            wire_dtype: currentMeta.wire_dtype,
            ...(currentMeta.main_bytes !== undefined ? { main_bytes: currentMeta.main_bytes, aux_taps: currentMeta.aux_taps } : {}),
            ...(this.#needsPleIds && !isTail ? { token_ids: tokenIds } : {}),
            ...(truncateTo !== null ? { truncate_to: truncateTo } : {}),
            ...(compactTree ? { compact_tree: compactTree } : {}),
            ...(treeParents ? { tree_parents: treeParents } : {}),
            ...(draftIds || treeTokens || lookahead ? { spec_verify: true } : {}),
            ...(lookahead ? { lookahead: true, ...(expectKvLen !== null ? { expect_kv_len: expectKvLen } : {}) } : {}),
            ...(prefixRestore ? { prefix_restore: prefixRestore } : {}),
            ...(savePrefixId ? { save_prefix_id: savePrefixId } : {}),
            ...(isLast ? { ...samplingFields, ...(this.#ringChained ? { out_wire_dtype: wire } : {}) } : { out_wire_dtype: wire }),
          };
      if (!isFirst && currentPayload) wireBytes += currentPayload.length;
      const tStage0 = performance.now();
      const reply = await stage.client.request(OP_FORWARD, reqMeta, isFirst ? null : currentPayload);
      const dtStage = Math.round(performance.now() - tStage0);
      if (dtStage > 600) {
        log.warn(
          `[pipeline] slow stage=${i} (${stage.role} ${stage.peerId?.slice(0, 8) || 'local'}) seq=${seqLen} wire=${wire} inB=${isFirst ? 0 : (currentPayload?.length || 0)} outB=${reply.payload?.length || 0} ms=${dtStage}`,
        );
      }
      if (isFirst && reply.meta.decoded_delta && onDecodedDelta) {
        onDecodedDelta(reply.meta.decoded_delta);
      }
      currentMeta = reply.meta;
      currentPayload = reply.payload;
      if (currentMeta.skipped_lookahead || currentMeta.prefix_miss) break;
    }
    if (!draftIds && !treeTokens && !lookahead && seqLen === 1) {
      this.#tuner.recordPlainStep({ totalMs: performance.now() - t0, payloadBytes: wireBytes });
    }
    return currentMeta;
  }

  async forwardFromStage1(sessionId, stage0Meta, stage0Payload, { tokenIds, truncateTo = null, compactTree = null, treeParents = null, treeTokens = null, draftIds = null, temperature = 0, topP = 1, seed = null }) {
    // When Stage 0 already chained directly over pinned TLS 1.3 all the way to the final stage, we're done!
    if (stage0Meta.direct_chained || stage0Meta.sampled) return stage0Meta;
    const wire = this.wireForSeqLen(stage0Meta.seq_len);
    const samplingFields = {
      ...(temperature > 0 ? { temperature } : {}),
      ...(topP < 1 ? { top_p: topP } : {}),
      ...(temperature > 0 && seed !== null ? { seed } : {}),
      ...(draftIds ? { draft_ids: draftIds } : {}),
      ...(treeTokens ? { tree_tokens: treeTokens } : {}),
      ...(treeParents ? { tree_parents: treeParents } : {}),
    };
    let currentMeta = stage0Meta;
    let currentPayload = stage0Payload;
    for (let i = 1; i < this.#execStages.length; i++) {
      const stage = this.#execStages[i];
      const isLast = i === this.#execStages.length - 1;
      const isTail = stage.role === 'local-tail';
      const reqMeta = {
        ...(isTail ? { helper: 'tail_forward' } : {}),
        session_id: sessionId,
        seq_len: currentMeta.seq_len,
        wire_dtype: currentMeta.wire_dtype,
        ...(this.#needsPleIds && !isTail ? { token_ids: tokenIds } : {}),
        ...(truncateTo !== null ? { truncate_to: truncateTo } : {}),
        ...(compactTree ? { compact_tree: compactTree } : {}),
        ...(treeParents ? { tree_parents: treeParents } : {}),
        ...(isLast ? { ...samplingFields, ...(this.#ringChained ? { out_wire_dtype: wire } : {}) } : { out_wire_dtype: wire }),
      };
      const reply = await stage.client.request(OP_FORWARD, reqMeta, currentPayload);
      currentMeta = reply.meta;
      currentPayload = reply.payload;
    }
    return currentMeta;
  }

  // Multi-hop iroh QUIC prefill: queues one chunk on every stage behind that stage's previous chunk
  // (`stageChains`, one FIFO promise per stage) so Stage 0 chunk i+1 overlaps Stage 1 chunk i.
  // Resolves to the last stage's reply meta.
  chainPrefillChunk(sessionId, opts, stageChains, { temperature, topP, seed }) {
    const wire = this.wireForSeqLen(opts.tokenIds.length);
    const noiseStd = this.stage0NoiseStd();
    const samplingFields = opts.prefillOnly
      ? { prefill_only: true }
      : {
          ...(opts.samplePos !== undefined && opts.samplePos !== null ? { sample_pos: opts.samplePos } : {}),
          ...(temperature > 0 ? { temperature } : {}),
          ...(topP < 1 ? { top_p: topP } : {}),
          ...(temperature > 0 && seed !== null ? { seed } : {}),
          ...(opts.eagle3Tree ? { eagle3_tree: opts.eagle3Tree, eos_token_ids: [...this.#eosIds] } : {}),
          ...(opts.eagle3K > 0 ? { eagle3_k: opts.eagle3K, eos_token_ids: [...this.#eosIds] } : {}),
          ...(opts.eagle3LookaheadK > 0 ? { eagle3_lookahead_k: opts.eagle3LookaheadK } : {}),
          ...(opts.eagle3PromptTail ? { eagle3_prompt_tail: opts.eagle3PromptTail } : {}),
        };
    let prev = Promise.resolve({ meta: null, payload: null });
    for (let sIdx = 0; sIdx < this.#execStages.length; sIdx++) {
      const stage = this.#execStages[sIdx];
      const isFirst = sIdx === 0;
      const isLast = sIdx === this.#execStages.length - 1;
      const isTail = stage.role === 'local-tail';
      const prevStage = prev;
      const myTurn = Promise.all([stageChains[sIdx], prevStage]).then(async ([, up]) => {
        const reqMeta = isFirst
          ? {
              session_id: sessionId,
              token_ids: opts.tokenIds,
              out_wire_dtype: wire,
              ...(noiseStd > 0 ? { privacy_noise_std: noiseStd } : {}),
              ...(opts.savePrefixId ? { save_prefix_id: opts.savePrefixId } : {}),
              ...(opts.prefillOnly ? { prefill_only: true } : {}),
            }
          : {
              ...(isTail ? { helper: 'tail_forward' } : {}),
              session_id: sessionId,
              seq_len: up.meta.seq_len,
              wire_dtype: up.meta.wire_dtype,
              ...(up.meta.main_bytes !== undefined ? { main_bytes: up.meta.main_bytes, aux_taps: up.meta.aux_taps } : {}),
              ...(this.#needsPleIds && !isTail ? { token_ids: opts.tokenIds } : {}),
              ...(opts.savePrefixId ? { save_prefix_id: opts.savePrefixId } : {}),
              ...(isLast ? { ...samplingFields, ...(this.#ringChained ? { out_wire_dtype: wire } : {}) } : { out_wire_dtype: wire, ...(opts.prefillOnly ? { prefill_only: true } : {}) }),
            };
        return stage.client.request(OP_FORWARD, reqMeta, isFirst ? null : up.payload);
      });
      stageChains[sIdx] = myTurn.then(() => {}, () => {});
      prev = myTurn;
    }
    return prev.then(r => r.meta);
  }

  // One decode step for several sessions at once (`OP_FORWARD_BATCH`); resolves to one token per item.
  async forwardBatch(items) {
    const sessionIds = items.map(it => it.sessionId);
    const tokenIds = items.map(it => it.tokenId);
    const temperatures = items.map(it => it.temperature);
    const topPs = items.map(it => it.topP);
    const seeds = items.map(it => it.seed);
    const decodePrevMap = {};
    for (const it of items) {
      if (it.decodePrevIds?.length) decodePrevMap[it.sessionId] = it.decodePrevIds;
    }
    const wire = this.wireForSeqLen(items.length);
    const noiseStd = this.stage0NoiseStd();
    let currentMeta: FrameMeta = {
      session_ids: sessionIds,
      token_ids: tokenIds,
      out_wire_dtype: wire,
      ...(noiseStd > 0 ? { privacy_noise_std: noiseStd } : {}),
      ...(Object.keys(decodePrevMap).length ? { decode_prev_map: decodePrevMap } : {}),
    };
    let currentPayload = null;
    const t0 = performance.now();
    let wireBytes = 0;

    for (let i = 0; i < this.#execStages.length; i++) {
      const stage = this.#execStages[i];
      const isFirst = i === 0;
      const isLast = i === this.#execStages.length - 1;
      const isTail = stage.role === 'local-tail';
      const reqMeta = isFirst
        ? { ...currentMeta, ...(isLast ? { temperatures, top_ps: topPs, seeds } : {}) }
        : {
            ...(isTail ? { tail_stage: true } : {}),
            session_ids: sessionIds,
            batch_size: items.length,
            seq_len: 1,
            wire_dtype: currentMeta.wire_dtype,
            ...(this.#needsPleIds && !isTail ? { token_ids: tokenIds } : {}),
            ...(isLast ? { temperatures, top_ps: topPs, seeds } : { out_wire_dtype: wire }),
          };
      if (!isFirst && currentPayload) wireBytes += currentPayload.length;
      const reply = await stage.client.request(OP_FORWARD_BATCH, reqMeta, isFirst ? null : currentPayload);
      if (isFirst && reply.meta.decoded_deltas) {
        for (const it of items) {
          const d = reply.meta.decoded_deltas[it.sessionId];
          if (d) it.onDecodedDelta?.(d);
        }
      }
      currentMeta = reply.meta;
      currentPayload = reply.payload;
    }

    this.#tuner.recordPlainStep({ totalMs: performance.now() - t0, payloadBytes: wireBytes });
    return currentMeta.tokens ?? [];
  }

  async closeSession(sessionId, { savePrefixId = null } = {}) {
    await Promise.allSettled(this.#execStages.map(s => s.client.request(OP_CLOSE, {
      session_id: sessionId,
      ...(savePrefixId ? { save_prefix_id: savePrefixId } : {}),
    })));
  }
}
