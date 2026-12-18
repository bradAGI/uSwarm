// Prefill: runs a prompt through the stages in chunks (pipelined across stages when it can),
// restoring a cached KV prefix first when given one, and asking the last stage for the first token
// (and EAGLE-3 / MTP drafts) on the final chunk.

import { bucketPromptWithDecoys } from './privacy-shield.ts';

// Prefills `p.promptIds` from `fromOffset`, leaving the last reply meta in `p.lastReply` and the
// number of decoy tokens added in `p.padCount`. Resolves to false when the stages no longer hold
// the prefix `restoreSpec` names (nothing after its first chunk was sent), else true.
//
// `ctx` is the replica's context (see PipelineReplica); `p` holds this request's `sessionId`,
// `promptIds`, `chunkTokens`, `bucketSize`, `maxTokens`, `temperature`, `topP`, `useSeed`,
// `promptPrefixId` and `signal`.
export async function runPrefill(ctx, p, fromOffset, restoreSpec) {
  const { sessionId, promptIds, chunkTokens, bucketSize, maxTokens, temperature, topP, useSeed, promptPrefixId, signal } = p;
  const forwarder = ctx.forwarder;
  p.padCount = 0;
  const chunks = [];
  for (let offset = fromOffset; offset < promptIds.length; offset += chunkTokens) {
    chunks.push({
      offset,
      tokens: promptIds.slice(offset, offset + chunkTokens),
      samplePos: null,
      isFirst: offset === fromOffset,
      isFinal: offset + chunkTokens >= promptIds.length,
    });
  }
  // Causal prompt-length bucketing: pad the final prefill chunk to a 32-token boundary with
  // random trailing decoys, sample strictly at the real final token (`samplePos`), and
  // truncate decoy KV entries before decode step 1 — 100% bit-exact output!
  if (bucketSize > 1 && chunks.length > 0) {
    const lastChunk = chunks[chunks.length - 1];
    const realLen = lastChunk.tokens.length;
    const totalLen = promptIds.length;
    const remPad = (bucketSize - (totalLen % bucketSize)) % bucketSize;
    if (remPad > 0) {
      const bucketed = bucketPromptWithDecoys(
        lastChunk.tokens,
        realLen + remPad,
        { eosIds: ctx.eosIds, vocabSize: Number(ctx.modelInfo?.config?.vocab_size || 0) },
      );
      lastChunk.tokens = bucketed.tokens;
      lastChunk.samplePos = realLen - 1;
      p.padCount = bucketed.padCount;
    }
  }
  const lastHeadKind = ctx.stages.at(-1)?.info?.eagle3?.kind || '';
  const isDflash = lastHeadKind === 'dflash2' || lastHeadKind === 'dflash';
  const dflashBlockK = Math.max(1, (Number(ctx.stages.at(-1)?.info?.eagle3?.block_size) || 8) - 1);
  const buildOpts = c => {
    const useEaglePrefill = ctx.hasEagle3 && c.isFinal && c.samplePos === null && c.tokens.length >= 2 && ctx.decodeInFlight === 0 && maxTokens >= 2;
    const prefillLookaheadK = (useEaglePrefill && ctx.directTransport && ctx.stages.length >= 2 && ctx.tuner.shouldAsyncLookahead({ topProb: 0.5, chainLen: 4, hasDraftLookahead: true })) ? 3 : 0;
    const prefillTree = useEaglePrefill && !ctx.isMoe && !isDflash && ctx.speculativeMode !== 'off' && prefillLookaheadK === 0
      ? ctx.tuner.chooseSpeculativeTree(Math.min(20, maxTokens))
      : null;
    const prefillK = Math.min(isDflash ? dflashBlockK : 4, maxTokens - 1);
    return {
      tokenIds: c.tokens,
      ...(c.samplePos !== null ? { samplePos: c.samplePos } : {}),
      temperature,
      topP,
      seed: useSeed,
      prefillOnly: !c.isFinal,
      ...(c.isFirst && restoreSpec ? { prefixRestore: restoreSpec } : {}),
      ...(c.isFinal && promptPrefixId ? { savePrefixId: promptPrefixId } : {}),
      ...(useEaglePrefill ? { eagle3K: prefillK, ...(prefillLookaheadK > 0 ? { eagle3LookaheadK: prefillLookaheadK } : {}), ...(prefillTree ? { eagle3Tree: prefillTree } : {}), eagle3PromptTail: c.tokens.slice(1) } : {}),
    };
  };

  // If restoring a cached prefix, verify chunk 0 first so a prefix_miss aborts before queuing later chunks.
  let startIdx = 0;
  if (restoreSpec && chunks.length > 0) {
    if (signal?.aborted) throw new Error('Request canceled');
    p.lastReply = await forwarder.forwardAllStages(sessionId, buildOpts(chunks[0]));
    if (p.lastReply?.prefix_miss) return false;
    startIdx = 1;
  }
  const rem = chunks.slice(startIdx);
  if (!rem.length) return true;

  // Pipelined chunked prefill across 2+ stages: overlap Stage 0 chunk i+1 with Stage 1..N chunk i
  // while strictly preserving FIFO chunk ordering on every stage!
  if (ctx.stages.length >= 2 && rem.length >= 2) {
    if (ctx.execStages.length === 1) {
      // Direct TLS 1.3: stage_server.py's 1-thread GPU executor enforces strict Stage 0 FIFO and
      // releases Stage 0 during downstream TLS transit so up to 2 chunks overlap end-to-end!
      const inFlight = [];
      for (const c of rem) {
        if (signal?.aborted) throw new Error('Request canceled');
        const pending = forwarder.forwardAllStages(sessionId, buildOpts(c));
        inFlight.push(pending);
        if (inFlight.length >= 2) {
          p.lastReply = await inFlight.shift();
        }
      }
      while (inFlight.length) {
        p.lastReply = await inFlight.shift();
      }
      return true;
    }
    // Multi-hop iroh QUIC: per-stage FIFO promise chains overlap Stage 0 chunk i+1 with Stage 1 chunk i!
    const stageChains = ctx.execStages.map(() => Promise.resolve());
    const chunkPromises = [];
    for (const c of rem) {
      if (signal?.aborted) throw new Error('Request canceled');
      const opts = buildOpts(c);
      chunkPromises.push(forwarder.chainPrefillChunk(sessionId, opts, stageChains, { temperature, topP, seed: useSeed }));
    }
    const metas = await Promise.all(chunkPromises);
    p.lastReply = metas.at(-1);
    return true;
  }

  for (const c of rem) {
    if (signal?.aborted) throw new Error('Request canceled');
    p.lastReply = await forwarder.forwardAllStages(sessionId, buildOpts(c));
    if (p.lastReply?.prefix_miss) return false;
  }
  return true;
}
