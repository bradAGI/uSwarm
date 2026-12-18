// The decode loop of one generation: each step tries the speculative kinds in turn and otherwise
// decodes one token, batched with other sessions' steps when several are decoding.

import {
  draftModelK,
  draftModelStep,
  eagleChainStep,
  eagleTreeStep,
  ngramStep,
  wantsEagleChain,
  wantsEagleTree,
  wantsNgram,
} from './speculative-decoding.ts';

// Decodes until `g` is done or out of budget. `ctx` is the replica's context, `g` the GenerationState.
export async function runDecodeLoop(ctx, g) {
  while (!g.done && g.generatedIds.length < g.maxTokens) {
    if (g.signal?.aborted) throw new Error('Request canceled');
    const toDecode = g.pendingDecodeIds.length ? g.pendingDecodeIds : null;
    g.pendingDecodeIds = [];

    if (wantsEagleTree(ctx, g)) {
      await eagleTreeStep(ctx, g, toDecode);
      continue;
    }
    if (wantsEagleChain(ctx, g)) {
      await eagleChainStep(ctx, g, toDecode);
      continue;
    }
    const optimalK = draftModelK(ctx);
    if (optimalK > 0 && g.maxTokens - g.generatedIds.length >= 2) {
      if (await draftModelStep(ctx, g, toDecode, optimalK)) continue;
    }
    if (wantsNgram(ctx) && g.maxTokens - g.generatedIds.length >= 2) {
      await ngramStep(ctx, g, toDecode);
      continue;
    }

    let nextTok;
    if (ctx.supportsBatch && g.pendingTruncate === null && g.pendingCompactTree === null && ctx.decodeInFlight >= 2) {
      nextTok = await ctx.batcher.enqueue({
        sessionId: g.sessionId,
        tokenId: g.nextInputTok,
        decodePrevIds: toDecode,
        temperature: g.temperature,
        topP: g.topP,
        seed: g.useSeed,
        onDecodedDelta: g.emitDelta,
      });
    } else {
      const rearmEagle = ctx.hasEagle3 && ctx.decodeInFlight === 1 && ctx.speculativeMode !== 'off' && g.maxTokens - g.generatedIds.length >= 2;
      const lastHeadKind = ctx.stages.at(-1)?.info?.eagle3?.kind || '';
      const isDflash = lastHeadKind === 'dflash2' || lastHeadKind === 'dflash';
      const dflashBlockK = Math.max(1, (Number(ctx.stages.at(-1)?.info?.eagle3?.block_size) || 8) - 1);
      const rearmK = rearmEagle ? Math.min(isDflash ? dflashBlockK : (ctx.tuner.chooseSpeculativeK(6) || 4), g.maxTokens - g.generatedIds.length - 1) : 0;
      const stepReply = await ctx.forwarder.forwardAllStages(g.sessionId, {
        tokenIds: [g.nextInputTok],
        truncateTo: g.pendingTruncate,
        compactTree: g.pendingCompactTree,
        decodePrevIds: toDecode,
        temperature: g.temperature,
        topP: g.topP,
        seed: g.useSeed,
        ...(rearmK > 0 ? { eagle3K: rearmK } : {}),
        onDecodedDelta: g.emitDelta,
      });
      nextTok = stepReply.tokens?.[0];
      if (rearmK > 0) {
        if (Array.isArray(stepReply.next_draft_ids)) g.pendingEagleDrafts = stepReply.next_draft_ids;
        if (Array.isArray(stepReply.next_lookahead_ids)) g.pendingEagleLookahead = stepReply.next_lookahead_ids;
        if (Array.isArray(stepReply.next_tree_tokens) && Array.isArray(stepReply.next_tree_parents) && stepReply.next_tree_tokens.length >= 2) {
          g.pendingEagleTree = { tokens: stepReply.next_tree_tokens, parents: stepReply.next_tree_parents, prob: Number(stepReply.next_tree_prob ?? 0.5) };
        }
      }
    }
    g.kvLen += 1;
    g.pendingTruncate = null;
    g.pendingCompactTree = null;
    if (nextTok === undefined) break;
    g.done = g.recordNewTokens([nextTok]);
    g.nextInputTok = nextTok;
  }
}
