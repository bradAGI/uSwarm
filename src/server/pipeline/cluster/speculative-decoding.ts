// Speculative decoding steps for one generation: each proposes several tokens and has the stages
// verify them in one pass. The decode loop tries them in this order and takes the first that applies
// (each kind's `wants...` test, checked without awaiting anything):
// - EAGLE-3 / native MTP tree, then linear chain with async WAN lookahead (drafts from the last stage),
// - a dedicated draft model on the head,
// - prompt-lookup n-gram (or multi-branch tree) speculation.
//
// `ctx` is the replica's context and `g` the GenerationState; `toDecode` the generated ids whose
// text the head should decode alongside this step.

import { OP_FORWARD } from '../pipeline-wire.ts';

// Ultra-fast zero-VRAM suffix matcher in JS (<0.02 ms) used to propose 1-3 token continuations
// for async double-buffered WAN lookahead while the previous speculative frame is still in flight.
function proposeLookaheadNgram(history, k = 3, minGram = 2, maxGram = 4) {
  const n = history.length;
  if (k <= 0 || n < minGram + 1) return [];
  const winStart = Math.max(0, n - 2048);
  for (let g = Math.min(maxGram, n - 1); g >= minGram; g--) {
    const limit = n - g - 1;
    outer: for (let pos = limit; pos >= winStart; pos--) {
      for (let j = 0; j < g; j++) {
        if (history[pos + j] !== history[n - g + j]) continue outer;
      }
      const start = pos + g;
      const end = Math.min(start + k, n);
      if (end > start) return history.slice(start, end);
    }
  }
  return [];
}

// 0a. Auto-discovered EAGLE-3 / Native MTP Speculative Tree (verifies 8-20 branching tokens in ONE RTT!).
export function wantsEagleTree(ctx, g) {
  return ctx.hasEagle3 && ctx.decodeInFlight === 1 && g.pendingEagleTree && g.pendingEagleTree.tokens.length >= 2 && g.maxTokens - g.generatedIds.length >= 2;
}

export async function eagleTreeStep(ctx, g, toDecode) {
  const tree = g.pendingEagleTree;
  g.pendingEagleTree = null;
  const remainingBudget = g.maxTokens - g.generatedIds.length - 1;
  const nextTreeCfg = !ctx.isMoe && remainingBudget >= 2 ? ctx.tuner.chooseSpeculativeTree(Math.min(20, remainingBudget + 1)) : null;
  const tE0 = performance.now();
  const verifyReply = await ctx.forwarder.forwardAllStages(g.sessionId, {
    tokenIds: tree.tokens,
    treeTokens: tree.tokens,
    treeParents: tree.parents,
    truncateTo: g.pendingTruncate,
    compactTree: g.pendingCompactTree,
    decodePrevIds: toDecode,
    temperature: g.temperature,
    topP: g.topP,
    seed: g.useSeed,
    ...(nextTreeCfg ? { eagle3Tree: nextTreeCfg } : {}),
    eagle3K: Math.min(ctx.tuner.chooseSpeculativeK(6) || 4, Math.max(1, remainingBudget)),
    onDecodedDelta: g.emitDelta,
  });
  const accepted = Number(verifyReply.accepted_count ?? 0);
  const treeDepth = Math.max(1, ...tree.parents.map((_, idx) => {
    let d = 0; let c = idx;
    while (c > 0 && d < 32) { c = tree.parents[c]; d++; }
    return d;
  }));
  g.specDrafted += treeDepth;
  g.specAccepted += accepted;
  ctx.tuner.recordSpecStep({
    k: treeDepth,
    accepted,
    draftMs: treeDepth * 0.35,
    verifyTotalMs: performance.now() - tE0,
  });
  const emitted = verifyReply.tokens ?? [];
  const baseKv = g.kvLen;
  g.kvLen += 1 + accepted;
  if (Array.isArray(verifyReply.accepted_indices) && verifyReply.accepted_indices.length > 0) {
    g.pendingCompactTree = { base_len: baseKv, keep_indices: verifyReply.accepted_indices };
    g.pendingTruncate = null;
  } else {
    g.pendingCompactTree = null;
    g.pendingTruncate = g.kvLen;
  }
  g.pendingEagleDrafts = Array.isArray(verifyReply.next_draft_ids) ? verifyReply.next_draft_ids : [];
  g.pendingEagleTree = (Array.isArray(verifyReply.next_tree_tokens) && Array.isArray(verifyReply.next_tree_parents) && verifyReply.next_tree_tokens.length >= 2)
    ? { tokens: verifyReply.next_tree_tokens, parents: verifyReply.next_tree_parents, prob: Number(verifyReply.next_tree_prob ?? 0.5) }
    : null;
  g.done = g.recordNewTokens(emitted);
  g.nextInputTok = emitted.at(-1);
}

// 0b. Auto-discovered EAGLE-3 / Native MTP linear chain + Async Double-Buffered WAN Lookahead!
export function wantsEagleChain(ctx, g) {
  return ctx.hasEagle3 && ctx.decodeInFlight === 1 && g.pendingEagleDrafts.length > 0 && g.maxTokens - g.generatedIds.length >= 2;
}

export async function eagleChainStep(ctx, g, toDecode) {
  const draftIds = g.pendingEagleDrafts.slice(0, Math.min(g.pendingEagleDrafts.length, g.maxTokens - g.generatedIds.length - 1));
  const remainingAfterA = g.maxTokens - g.generatedIds.length - (1 + draftIds.length);
  const lastHeadKind = ctx.stages.at(-1)?.info?.eagle3?.kind || '';
  const isDflash = lastHeadKind === 'dflash2' || lastHeadKind === 'dflash';
  const dflashBlockK = Math.max(1, (Number(ctx.stages.at(-1)?.info?.eagle3?.block_size) || 8) - 1);
  const nextTreeCfg = !ctx.isMoe && !isDflash && remainingAfterA >= 2 ? ctx.tuner.chooseSpeculativeTree(Math.min(20, remainingAfterA + 1)) : null;
  const acceptSnap = ctx.tuner.snapshot().accept_rate ?? 0.5;
  const moeK = acceptSnap < 0.25 ? 2 : (acceptSnap < 0.70 ? 3 : 4);
  const targetK = isDflash ? dflashBlockK : (ctx.isMoe ? moeK : (ctx.tuner.chooseSpeculativeK(6) || 4));
  const nextEagleK = Math.min(targetK, Math.max(1, g.maxTokens - g.generatedIds.length - 1));
  const tE0 = performance.now();

  // Always-On Async Double-Buffered WAN Lookahead: prefer MTP/EAGLE-3 draft continuation
  // (fires on every WAN step!), falling back to n-gram match when no draft lookahead is queued.
  let lookaheadPromise = null;
  let lookaheadToks = null;
  const draftLook = g.pendingEagleLookahead.slice(0, Math.min(3, remainingAfterA));
  const hasDraftLook = draftLook.length >= 1;
  const canLookahead = ctx.directTransport
    && ctx.stages.length >= 2
    && g.pendingCompactTree === null
    && remainingAfterA >= 2
    && ctx.tuner.shouldAsyncLookahead({ topProb: 0.5, chainLen: draftIds.length, hasDraftLookahead: hasDraftLook });
  if (canLookahead) {
    if (hasDraftLook) {
      lookaheadToks = draftLook;
    } else {
      const predCont = proposeLookaheadNgram([...g.promptIds, ...g.generatedIds, ...draftIds], Math.min(3, remainingAfterA));
      if (predCont.length >= 1) {
        lookaheadToks = predCont;
      }
    }
  }
  const wantLookaheadK = (ctx.directTransport && ctx.stages.length >= 2 && ctx.tuner.shouldAsyncLookahead({ topProb: 0.5, chainLen: nextEagleK, hasDraftLookahead: true })) ? 3 : 0;

  const frameAPromise = ctx.forwarder.forwardAllStages(g.sessionId, {
    tokenIds: [g.nextInputTok, ...draftIds],
    draftIds,
    truncateTo: g.pendingTruncate,
    compactTree: g.pendingCompactTree,
    decodePrevIds: toDecode,
    temperature: g.temperature,
    topP: g.topP,
    seed: g.useSeed,
    ...(nextTreeCfg && !lookaheadToks && !wantLookaheadK ? { eagle3Tree: nextTreeCfg } : {}),
    eagle3K: nextEagleK,
    eagle3LookaheadK: wantLookaheadK,
    onDecodedDelta: g.emitDelta,
  });

  if (lookaheadToks) {
    const lookDrafts = lookaheadToks.slice(1);
    lookaheadPromise = ctx.forwarder.forwardAllStages(g.sessionId, {
      tokenIds: lookaheadToks,
      ...(lookDrafts.length ? { draftIds: lookDrafts } : {}),
      temperature: g.temperature,
      topP: g.topP,
      seed: g.useSeed,
      ...(nextTreeCfg && !wantLookaheadK ? { eagle3Tree: nextTreeCfg } : {}),
      eagle3K: nextEagleK,
      eagle3LookaheadK: wantLookaheadK,
      lookahead: true,
      expectKvLen: g.kvLen + 1 + draftIds.length,
    });
  }

  const verifyReply = await frameAPromise;
  const accepted = Number(verifyReply.accepted_count ?? 0);
  g.specDrafted += draftIds.length;
  g.specAccepted += accepted;
  ctx.tuner.recordSpecStep({
    k: draftIds.length,
    accepted,
    draftMs: draftIds.length * 0.35,
    verifyTotalMs: performance.now() - tE0,
  });
  const emitted = verifyReply.tokens ?? [];
  g.kvLen += 1 + accepted;
  g.pendingTruncate = accepted < draftIds.length ? g.kvLen : null;
  g.pendingEagleDrafts = Array.isArray(verifyReply.next_draft_ids) ? verifyReply.next_draft_ids : [];
  g.pendingEagleLookahead = Array.isArray(verifyReply.next_lookahead_ids) ? verifyReply.next_lookahead_ids : [];
  g.pendingEagleTree = (Array.isArray(verifyReply.next_tree_tokens) && Array.isArray(verifyReply.next_tree_parents) && verifyReply.next_tree_tokens.length >= 2)
    ? { tokens: verifyReply.next_tree_tokens, parents: verifyReply.next_tree_parents, prob: Number(verifyReply.next_tree_prob ?? 0.5) }
    : null;
  g.pendingCompactTree = null;
  g.done = g.recordNewTokens(emitted);
  g.nextInputTok = emitted.at(-1);

  // Resolve in-flight double-buffered lookahead Frame B cleanly (commit on exact match, else discard & truncate).
  if (lookaheadPromise) {
    const lookReply = await lookaheadPromise.catch(() => null);
    const hitLookahead = !g.done
      && lookReply
      && !lookReply.skipped_lookahead
      && accepted === draftIds.length
      && emitted.at(-1) === lookaheadToks[0]
      && Array.isArray(lookReply.tokens)
      && lookReply.tokens.length > 0;
    if (hitLookahead) {
      const lookDraftLen = lookaheadToks.length - 1;
      const lookAcc = Number(lookReply.accepted_count ?? 0);
      if (lookDraftLen > 0) {
        g.specDrafted += lookDraftLen;
        g.specAccepted += lookAcc;
      }
      g.kvLen += 1 + lookAcc;
      g.pendingTruncate = lookAcc < lookDraftLen ? g.kvLen : null;
      if (Array.isArray(lookReply.next_draft_ids)) g.pendingEagleDrafts = lookReply.next_draft_ids;
      if (Array.isArray(lookReply.next_lookahead_ids)) g.pendingEagleLookahead = lookReply.next_lookahead_ids;
      if (Array.isArray(lookReply.next_tree_tokens) && Array.isArray(lookReply.next_tree_parents) && lookReply.next_tree_tokens.length >= 2) {
        g.pendingEagleTree = { tokens: lookReply.next_tree_tokens, parents: lookReply.next_tree_parents, prob: Number(lookReply.next_tree_prob ?? 0.5) };
      }
      g.done = g.recordNewTokens(lookReply.tokens);
      g.nextInputTok = lookReply.tokens.at(-1);
    } else if (lookReply && !lookReply.skipped_lookahead) {
      // Frame B ran on stale KV — ensure next frame truncates cleanly back to true committed kvLen!
      g.pendingTruncate = g.kvLen;
    }
  }
}

// 1. Dedicated Draft Model speculation (when loaded and single-user).
// How many tokens to draft this step: 0 when the draft model is not used.
export function draftModelK(ctx) {
  return ctx.hasDraft && ctx.decodeInFlight === 1 ? ctx.tuner.chooseSpeculativeK(8) : 0;
}

// Resolves to false when the draft model proposed nothing (the step then decodes one token).
export async function draftModelStep(ctx, g, toDecode, optimalK) {
  const k = Math.min(optimalK, g.maxTokens - g.generatedIds.length);
  const draftSeedTokens = g.draftSynced ? [...g.draftSeedExtra, g.nextInputTok] : [...g.promptIds, g.nextInputTok];
  g.draftSeedExtra = [];
  const tDraft0 = performance.now();
  const noiseStd = ctx.forwarder.stage0NoiseStd();
  const fused = await ctx.headClient().request(OP_FORWARD, {
    helper: 'draft_and_forward',
    session_id: g.sessionId,
    next_token: g.nextInputTok,
    draft_seed_tokens: draftSeedTokens,
    k,
    out_wire_dtype: ctx.forwarder.wireForSeqLen(1 + k),
    ...(noiseStd > 0 ? { privacy_noise_std: noiseStd } : {}),
    ...(g.temperature > 0 ? { temperature: g.temperature } : {}),
    ...(g.topP < 1 ? { top_p: g.topP } : {}),
    ...(g.temperature > 0 ? { seed: g.useSeed } : {}),
    ...(g.pendingTruncate !== null ? { truncate_to: g.pendingTruncate } : {}),
    ...(toDecode ? { decode_prev_ids: toDecode } : {}),
  });
  const draftAndS0Ms = performance.now() - tDraft0;
  if (fused.meta.decoded_delta) g.emitDelta(fused.meta.decoded_delta);
  g.draftSynced = true;
  const draftIds = fused.meta.draft_ids ?? [];
  if (draftIds.length) {
    const tVerify0 = performance.now();
    const remainingAfterA = g.maxTokens - g.generatedIds.length - (1 + draftIds.length);
    // Generic Async Double-Buffered WAN Lookahead (with 2-branch Prose Tree-Lookahead when uncertain!)
    const draftTopProb = Number(fused.meta.draft_top_prob ?? 0.5);
    const draftAltTok = Number.isInteger(fused.meta.draft_alt_token) ? fused.meta.draft_alt_token : null;
    let lookaheadPromise = null;
    let lookaheadToks = null;
    let lookaheadIsTree = false;
    if (
      ctx.stages.length >= 2
      && g.pendingCompactTree === null
      && remainingAfterA >= 2
      && ctx.tuner.shouldAsyncLookahead({ topProb: draftTopProb, chainLen: draftIds.length })
    ) {
      const predCont = proposeLookaheadNgram([...g.promptIds, ...g.generatedIds, ...draftIds], Math.min(3, remainingAfterA));
      if (predCont.length >= 1) lookaheadToks = predCont;
    }
    const verifyPromise = ctx.forwarder.forwardFromStage1(g.sessionId, fused.meta, fused.payload, {
      tokenIds: [g.nextInputTok, ...draftIds],
      truncateTo: g.pendingTruncate,
      draftIds,
      temperature: g.temperature,
      topP: g.topP,
      seed: g.useSeed,
    });
    if (lookaheadToks) {
      const lookDrafts = lookaheadToks.slice(1);
      // When draft confidence is moderate (prose) and we have a runner-up candidate, verify BOTH branches in one tree pass!
      if (draftAltTok !== null && draftTopProb < 0.75 && lookDrafts.length >= 1 && draftAltTok !== lookDrafts[0]) {
        lookaheadIsTree = true;
        const treeTokens = [lookaheadToks[0], ...lookDrafts, draftAltTok];
        const treeParents = [-1, ...lookDrafts.map((_, idx) => idx), 0];
        lookaheadPromise = ctx.forwarder.forwardAllStages(g.sessionId, {
          tokenIds: treeTokens,
          treeTokens,
          treeParents,
          temperature: g.temperature,
          topP: g.topP,
          seed: g.useSeed,
          lookahead: true,
          expectKvLen: g.kvLen + 1 + draftIds.length,
        });
      } else {
        lookaheadPromise = ctx.forwarder.forwardAllStages(g.sessionId, {
          tokenIds: lookaheadToks,
          ...(lookDrafts.length ? { draftIds: lookDrafts } : {}),
          temperature: g.temperature,
          topP: g.topP,
          seed: g.useSeed,
          lookahead: true,
          expectKvLen: g.kvLen + 1 + draftIds.length,
        });
      }
    }
    const verifyReply = await verifyPromise;
    const verifyMs = performance.now() - tVerify0;
    const accepted = Number(verifyReply.accepted_count ?? 0);
    g.specDrafted += draftIds.length;
    g.specAccepted += accepted;
    ctx.tuner.recordSpecStep({
      k: draftIds.length,
      accepted,
      draftMs: draftAndS0Ms * 0.65,
      verifyTotalMs: verifyMs + draftAndS0Ms * 0.35,
      payloadBytes: fused.payload?.length ?? 0,
    });

    const emitted = verifyReply.tokens ?? [];
    g.kvLen += 1 + accepted;
    g.pendingTruncate = accepted < draftIds.length ? g.kvLen : null;
    // When all k drafts were accepted, draft KV hasn't seen the k-th draft token yet; feed it next step!
    g.draftSeedExtra = (accepted === draftIds.length && draftIds.length > 0) ? [draftIds.at(-1)] : [];
    g.pendingCompactTree = null;
    g.done = g.recordNewTokens(emitted);
    g.nextInputTok = emitted.at(-1);

    if (lookaheadPromise) {
      const lookReply = await lookaheadPromise.catch(() => null);
      const hitLookahead = !g.done
        && lookReply
        && !lookReply.skipped_lookahead
        && accepted === draftIds.length
        && emitted.at(-1) === lookaheadToks[0]
        && Array.isArray(lookReply.tokens)
        && lookReply.tokens.length > 0;
      if (hitLookahead) {
        const lookDraftLen = lookaheadToks.length - 1;
        const lookAcc = Number(lookReply.accepted_count ?? 0);
        if (lookDraftLen > 0) {
          g.specDrafted += lookDraftLen;
          g.specAccepted += lookAcc;
        }
        if (lookaheadIsTree && Array.isArray(lookReply.accepted_indices) && lookReply.accepted_indices.length) {
          g.pendingCompactTree = { base_len: g.kvLen, keep_indices: lookReply.accepted_indices };
          g.kvLen += lookReply.accepted_indices.length;
          g.pendingTruncate = null;
        } else {
          g.kvLen += 1 + lookAcc;
          g.pendingTruncate = lookAcc < lookDraftLen ? g.kvLen : null;
        }
        g.draftSeedExtra = [...g.draftSeedExtra, ...lookaheadToks.slice(0, 1 + lookAcc)];
        g.done = g.recordNewTokens(lookReply.tokens);
        g.nextInputTok = lookReply.tokens.at(-1);
      } else if (lookReply && !lookReply.skipped_lookahead) {
        g.pendingTruncate = g.kvLen;
      }
    }
    return true;
  }
  return false;
}

// 2. Zero-VRAM Prompt-Lookup (N-gram) / Multi-Branch Tree Speculation (only when model has
//    no dedicated draft model and no Native MTP / EAGLE-3 head).
export function wantsNgram(ctx) {
  return !ctx.hasDraft && !ctx.hasEagle3 && !(ctx.allCloud && ctx.ringChained && !ctx.directTransport) && ctx.decodeInFlight === 1 && (
    ctx.speculativeMode === 'ngram'
    || ctx.speculativeMode === 'tree'
    || (ctx.speculativeMode === 'auto' && ctx.tuner.snapshot().ring_rtt_ms >= 6)
  );
}

export async function ngramStep(ctx, g, toDecode) {
  const useTree = ctx.speculativeMode === 'tree'
    || (ctx.speculativeMode === 'auto' && ctx.tuner.snapshot().ring_rtt_ms >= 20);
  const k = Math.min(5, g.maxTokens - g.generatedIds.length);
  const history = [...g.promptIds, ...g.generatedIds];
  const noiseStd = ctx.forwarder.stage0NoiseStd();
  const fused = await ctx.headClient().request(OP_FORWARD, {
    helper: 'ngram_and_forward',
    session_id: g.sessionId,
    next_token: g.nextInputTok,
    history,
    k,
    use_tree: useTree,
    out_wire_dtype: ctx.forwarder.wireForSeqLen(1 + k),
    ...(noiseStd > 0 ? { privacy_noise_std: noiseStd } : {}),
    ...(g.temperature > 0 ? { temperature: g.temperature } : {}),
    ...(g.topP < 1 ? { top_p: g.topP } : {}),
    ...(g.temperature > 0 ? { seed: g.useSeed } : {}),
    ...(g.pendingTruncate !== null ? { truncate_to: g.pendingTruncate } : {}),
    ...(g.pendingCompactTree ? { compact_tree: g.pendingCompactTree } : {}),
    ...(toDecode ? { decode_prev_ids: toDecode } : {}),
  });
  if (fused.meta.decoded_delta) g.emitDelta(fused.meta.decoded_delta);
  const draftIds = fused.meta.draft_ids ?? [];
  const treeTokens = fused.meta.tree_tokens ?? null;
  const treeParents = fused.meta.tree_parents ?? null;
  const verifyReply = await ctx.forwarder.forwardFromStage1(g.sessionId, fused.meta, fused.payload, {
    tokenIds: treeTokens ?? [g.nextInputTok, ...draftIds],
    truncateTo: g.pendingTruncate,
    compactTree: g.pendingCompactTree,
    ...(treeTokens && treeParents ? { treeTokens, treeParents } : (draftIds.length ? { draftIds } : {})),
    temperature: g.temperature,
    topP: g.topP,
    seed: g.useSeed,
  });
  const emitted = verifyReply.tokens ?? [];
  const accepted = Number(verifyReply.accepted_count ?? 0);
  if (draftIds.length) {
    g.specDrafted += draftIds.length;
    g.specAccepted += accepted;
  }
  const baseKv = g.kvLen;
  g.kvLen += 1 + accepted;
  if (treeTokens && verifyReply.accepted_indices) {
    g.pendingCompactTree = { base_len: baseKv, keep_indices: verifyReply.accepted_indices };
    g.pendingTruncate = null;
  } else {
    g.pendingCompactTree = null;
    g.pendingTruncate = (draftIds.length > 0 && accepted < draftIds.length) ? g.kvLen : null;
  }
  g.done = g.recordNewTokens(emitted);
  g.nextInputTok = emitted.at(-1);
}
