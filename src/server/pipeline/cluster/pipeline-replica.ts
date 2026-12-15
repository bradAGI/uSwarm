// One active N-stage pipeline replica: Stage 0 (local) + Stages 1..N-1 (remote over iroh QUIC,
// either direct stage-to-stage chained ring or star-routed). Supports true continuous GPU
// micro-batching (OP_FORWARD_BATCH), RTT/bandwidth auto-tuning (PipelineTuner), and
// adaptive fused speculative decoding.
//
// The replica runs a generation from end to end (tokenize, prefill, decode, final text); the parts
// it hands work to share one context object, built in the constructor:
//   { stages, execStages, ringChained, directTransport, allCloud, modelInfo, isMoe, speculativeMode,
//     eosIds, hasDraft, hasEagle3, supportsBatch, tuner, forwarder, batcher, headClient(),
//     decodeInFlight }
// where `decodeInFlight` is the one field that changes: how many of its sessions are decoding.

import { randomInt, randomUUID } from 'node:crypto';

import { OP_FORWARD, OP_INFO } from '../pipeline-wire.ts';
import { computePayoutShares } from './layer-plan.ts';
import { PipelineTuner } from '../pipeline-tuner.ts';
import { DecodeBatcher } from './decode-batcher.ts';
import { runDecodeLoop } from './decode-loop.ts';
import { GenerationState } from './generation-state.ts';
import { PREFIX_CACHE_MIN_TOKENS, PrefixCache } from './prefix-cache.ts';
import { runPrefill } from './prefill.ts';
import { privacyShieldProfile } from './privacy-shield.ts';
import { StageForwarder } from './stage-forwarder.ts';
import { ThinkingStreamParser } from './thinking-stream-parser.ts';

export class PipelineReplica {
  #headWorker;
  #stages; // [{ role: 'local' | 'remote' | 'local-tail', peerId, client, start_layer, end_layer, info }]
  #ringChained;
  #directTransport;
  #shielded;
  #allCloud;
  #privacyShield;
  #modelInfo;
  #wireDtype;
  #speculativeMode;
  #eosIds;
  #hasDraft;
  #hasEagle3;
  #supportsBatch;
  #prefixCache;
  #tuner;
  #forwarder;
  #batcher;
  #ctx;
  #inFlight = 0;
  #keepaliveTimer = null;
  #onStats;

  constructor({
    headWorker,
    stages,
    execStages = null,
    ringChained = false,
    directTransport = false,
    shielded = false,
    allCloud = false,
    privacyShield = 'standard',
    modelInfo,
    wireDtype = 'auto',
    speculativeMode = 'auto',
    eosIds = [],
    hasDraft = false,
    initialRttMs = 1,
    initialLinkMbps = 180,
    onStats = null,
  }) {
    this.#headWorker = headWorker;
    this.#stages = stages;
    // Active RPC stages (when direct TLS 1.3 or ring chaining is active, this is [Stage 0] or [Stage 0, Stage 1, ...])
    const activeStages = execStages ?? stages;
    this.#ringChained = ringChained;
    this.#directTransport = directTransport;
    this.#shielded = shielded;
    this.#allCloud = Boolean(allCloud);
    this.#privacyShield = privacyShieldProfile(privacyShield).mode;
    this.#modelInfo = modelInfo;
    const isMoe = Number(modelInfo?.config?.num_experts ?? modelInfo?.config?.n_routed_experts ?? modelInfo?.config?.num_local_experts ?? 0) >= 16;
    this.#wireDtype = wireDtype;
    this.#speculativeMode = speculativeMode;
    this.#eosIds = new Set(eosIds);
    this.#hasDraft = hasDraft;
    this.#hasEagle3 = Boolean(stages.at(-1)?.info?.eagle3 || stages.at(-1)?.info?.mtp_head);
    // In shielded mode, never send raw token_ids to remote stages.
    const needsPleIds = !shielded && (stages.some(s => Boolean(s.info?.needs_ple_ids)) || Boolean(modelInfo.config?.ple_layer_ids?.length));
    this.#supportsBatch = stages.every(s => s.info?.supports_batch !== false);
    this.#prefixCache = new PrefixCache({
      enabled: stages.length > 0 && stages.every(s => s.info?.supports_prefix_cache === true),
      exactOnly: stages.some(s => s.info?.prefix_cache_exact_only === true),
    });
    this.#tuner = new PipelineTuner({ initialRttMs, initialLinkMbps });
    this.#onStats = onStats;
    this.#forwarder = new StageForwarder({
      stages,
      execStages: activeStages,
      ringChained,
      needsPleIds,
      shielded,
      privacyShield: this.#privacyShield,
      modelInfo,
      wireDtype,
      eosIds: this.#eosIds,
      tuner: this.#tuner,
    });
    this.#ctx = {
      stages,
      execStages: activeStages,
      ringChained,
      directTransport,
      allCloud: this.#allCloud,
      modelInfo,
      isMoe,
      speculativeMode,
      eosIds: this.#eosIds,
      hasDraft,
      hasEagle3: this.#hasEagle3,
      supportsBatch: this.#supportsBatch,
      tuner: this.#tuner,
      forwarder: this.#forwarder,
      batcher: null,
      headClient: () => this.#headClient,
      decodeInFlight: 0,
    };
    this.#batcher = new DecodeBatcher({
      forwarder: this.#forwarder,
      tuner: this.#tuner,
      stageCount: stages.length,
      activeSessions: () => this.#ctx.decodeInFlight,
    });
    this.#ctx.batcher = this.#batcher;
    // Keep remote QUIC streams + NAT pinholes warm between chat turns (zero-IPC Node ping prevents idle NAT stalls!).
    const remoteExec = activeStages.filter(s => (s.role === 'remote' || s.role === 'remote-head') && s.client);
    if (remoteExec.length) {
      this.#keepaliveTimer = setInterval(() => {
        if (this.#inFlight > 0) return;
        for (const s of remoteExec) {
          if (!s.client.closed) s.client.request(OP_INFO, { ping: true }, null, { timeoutMs: 8000 }).catch(() => {});
        }
      }, 5_000);
      this.#keepaliveTimer.unref?.();
    }
  }

  get inFlight() {
    return this.#inFlight;
  }

  get #headClient() {
    return this.#headWorker?.client ?? this.#stages[0]?.client;
  }

  describe() {
    const snap = this.#tuner.snapshot();
    const stageDesc = this.#stages.map(s => ({
      role: s.role,
      peer_id: s.peerId,
      start_layer: s.start_layer,
      end_layer: s.end_layer,
      backend: s.info?.backend ?? 'unknown',
      device: s.info?.device ?? 'unknown',
      vram_mb: s.info?.vram_mb ?? 0,
      ram_mb: s.info?.ram_mb ?? 0,
      moe_offload: s.info?.moe_offload ?? null,
      bandwidth_gbps: s.info?.bandwidth_gbps ?? 0,
      measured_gbps: s.info?.measured_gbps ?? null,
      quantized_bits: s.info?.quantized_bits ?? 0,
      quant_backend: s.info?.quant_backend ?? null,
      tp_size: s.info?.tp_size ?? 1,
      active_mb: s.info?.active_mb ?? 0,
    }));
    const payoutShares = computePayoutShares(stageDesc);
    const shareByPeer = new Map(payoutShares.map(p => [p.peer_id, p.share_pct]));
    for (const s of stageDesc) s.share_pct = shareByPeer.get(s.peer_id) ?? 0;
    return {
      model: this.#modelInfo.modelName,
      repo: this.#modelInfo.repo,
      revision: this.#modelInfo.revision,
      num_layers: this.#modelInfo.numLayers,
      speculative: this.#hasEagle3 || this.#hasDraft || this.#speculativeMode === 'ngram' || this.#speculativeMode === 'tree',
      speculative_mode: this.#stages.at(-1)?.info?.mtp_head ? 'mtp' : (this.#stages.at(-1)?.info?.eagle3 ? 'eagle3' : (this.#hasDraft ? 'draft' : this.#speculativeMode)),
      ring_chained: this.#ringChained,
      direct_transport: this.#directTransport,
      shielded: this.#shielded,
      all_cloud: this.#allCloud,
      privacy_shield: this.#privacyShield,
      payout_shares: payoutShares,
      ring_rtt_ms: snap.ring_rtt_ms,
      wire_dtype: this.#wireDtype,
      batched: this.#supportsBatch,
      prefix_cache: this.#prefixCache.describe(),
      tuner: snap,
      stages: stageDesc,
    };
  }

  // Runs one chat completion end-to-end across all stages, automatically coalescing concurrent
  // sessions into batched GPU + TLS/QUIC forward passes (`OP_FORWARD_BATCH`), running Prompt-Lookup
  // N-gram / Tree / Draft speculation, and supporting mid-stream token-history replay failover!
  async generate({ messages, maxTokens = 256, temperature = 0, topP = 1, seed = null, thinking = null, signal = null, onToken = null, onReasoning = null, replayPrefixIds = null, onProgress = null }) {
    this.#inFlight++;
    const sessionId = randomUUID();
    const useSeed = seed ?? randomInt(1, 0x7fffffff);
    const tStart = performance.now();
    let firstTokenMs = null;
    let inDecode = false;
    let closeSavePrefixId = null;
    try {
      if (signal?.aborted) throw new Error('Request canceled');
      const tokRes = await this.#headClient.request(OP_FORWARD, {
        helper: 'tokenize',
        messages,
        ...(thinking === false ? { thinking: false } : {}),
      });
      const basePromptIds = tokRes.meta.token_ids ?? [];
      const promptIds = replayPrefixIds?.length ? [...basePromptIds, ...replayPrefixIds] : basePromptIds;
      if (Array.isArray(tokRes.meta.eos_token_ids)) {
        for (const id of tokRes.meta.eos_token_ids) this.#eosIds.add(id);
      }
      if (!promptIds.length) throw new Error('Empty prompt after tokenization');

      // Adaptive prefill chunk size + Multi-Stage KV Prefix Caching (skips repeated system/chat prefix!).
      const hidden = this.#stages[0]?.info?.hidden_size || this.#modelInfo.hiddenSize || 1024;
      const chunkTokens = this.#tuner.choosePrefillChunkSize(hidden);
      const { startOffset, prefixRestore } = this.#prefixCache.restoreFor(promptIds);
      const shieldProf = privacyShieldProfile(this.#privacyShield);
      const bucketSize = (this.#shielded && this.#stages.length >= 2) ? shieldProf.bucketSize : 0;
      const promptPrefixId = (this.#prefixCache.enabled && !bucketSize && promptIds.length >= PREFIX_CACHE_MIN_TOKENS)
        ? `pf-${randomUUID().slice(0, 12)}`
        : null;
      const prefill = {
        sessionId,
        promptIds,
        chunkTokens,
        bucketSize,
        maxTokens,
        temperature,
        topP,
        useSeed,
        promptPrefixId,
        signal,
        lastReply: null,
        padCount: 0,
      };
      const prefillOk = await runPrefill(this.#ctx, prefill, startOffset, prefixRestore);
      if (!prefillOk && prefixRestore) {
        this.#prefixCache.forget(prefixRestore.prefix_id);
        await this.#forwarder.closeSession(sessionId);
        await runPrefill(this.#ctx, prefill, 0, null);
      } else if (prefixRestore) {
        this.#prefixCache.noteHit(startOffset);
      }
      if (promptPrefixId) this.#prefixCache.record(promptPrefixId, promptIds);
      const lastReply = prefill.lastReply;

      const thinkParser = new ThinkingStreamParser(Boolean(tokRes.meta.starts_in_thinking) && thinking !== false);
      let emittedText = '';
      const generatedIds = replayPrefixIds?.length ? [...replayPrefixIds] : [];
      if (replayPrefixIds?.length) {
        const preDec = await this.#headClient.request(OP_FORWARD, { helper: 'decode', token_ids: replayPrefixIds });
        emittedText = preDec.meta.text ?? '';
        thinkParser.push(emittedText);
      }

      const g = new GenerationState({
        sessionId,
        temperature,
        topP,
        useSeed,
        maxTokens,
        signal,
        promptIds,
        generatedIds,
        eosIds: this.#eosIds,
        onToken,
        onProgress,
        emitDelta: delta => {
          if (!delta) return;
          emittedText += delta;
          const parsed = thinkParser.push(delta);
          if (parsed.reasoning) onReasoning?.(parsed.reasoning);
          if (parsed.content) onToken?.(parsed.content);
        },
        pendingTruncate: prefill.padCount > 0 ? promptIds.length : null,
        kvLen: promptIds.length,
      });

      const firstTok = lastReply.tokens?.[0];
      if (firstTok === undefined) throw new Error('Final stage returned no token');
      const tFirstToken = performance.now();
      firstTokenMs = Math.round(tFirstToken - tStart);
      g.done = g.recordNewTokens([firstTok]);
      g.nextInputTok = firstTok;
      g.pendingEagleDrafts = Array.isArray(lastReply.next_draft_ids) ? lastReply.next_draft_ids : [];
      g.pendingEagleLookahead = Array.isArray(lastReply.next_lookahead_ids) ? lastReply.next_lookahead_ids : [];
      g.pendingEagleTree = (Array.isArray(lastReply.next_tree_tokens) && Array.isArray(lastReply.next_tree_parents) && lastReply.next_tree_tokens.length >= 2)
        ? { tokens: lastReply.next_tree_tokens, parents: lastReply.next_tree_parents, prob: Number(lastReply.next_tree_prob ?? 0.5) }
        : null;
      inDecode = true;
      this.#ctx.decodeInFlight++;

      await runDecodeLoop(this.#ctx, g);

      const finalDec = await this.#headClient.request(OP_FORWARD, {
        helper: 'decode',
        token_ids: generatedIds,
      });
      const fullText = finalDec.meta.text ?? '';
      if (fullText.length > emittedText.length) {
        const parsed = thinkParser.push(fullText.slice(emittedText.length));
        if (parsed.reasoning) onReasoning?.(parsed.reasoning);
        if (parsed.content) onToken?.(parsed.content);
      }
      const flushed = thinkParser.flush();
      if (flushed.reasoning) onReasoning?.(flushed.reasoning);
      if (flushed.content) onToken?.(flushed.content);

      let tokPerSec = null;
      if (generatedIds.length >= 2) {
        const decodeSec = Math.max(0.05, (performance.now() - tFirstToken) / 1000);
        tokPerSec = Number(((generatedIds.length - 1) / decodeSec).toFixed(1));
      }
      this.#onStats?.({
        tokens_per_second: tokPerSec,
        first_token_ms: firstTokenMs,
        speculative_accept_rate: g.specDrafted > 0 ? Number((g.specAccepted / g.specDrafted).toFixed(2)) : null,
        tuner: this.#tuner.snapshot(),
      });

      // Cache completed conversation KV prefix on OP_CLOSE (exact kvLen tokens fed into stages!) for instant next-turn TTFT.
      if (
        this.#prefixCache.enabled
        && !signal?.aborted
        && g.pendingTruncate === null
        && g.pendingCompactTree === null
        && generatedIds.length >= 2
      ) {
        const committedTokens = [...promptIds, ...generatedIds.slice(0, -1)];
        if (committedTokens.length === g.kvLen && committedTokens.length >= PREFIX_CACHE_MIN_TOKENS) {
          closeSavePrefixId = `pf-${randomUUID().slice(0, 12)}`;
          this.#prefixCache.record(closeSavePrefixId, committedTokens);
        }
      }

      return {
        text: thinkParser.content,
        reasoning: thinkParser.reasoning,
        finishReason: g.finishReason,
        usage: {
          prompt_tokens: promptIds.length,
          completion_tokens: generatedIds.length,
          total_tokens: promptIds.length + generatedIds.length,
        },
      };
    } finally {
      if (inDecode) this.#ctx.decodeInFlight--;
      await this.#forwarder.closeSession(sessionId, { savePrefixId: closeSavePrefixId });
      this.#inFlight--;
    }
  }

  async stop() {
    this.#batcher.stop();
    clearInterval(this.#keepaliveTimer);
    this.#keepaliveTimer = null;
    for (const s of this.#stages) {
      if ((s.role === 'remote' || s.role === 'remote-head') && s.client) s.client.close();
    }
    if (this.#headWorker) await this.#headWorker.stop();
  }
}
