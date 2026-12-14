// What one generation has decided so far, shared by the decode loop and the speculative steps:
// the tokens generated, how far the stages' KV cache is committed (`kvLen`) and what the next
// frame must cut from it (`pendingTruncate`, `pendingCompactTree`), and the drafts the last stage
// proposed for the next step.

export class GenerationState {
  constructor({ sessionId, temperature, topP, useSeed, maxTokens, signal, promptIds, generatedIds, eosIds, onToken, onProgress, emitDelta, pendingTruncate, kvLen }) {
    this.sessionId = sessionId;
    this.temperature = temperature;
    this.topP = topP;
    this.useSeed = useSeed;
    this.maxTokens = maxTokens;
    this.signal = signal;
    this.promptIds = promptIds;
    this.generatedIds = generatedIds;
    this.eosIds = eosIds;
    this.onToken = onToken;
    this.onProgress = onProgress;
    // Streams text the head decoded alongside a step.
    this.emitDelta = emitDelta;
    this.pendingDecodeIds = [];
    this.finishReason = 'length';
    this.pendingTruncate = pendingTruncate;
    this.pendingCompactTree = null;
    this.kvLen = kvLen;
    this.done = false;
    this.nextInputTok = undefined;
    this.pendingEagleDrafts = [];
    this.pendingEagleLookahead = [];
    this.pendingEagleTree = null;
    this.draftSeedExtra = [];
    this.draftSynced = false;
    this.specDrafted = 0;
    this.specAccepted = 0;
  }

  // Takes sampled tokens up to an end-of-sequence token or the token budget; true when generation stops.
  recordNewTokens(newIds) {
    const accepted = [];
    let hitStop = false;
    for (const id of newIds) {
      if (this.eosIds.has(id)) {
        this.finishReason = 'stop';
        hitStop = true;
        break;
      }
      this.generatedIds.push(id);
      accepted.push(id);
      if (this.generatedIds.length >= this.maxTokens) {
        this.finishReason = 'length';
        hitStop = true;
        break;
      }
    }
    if (accepted.length) {
      this.onProgress?.([...this.generatedIds]);
      if (this.onToken) this.pendingDecodeIds.push(...accepted);
    }
    return hitStop;
  }
}
