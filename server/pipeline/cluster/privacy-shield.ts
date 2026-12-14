// Shielded Privacy+ tiers and the decoy padding that hides a prompt's exact length from helpers.

import { randomInt } from 'node:crypto';

// Shielded Privacy+ tiers for distributed Head-and-Tail inference:
// - standard: Head >=1 + Tail >=1 local layers, zero noise, no padding.
// - enhanced: Deeper local Head (>=4) & Tail (>=2) layers, 32-token causal decoy bucketing
//   (100% bit-exact output), and subtle RMS-scaled Stage-0 activation noise (sigma = 0.015).
// - maximum: Deepest local Head (>=6) & Tail (>=3) layers, 32-token causal decoy bucketing,
//   stronger Stage-0 activation noise (sigma = 0.035), and relay-only transport (no direct TCP port).
export function privacyShieldProfile(mode = 'standard') {
  if (mode === 'maximum') {
    return { mode: 'maximum', minHeadLayers: 6, minTailLayers: 3, bucketSize: 32, noiseStd: 0.035, forceRelayOnly: true };
  }
  if (mode === 'enhanced') {
    return { mode: 'enhanced', minHeadLayers: 4, minTailLayers: 2, bucketSize: 32, noiseStd: 0.015, forceRelayOnly: false };
  }
  return { mode: 'standard', minHeadLayers: 1, minTailLayers: 1, bucketSize: 0, noiseStd: 0, forceRelayOnly: false };
}

// Pads a prompt with random trailing decoy tokens up to the next `bucketSize` multiple so
// middle-layer remote helpers cannot fingerprint exact prompt length. Because transformer
// self-attention is strictly causal, sampling at `samplePos = promptIds.length - 1` produces
// bit-exact output, and `truncate_to = promptIds.length` discards the decoys on decode step 1.
export function bucketPromptWithDecoys(promptIds, bucketSize = 32, { eosIds = null, vocabSize = 0 } = {}) {
  if (!Array.isArray(promptIds) || promptIds.length === 0 || !bucketSize || bucketSize <= 1) {
    return { tokens: promptIds ?? [], padCount: 0, samplePos: Math.max(0, (promptIds?.length ?? 1) - 1) };
  }
  const targetLen = Math.ceil(promptIds.length / bucketSize) * bucketSize;
  const padCount = targetLen - promptIds.length;
  if (padCount <= 0) {
    return { tokens: promptIds, padCount: 0, samplePos: promptIds.length - 1 };
  }
  const eos = eosIds instanceof Set ? eosIds : new Set(eosIds ?? []);
  const maxVocab = Number.isInteger(vocabSize) && vocabSize > 16 ? Math.min(vocabSize, 32000) : 0;
  const decoys = [];
  for (let i = 0; i < padCount; i++) {
    let tok = promptIds[randomInt(0, promptIds.length)];
    if (maxVocab > 16) {
      for (let tries = 0; tries < 8; tries++) {
        const cand = randomInt(1, maxVocab);
        if (!eos.has(cand)) { tok = cand; break; }
      }
    }
    decoys.push(tok);
  }
  return {
    tokens: [...promptIds, ...decoys],
    padCount,
    samplePos: promptIds.length - 1,
  };
}
