// Multi-stage KV prefix caching: which earlier prompts' KV the stages still hold, and the longest
// one a new prompt can restore instead of prefilling again.

export const PREFIX_CACHE_MAX_ENTRIES = 12;
export const PREFIX_CACHE_MIN_TOKENS = 16;

// Finds the longest cached KV prefix matching `promptIds` (strictly shorter than `promptIds.length`
// so at least 1 new suffix token runs to sample the first token). When `exactOnly` is true (hybrid
// linear-attention stages without O(1) recurrent trim), matches only at exact saved snapshot boundaries.
export function findBestPrefixMatch(prefixMap, promptIds, { minLen = PREFIX_CACHE_MIN_TOKENS, exactOnly = false } = {}) {
  if (!prefixMap || !prefixMap.size || !Array.isArray(promptIds) || promptIds.length <= minLen) return null;
  let best = null;
  for (const [prefixId, entry] of prefixMap.entries()) {
    const cached = entry?.tokenIds;
    if (!Array.isArray(cached) || cached.length < minLen) continue;
    if (exactOnly || entry.exactOnly) {
      if (cached.length >= promptIds.length) continue;
      let eq = true;
      for (let i = 0; i < cached.length; i++) {
        if (cached[i] !== promptIds[i]) { eq = false; break; }
      }
      if (eq && (!best || cached.length > best.len)) {
        best = { prefixId, len: cached.length };
      }
      continue;
    }
    const maxCheck = Math.min(cached.length, promptIds.length - 1);
    if (maxCheck < minLen || (best && maxCheck <= best.len)) continue;
    let m = 0;
    while (m < maxCheck && cached[m] === promptIds[m]) m++;
    if (m >= minLen && (!best || m > best.len)) {
      best = { prefixId, len: m };
    }
  }
  return best;
}

// One replica's cache, kept only when every stage can save and restore a prefix.
export class PrefixCache {
  #entries = new Map();
  #hits = 0;
  #savedTokens = 0;
  #enabled;
  #exactOnly;

  constructor({ enabled, exactOnly }) {
    this.#enabled = enabled;
    this.#exactOnly = exactOnly;
  }

  get enabled() {
    return this.#enabled;
  }

  // Where a prompt's prefill can start: after the longest cached prefix worth restoring.
  restoreFor(promptIds) {
    let startOffset = 0;
    let prefixRestore = null;
    if (this.#enabled) {
      const hit = findBestPrefixMatch(this.#entries, promptIds, { exactOnly: this.#exactOnly });
      const suffixLen = hit ? promptIds.length - hit.len : 0;
      // Hybrid SSM / GatedDeltaNet layers must step multi-token suffixes 1 token at a time after
      // prefix restore (~25x slower/tok than parallel prefill), so only restore when it actually wins.
      const worthwhile = hit && (!this.#exactOnly || suffixLen <= 4 || hit.len >= suffixLen * 25);
      if (worthwhile) {
        startOffset = hit.len;
        prefixRestore = { prefix_id: hit.prefixId, prefix_len: hit.len };
        const cur = this.#entries.get(hit.prefixId);
        if (cur) {
          this.#entries.delete(hit.prefixId);
          this.#entries.set(hit.prefixId, cur);
        }
      }
    }
    return { startOffset, prefixRestore };
  }

  forget(prefixId) {
    this.#entries.delete(prefixId);
  }

  noteHit(savedTokens) {
    this.#hits++;
    this.#savedTokens += savedTokens;
  }

  record(prefixId, tokenIds) {
    if (!this.#enabled || !prefixId || !Array.isArray(tokenIds) || tokenIds.length < PREFIX_CACHE_MIN_TOKENS) return;
    this.#entries.delete(prefixId);
    this.#entries.set(prefixId, { tokenIds: [...tokenIds], exactOnly: this.#exactOnly });
    while (this.#entries.size > PREFIX_CACHE_MAX_ENTRIES) {
      const oldest = this.#entries.keys().next().value;
      if (oldest !== undefined) this.#entries.delete(oldest);
      else break;
    }
  }

  describe() {
    return {
      enabled: this.#enabled,
      entries: this.#entries.size,
      hits: this.#hits,
      saved_tokens: this.#savedTokens,
    };
  }
}
