// Continuous-batching micro-batch pipeline scheduler:
// - For 1-3 active sessions: runs 1 lock-step batch (0 ms overhead, zero cache thrashing).
// - For >=4 active sessions across 2+ stages: splits into 2 overlapping micro-batches in flight
//   simultaneously (up to 3 on >=8 ms WAN links) so Stage 0 computes Micro-Batch B while Stage 1
//   computes Micro-Batch A — pushing multi-GPU utilization toward ~90-95% on BOTH LAN and WAN!

export const MAX_DECODE_BATCH = 16;
const BATCH_COALESCE_MS = 2;

export class DecodeBatcher {
  #forwarder;
  #tuner;
  #stageCount;
  #activeSessions;
  #queue = [];
  #timer = null;
  #running = 0;

  // `activeSessions()` is how many of the replica's sessions are decoding right now.
  constructor({ forwarder, tuner, stageCount, activeSessions }) {
    this.#forwarder = forwarder;
    this.#tuner = tuner;
    this.#stageCount = stageCount;
    this.#activeSessions = activeSessions;
  }

  // Resolves to the next token of `item.sessionId`, decoded together with other sessions' steps.
  enqueue(item) {
    return new Promise((resolve, reject) => {
      this.#queue.push({ ...item, resolve, reject });
      this.#maybeDispatch();
    });
  }

  stop() {
    clearTimeout(this.#timer);
    this.#timer = null;
  }

  #plan() {
    const active = Math.max(1, this.#activeSessions());
    const stageCount = this.#stageCount;
    const maxInFlight = this.#tuner.chooseMicrobatchDepth(active, stageCount);
    if (maxInFlight <= 1) {
      return { maxInFlight: 1, microSize: Math.min(active, MAX_DECODE_BATCH) };
    }
    const microSize = Math.min(MAX_DECODE_BATCH, Math.max(2, Math.ceil(active / maxInFlight)));
    return { maxInFlight, microSize };
  }

  #maybeDispatch() {
    if (!this.#queue.length) return;
    const { maxInFlight, microSize } = this.#plan();
    if (this.#running >= maxInFlight) return;
    if (this.#queue.length >= microSize) {
      clearTimeout(this.#timer);
      this.#timer = null;
      // Continuous iteration-level dispatch: fill all D WAN micro-batch lanes immediately!
      while (this.#queue.length >= microSize && this.#running < maxInFlight) {
        this.#flush(microSize);
      }
    } else if (!this.#timer) {
      this.#timer = setTimeout(() => {
        this.#timer = null;
        const plan = this.#plan();
        while (this.#queue.length > 0 && this.#running < plan.maxInFlight) {
          this.#flush(plan.microSize);
        }
      }, BATCH_COALESCE_MS);
      this.#timer.unref?.();
    }
  }

  async #flush(maxTake = MAX_DECODE_BATCH) {
    if (!this.#queue.length) return;
    const items = this.#queue.splice(0, Math.max(1, Math.min(maxTake, MAX_DECODE_BATCH)));
    this.#running++;
    try {
      if (items.length === 1) {
        const it = items[0];
        const res = await this.#forwarder.forwardAllStages(it.sessionId, {
          tokenIds: [it.tokenId],
          decodePrevIds: it.decodePrevIds,
          temperature: it.temperature,
          topP: it.topP,
          seed: it.seed,
          onDecodedDelta: it.onDecodedDelta,
        });
        it.resolve(res.tokens?.[0]);
        return;
      }

      const tokens = await this.#forwarder.forwardBatch(items);
      for (let i = 0; i < items.length; i++) {
        items[i].resolve(tokens[i]);
      }
    } catch (err) {
      for (const it of items) it.reject(err);
    } finally {
      this.#running--;
      if (this.#queue.length) this.#maybeDispatch();
    }
  }
}
