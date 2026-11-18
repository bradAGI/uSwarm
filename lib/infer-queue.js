export const PRIORITY = { LOCAL: 0, UNCHOKED: 1, CHOKED: 2 };

// A wllama context cannot interleave completions, so every inference job
// (local chat, API bridge, peer requests) is serialized through one queue.
export class InferenceQueue {
  #pending = [];
  #busy = false;
  #sequence = 0;

  run(priority, task) {
    return new Promise((resolve, reject) => {
      this.#pending.push({ priority, sequence: this.#sequence++, task, resolve, reject });
      this.#drain();
    });
  }

  #drain() {
    if (this.#busy || !this.#pending.length) return;
    this.#pending.sort((a, b) => a.priority - b.priority || a.sequence - b.sequence);
    const job = this.#pending.shift();
    this.#busy = true;
    Promise.resolve()
      .then(job.task)
      .then(job.resolve, job.reject)
      .finally(() => {
        this.#busy = false;
        this.#drain();
      });
  }
}
