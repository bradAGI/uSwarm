// A remote stage reached over a secondary iroh QUIC binary stream.

import { OP_ERROR, OP_FORWARD, OP_FORWARD_BATCH, PIPELINE_MAGIC, readIrohFrame, writeIrohChunked, writeIrohFrame } from '../pipeline-wire.ts';
import type { PipelineFrame } from '../pipeline-wire.ts';

// Wraps a remote stage reachable over a secondary iroh QUIC binary stream with the exact same
// `.request(op, meta, payload)` interface as a local `SocketFrameClient`.
export class RemoteStageClient {
  #stream;
  #queue = Promise.resolve();
  #closed = false;
  #closeError = null;
  #onClosed = [];

  constructor(stream) {
    this.#stream = stream;
  }

  get closed() {
    return this.#closed;
  }

  #raceClosed<T>(promise: Promise<T>, timeoutMs = 0): Promise<T> {
    if (this.#closed) return Promise.reject(this.#closeError || new Error('Remote stage stream is closed'));
    return new Promise<T>((resolve, reject) => {
      let settled = false;
      let timer = null;
      const done = (fn, val) => {
        if (settled) return;
        settled = true;
        if (timer) clearTimeout(timer);
        const idx = this.#onClosed.indexOf(onClose);
        if (idx >= 0) this.#onClosed.splice(idx, 1);
        fn(val);
      };
      const onClose = err => done(reject, err || new Error('Remote stage stream is closed'));
      this.#onClosed.push(onClose);
      if (timeoutMs > 0) {
        timer = setTimeout(() => done(reject, new Error(`Remote stage timed out after ${Math.round(timeoutMs / 1000)}s`)), timeoutMs);
        timer.unref?.();
      }
      Promise.resolve(promise).then(v => done(resolve, v), e => done(reject, e));
    });
  }

  async init({ timeoutMs = 0 } = {}) {
    await this.#raceClosed(writeIrohChunked(this.#stream.send, PIPELINE_MAGIC), timeoutMs);
  }

  request(op, meta = {}, payload = null, { timeoutMs = (op === OP_FORWARD || op === OP_FORWARD_BATCH ? 90_000 : 0) } = {}): Promise<PipelineFrame> {
    const run = this.#queue.then(async () => {
      if (this.#closed) throw (this.#closeError || new Error('Remote stage stream is closed'));
      try {
        await this.#raceClosed(writeIrohFrame(this.#stream.send, op, meta, payload), timeoutMs);
        const reply = await this.#raceClosed(readIrohFrame(this.#stream.recv), timeoutMs);
        if (reply.op === OP_ERROR) {
          throw new Error(reply.meta?.error || 'Remote pipeline stage error');
        }
        return reply;
      } catch (err) {
        if (timeoutMs > 0 && /timed out/i.test(err?.message || '')) {
          this.close(err.message);
        }
        throw err;
      }
    });
    this.#queue = run.then(() => {}, () => {});
    return run;
  }

  close(reason = 'Remote stage stream is closed') {
    if (this.#closed) return;
    this.#closed = true;
    this.#closeError = new Error(reason);
    for (const fn of this.#onClosed.splice(0)) fn(this.#closeError);
    this.#stream.send.reset?.(0n)?.catch?.(() => {});
    this.#stream.send.finish().catch(() => {});
    this.#stream.recv.stop(0n).catch(() => {});
  }
}
