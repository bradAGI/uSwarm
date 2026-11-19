// Chunk stores (the interface WebTorrent reads and writes pieces through) that
// keep a model's bytes in the one OPFS file the app loads it from, so sharing a
// model never costs a second copy of it. Browser only.

const noop = () => {};
const settle = (promise, cb = noop) => promise.then(value => cb(null, value), cb);

function byteRange(store, index, opts) {
  const start = index * store.chunkLength + (opts?.offset ?? 0);
  const length = opts?.length ?? store.chunkLength - (opts?.offset ?? 0);
  return { start, length };
}

// Serves pieces of a complete file.
export class BlobChunkStore {
  #blob;

  constructor(chunkLength, { blob }) {
    this.chunkLength = chunkLength;
    this.#blob = blob;
  }

  get(index, opts, cb) {
    if (typeof opts === 'function') return this.get(index, null, opts);
    const { start, length } = byteRange(this, index, opts);
    return settle(this.#blob.slice(start, start + length).arrayBuffer().then(bytes => new Uint8Array(bytes)), cb);
  }

  put(index, buf, cb = noop) {
    cb(new Error('A complete model file is read-only'));
  }

  close(cb = noop) {
    cb(null);
  }

  destroy(cb = noop) {
    cb(null);
  }
}

// Writes a download straight into its final file through a worker.
export class WorkerChunkStore {
  #worker = new Worker(new URL('./model-file-worker.js', import.meta.url));
  #calls = new Map();
  #nextCall = 0;
  #opened;
  #stored = new Set();
  #resume;

  // `filePath` is OPFS directory names, then the file name (WebTorrent passes its own `path`).
  // `resume` says the file may already hold pieces from an earlier session.
  constructor(chunkLength, { length, filePath, expectedLength, resume }) {
    this.chunkLength = chunkLength;
    this.#resume = resume;
    this.#worker.onmessage = ({ data: { id, result, error } }) => {
      const call = this.#calls.get(id);
      this.#calls.delete(id);
      if (error) call.reject(new Error(error));
      else call.resolve(result);
    };
    this.#worker.onerror = e => {
      for (const call of this.#calls.values()) call.reject(new Error(e.message));
      this.#calls.clear();
    };
    // A peer could announce a small model and seed a huge torrent under its id.
    this.#opened = length === expectedLength
      ? this.#call('open', { path: filePath, length })
      : Promise.reject(new Error(`The torrent holds ${length} bytes, but the model was announced as ${expectedLength}`));
    // Every operation below awaits #opened and reports its failure; this only
    // keeps the browser from flagging the rejection before the first operation.
    this.#opened.catch(noop);
  }

  #call(operation, args) {
    return new Promise((resolve, reject) => {
      const id = this.#nextCall++;
      this.#calls.set(id, { resolve, reject });
      this.#worker.postMessage({ id, operation, ...args });
    });
  }

  put(index, buf, cb) {
    const stored = this.#opened
      .then(() => this.#call('write', { position: index * this.chunkLength, data: buf }))
      .then(() => { this.#stored.add(index); });
    return settle(stored, cb);
  }

  get(index, opts, cb) {
    if (typeof opts === 'function') return this.get(index, null, opts);
    // A new file is all zeros: answering without reading spares WebTorrent's
    // startup check from hashing gigabytes of nothing.
    if (!this.#resume && !this.#stored.has(index)) return settle(Promise.reject(new Error('Piece not stored yet')), cb);
    const { start, length } = byteRange(this, index, opts);
    return settle(this.#opened.then(() => this.#call('read', { position: start, length })), cb);
  }

  close(cb) {
    const closed = this.#opened
      .then(() => this.#call('close'), () => undefined)
      .then(() => this.#worker.terminate());
    return settle(closed, cb);
  }

  destroy(cb) {
    return this.close(cb);
  }
}
