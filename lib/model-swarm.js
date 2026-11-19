// Shares model files between peers: one single-file torrent per model, on the
// same trackers as the discovery beacon. Browser only.
import { BlobChunkStore, WorkerChunkStore } from './chunk-stores.js';
import { modelPieceLength } from './model-torrent.js';

export class ModelSwarm {
  #client;
  #trackers;
  #sharing = new Set();

  // `trackers` is a function so a settings change applies to the next torrent.
  constructor(client, trackers) {
    this.#client = client;
    this.#trackers = trackers;
  }

  isSharing(torrentId) {
    return this.#sharing.has(torrentId);
  }

  #track(torrent, resolve, reject) {
    torrent.once('error', reject);
    torrent.once('close', () => this.#sharing.delete(torrent.infoHash));
    return () => {
      this.#sharing.add(torrent.infoHash);
      resolve(torrent);
    };
  }

  // Shares a file for the first time, which hashes all of it. Keep the
  // resolved torrent's `torrentFile` and use share() from then on.
  create(file, name) {
    return new Promise((resolve, reject) => {
      const pieceLength = modelPieceLength(file.size);
      const torrent = this.#client.seed(file, {
        name,
        pieceLength,
        announce: this.#trackers(),
        preloadedStore: new BlobChunkStore(pieceLength, { blob: file }),
      });
      torrent.once('seed', this.#track(torrent, resolve, reject));
    });
  }

  // Shares a file whose torrent metadata is already known.
  share(file, torrentFile) {
    return new Promise((resolve, reject) => {
      const torrent = this.#client.add(torrentFile, {
        announce: this.#trackers(),
        store: BlobChunkStore,
        storeOpts: { blob: file },
        skipVerify: true,
      });
      torrent.once('ready', this.#track(torrent, resolve, reject));
    });
  }

  // Downloads a torrent into the OPFS file at `path` (directory names, then the
  // file name). Resolves to the torrent's metadata once every piece is verified.
  download({ torrentId, path, length, resume, onProgress }) {
    return new Promise((resolve, reject) => {
      const torrent = this.#client.add(torrentId, {
        announce: this.#trackers(),
        store: WorkerChunkStore,
        storeOpts: { filePath: path, expectedLength: length, resume },
      });
      // What the torrent closing means, unless something more specific happens first.
      let failure = new Error('The download was stopped');
      let finished = false;
      torrent.once('error', e => { failure = e; });
      torrent.once('close', () => finished || reject(failure));
      torrent.once('metadata', () => {
        if (torrent.files.length === 1 && torrent.length === length) return;
        failure = new Error('The torrent does not match the model that was announced');
        torrent.destroy();
      });
      torrent.on('download', () => onProgress(torrent.progress));
      torrent.once('done', () => {
        finished = true;
        const { torrentFile } = torrent;
        // The store is closed, and the file flushed to disk, by the time destroy calls back.
        torrent.destroy(() => resolve(torrentFile));
      });
    });
  }

  async stop(torrentId) {
    const torrent = await this.#client.get(torrentId);
    if (torrent) await new Promise(resolve => this.#client.remove(torrent, resolve));
  }
}
