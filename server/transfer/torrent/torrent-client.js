// The one WebTorrent client a node runs (created on first use, or by `createClient` in tests),
// shared by the index sync, downloads, and seeds.
export class TorrentClient {
  #createClient;
  #isClosed;
  #client = null;
  #clientPromise = null;

  constructor({ createClient = null, isClosed }) {
    this.#createClient = createClient;
    this.#isClosed = isClosed;
  }

  // The client once created, else null.
  get current() {
    return this.#client;
  }

  async ensure() {
    if (this.#isClosed()) throw new Error('PirateFace manager is closed');
    if (this.#client) return this.#client;
    if (!this.#clientPromise) {
      this.#clientPromise = (async () => {
        if (this.#createClient) {
          this.#client = await this.#createClient();
        } else {
          const { default: WebTorrent } = await import('webtorrent');
          this.#client = new WebTorrent({
            dht: true,
            lsd: true,
            utp: false,
            webSeeds: true,
          });
          this.#client.on('error', err => {
            console.warn('[pirateface] BitTorrent client warning:', err?.message || err);
          });
        }
        return this.#client;
      })();
    }
    return this.#clientPromise;
  }

  async destroy() {
    if (this.#client) {
      const client = this.#client;
      this.#client = null;
      await new Promise(/** @param {(value?: void) => void} resolvePromise */ resolvePromise => {
        const timer = setTimeout(resolvePromise, 2000);
        client.destroy(() => {
          clearTimeout(timer);
          resolvePromise();
        });
      });
    }
  }
}
