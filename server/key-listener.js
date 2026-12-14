import { listenAddressOf } from './settings.js';

// The listener of the keyed API (`createKeyServer` in server/http.js), on the address `api_listen`
// names, or on none. `create()` makes a fresh server for each address.
export class KeyListener {
  #create;
  #server = null;
  #address = '';
  #error = null;
  #turn = Promise.resolve();

  constructor(create) {
    this.#create = create;
  }

  #serialized(work) {
    const running = this.#turn.catch(() => {}).then(work);
    this.#turn = running.catch(() => {});
    return running;
  }

  // Listens on `address`, as `api_listen` holds it, instead of where it listened before; '' stops
  // it. Rejects with the system's error when the address cannot be had, and then listens nowhere.
  listen(address) {
    return this.#serialized(async () => {
      if (address === this.#address && (this.#server || !address)) return;
      await this.#closeNow();
      this.#address = address;
      this.#error = null;
      if (!address) return;
      const { host, port } = listenAddressOf(address);
      const server = this.#create();
      try {
        await new Promise(/** @param {(value?: void) => void} resolve */ (resolve, reject) => {
          const onError = e => reject(e);
          server.once('error', onError);
          server.listen(port, host, () => {
            server.off('error', onError);
            resolve();
          });
        });
      } catch (e) {
        this.#error = e.message;
        throw e;
      }
      server.on('error', e => console.error('[api keys] listener error:', e));
      this.#server = server;
    });
  }

  // Where the keyed API answers (`url`, null while it does not) and why it does not listen where it should (`error`).
  state() {
    if (!this.#server) return { url: null, error: this.#error };
    const { address, family, port } = this.#server.address();
    return { url: `http://${family === 'IPv6' ? `[${address}]` : address}:${port}`, error: null };
  }

  close() {
    return this.#serialized(() => this.#closeNow());
  }

  async #closeNow() {
    const server = this.#server;
    this.#server = null;
    if (!server) return;
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  }
}
