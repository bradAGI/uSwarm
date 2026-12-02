import { listenAddressOf } from './settings.js';

// The listener of the keyed API (`createKeyServer` in server/http.js), on the address `api_listen`
// names, or on none. `create()` makes a fresh server for each address.
export class KeyListener {
  #create;
  #server = null;
  #address = '';
  #error = null;

  constructor(create) {
    this.#create = create;
  }

  // Listens on `address`, as `api_listen` holds it, instead of where it listened before; '' stops
  // it. Rejects with the system's error when the address cannot be had, and then listens nowhere.
  async listen(address) {
    if (address === this.#address && (this.#server || !address)) return;
    await this.close();
    this.#address = address;
    this.#error = null;
    if (!address) return;
    const { host, port } = listenAddressOf(address);
    const server = this.#create();
    try {
      await new Promise((resolve, reject) => server.once('error', reject).listen(port, host, resolve));
    } catch (e) {
      this.#error = e.message;
      throw e;
    }
    this.#server = server;
  }

  // Where the keyed API answers (`url`, null while it does not) and why it does not listen where it should (`error`).
  state() {
    if (!this.#server) return { url: null, error: this.#error };
    const { address, family, port } = this.#server.address();
    return { url: `http://${family === 'IPv6' ? `[${address}]` : address}:${port}`, error: null };
  }

  async close() {
    const server = this.#server;
    this.#server = null;
    if (!server) return;
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  }
}
