// Binds the keyed API (`createKeyServer`) to the address `api_listen` names, and moves it when
// that setting changes.
import type { AddressInfo } from 'node:net';
import type { Server } from 'node:http';

import { listenAddressOf } from '../config/settings-store.ts';
import { log } from '../core/logger.ts';

// Where the keyed API answers (`url`, null while it does not) and why it does not listen where it should (`error`).
export interface KeyListenerState {
  url: string | null;
  error: string | null;
}

// The listener of the keyed API (`createKeyServer` in src/server/http/http-server.ts), on the address `api_listen`
// names, or on none. `create()` makes a fresh server for each address.
export class KeyListener {
  #create: () => Server;
  #server: Server | null = null;
  #address = '';
  #error: string | null = null;
  #turn: Promise<unknown> = Promise.resolve();

  constructor(create: () => Server) {
    this.#create = create;
  }

  #serialized<T>(work: () => Promise<T>): Promise<T> {
    const running = this.#turn.catch(() => {}).then(work);
    this.#turn = running.catch(() => {});
    return running;
  }

  // Listens on `address`, as `api_listen` holds it, instead of where it listened before; '' stops
  // it. Rejects with the system's error when the address cannot be had, and then listens nowhere.
  listen(address: string): Promise<void> {
    return this.#serialized(async () => {
      if (address === this.#address && (this.#server || !address)) return;
      await this.#closeNow();
      this.#address = address;
      this.#error = null;
      if (!address) return;
      const listening = listenAddressOf(address);
      // Settings refuse an address that is none before it gets here.
      if (!listening) throw new Error(`${address} is not an address to listen on`);
      const { host, port } = listening;
      const server = this.#create();
      try {
        await new Promise<void>((resolve, reject) => {
          const onError = (e: Error) => reject(e);
          server.once('error', onError);
          server.listen(port, host, () => {
            server.off('error', onError);
            resolve();
          });
        });
      } catch (e) {
        this.#error = (e as Error).message;
        throw e;
      }
      server.on('error', e => log.error('[api keys] listener error:', e));
      this.#server = server;
    });
  }

  state(): KeyListenerState {
    if (!this.#server) return { url: null, error: this.#error };
    const { address, family, port } = this.#server.address() as AddressInfo;
    return { url: `http://${family === 'IPv6' ? `[${address}]` : address}:${port}`, error: null };
  }

  close(): Promise<void> {
    return this.#serialized(() => this.#closeNow());
  }

  async #closeNow(): Promise<void> {
    const server = this.#server;
    this.#server = null;
    if (!server) return;
    server.closeAllConnections();
    await new Promise<void>(resolve => server.close(() => resolve()));
  }
}
