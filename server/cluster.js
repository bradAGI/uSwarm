// One large model across the owner's own machines on a local network, with llama.cpp's RPC
// backend. Never across strangers' machines: only peers the owner paired as their own may ask
// this machine to lend its memory, or be asked. Pairing, the cluster messages and the state
// the page shows are here; the helper's side is server/cluster-lending.js, the main
// machine's server/cluster-engine.js.
import { randomInt, randomUUID, timingSafeEqual } from 'node:crypto';
import { EventEmitter } from 'node:events';
import { homedir, networkInterfaces } from 'node:os';

import { ClusterEngine } from './cluster-engine.js';
import { Lending } from './cluster-lending.js';
import { ClusterError } from './cluster-programs.js';

export { ClusterError };

// Crockford's base 32: no I, L, O or U, so a code read off one screen is typed right on another.
const PAIRING_ALPHABET = '0123456789ABCDEFGHJKMNPQRSTVWXYZ';
const PAIRING_GROUPS = 2;
const PAIRING_GROUP_LENGTH = 4;
const PAIRING_TTL_MS = 5 * 60_000;
// Wrong codes a pairing window takes before it closes. With 40 bits a code, a guesser's chance is nil.
export const MAX_PAIRING_ATTEMPTS = 5;
// A helper starts rpc-server before it answers, which takes a few seconds.
const REPLY_TIMEOUT_MS = 60_000;
const NOT_OWN = 'This machine helps only machines its owner paired with it';

const typed = code => code.toUpperCase().replace(/[\s-]/g, '');

// The code one machine shows for the owner to type on another. While it is shown, the first
// peer to send it becomes one of the owner's machines.
export class Pairing {
  #now;
  #open = null; // { code, expires_at, attempts }

  constructor({ now = Date.now } = {}) {
    this.#now = now;
  }

  // Shows a new code in place of any other, and returns it as { code, expires_at }.
  open() {
    const groups = Array.from({ length: PAIRING_GROUPS }, () =>
      Array.from({ length: PAIRING_GROUP_LENGTH }, () => PAIRING_ALPHABET[randomInt(PAIRING_ALPHABET.length)]).join(''));
    this.#open = { code: groups.join('-'), expires_at: this.#now() + PAIRING_TTL_MS, attempts: 0 };
    return this.state();
  }

  // The code being shown, or null.
  state() {
    if (this.#open && this.#now() >= this.#open.expires_at) this.#open = null;
    return this.#open && { code: this.#open.code, expires_at: this.#open.expires_at };
  }

  // Whether `code` is the one shown. A match closes the window, and so do too many misses.
  accept(code) {
    if (!this.state()) return false;
    const [given, shown] = [Buffer.from(typed(code)), Buffer.from(typed(this.#open.code))];
    if (given.length === shown.length && timingSafeEqual(given, shown)) {
      this.#open = null;
      return true;
    }
    if (++this.#open.attempts >= MAX_PAIRING_ATTEMPTS) this.#open = null;
    return false;
  }
}

// The addresses of this machine's network interfaces, for the owner to choose the one a helper listens on.
function interfaces() {
  return Object.entries(networkInterfaces()).flatMap(([name, addresses]) =>
    addresses.map(({ address, internal }) => ({ name, address, internal })));
}

// Emits `changed` when what the page shows changes, and `engines` when the cluster engine
// appears or goes, for the node to list its engines again.
export class Cluster extends EventEmitter {
  #settings;
  #network;
  #pairing = new Pairing();
  #pairingTimer = null;
  #lending;
  #engine;
  #pending = new Map(); // request id -> { peerId, resolve, reject, timer }

  // `where` is { platform, env, homeDir }, for finding and running llama.cpp's programs.
  constructor({ settings, network, where = { platform: process.platform, env: process.env, homeDir: homedir() } }) {
    super();
    this.#settings = settings;
    this.#network = network;
    const changed = () => this.emit('changed');
    this.#lending = new Lending({ settings, where, onChange: changed });
    let url = null;
    this.#engine = new ClusterEngine({
      settings,
      where,
      ask: (peerId, body) => this.#ask(peerId, body),
      onChange: () => {
        if (this.#engine.url !== url) {
          url = this.#engine.url;
          this.emit('engines');
        }
        changed();
      },
    });
    network.handle('cluster', (peerId, message) => this.#answer(peerId, message));
    network.handle('cluster_reply', (peerId, message) => this.#replied(peerId, message));
    network.on('gone', peerId => this.#gone(peerId));
  }

  state() {
    const connected = new Map(this.#network.peers().map(peer => [peer.peer_id, peer.nickname]));
    return {
      interfaces: interfaces(),
      machines: this.#settings.get('own_machines').map(peerId => ({ peer_id: peerId, connected: connected.has(peerId), nickname: connected.get(peerId) ?? '' })),
      pairing: this.#pairing.state(),
      helping: this.#lending.state(),
      engine: this.#engine.state(),
    };
  }

  // The base URLs of the engines the cluster runs here, for the node to list beside its own.
  engineUrls() {
    return this.#engine.url ? [this.#engine.url] : [];
  }

  // What the page shows of the cluster engine at `url`: the helpers it spreads its model across. Null for any other engine.
  engineAt(url) {
    return url === this.#engine.url ? { helpers: this.#engine.state().helpers } : null;
  }

  openPairing() {
    const opened = this.#pairing.open();
    clearTimeout(this.#pairingTimer);
    // The page is told when the code it shows has expired.
    this.#pairingTimer = setTimeout(() => this.emit('changed'), opened.expires_at - Date.now()).unref();
    this.emit('changed');
  }

  // Sends `code`, as read off another machine, to that machine; once it takes the code, each is one of the other's own machines.
  async pair(peerId, code) {
    const reply = await this.#ask(peerId, { action: 'pair', code });
    if (reply.error) throw new ClusterError(403, reply.error);
    await this.#addOwnMachine(peerId);
  }

  startEngine() {
    return this.#engine.start();
  }

  stopEngine() {
    return this.#engine.stop();
  }

  async settingsChanged() {
    await this.#lending.settingsChanged();
  }

  async stop() {
    clearTimeout(this.#pairingTimer);
    await this.#engine.stop();
    await this.#lending.stop();
  }

  async #addOwnMachine(peerId) {
    const own = this.#settings.get('own_machines');
    if (!own.includes(peerId)) await this.#settings.update({ own_machines: [...own, peerId] });
    this.emit('changed');
  }

  #ask(peerId, body) {
    const request_id = randomUUID();
    return new Promise((resolve, reject) => {
      if (!this.#network.sendTo(peerId, { type: 'cluster', request_id, ...body })) {
        return reject(new ClusterError(409, `Machine ${peerId.slice(0, 8)} is not connected`));
      }
      const timer = setTimeout(() => this.#settle(request_id, new ClusterError(504, `Machine ${peerId.slice(0, 8)} did not answer`)), REPLY_TIMEOUT_MS);
      this.#pending.set(request_id, { peerId, resolve, reject, timer });
    });
  }

  #settle(requestId, outcome) {
    const pending = this.#pending.get(requestId);
    if (!pending) return;
    this.#pending.delete(requestId);
    clearTimeout(pending.timer);
    if (outcome instanceof Error) pending.reject(outcome);
    else pending.resolve(outcome);
  }

  #replied(peerId, { request_id, ...reply }) {
    // Only the peer that was asked can answer.
    if (this.#pending.get(request_id)?.peerId === peerId) this.#settle(request_id, reply);
  }

  async #answer(peerId, { request_id, action, code, token }) {
    const reply = body => this.#network.sendTo(peerId, { type: 'cluster_reply', request_id, ...body });
    const done = { address: null, memory: null };
    try {
      if (action === 'pair') {
        if (!this.#pairing.accept(code)) return reply({ error: 'That code is not the one shown, or it has expired' });
        await this.#addOwnMachine(peerId);
        return reply(done);
      }
      if (!this.#settings.get('own_machines').includes(peerId)) return reply({ error: NOT_OWN });
      if (action === 'start') return reply(await this.#lending.start(peerId, token));
      await this.#lending.stop(peerId);
      return reply(done);
    } catch (e) {
      if (!(e instanceof ClusterError)) throw e;
      return reply({ error: e.message });
    } finally {
      this.emit('changed');
    }
  }

  #gone(peerId) {
    for (const [requestId, pending] of this.#pending) {
      if (pending.peerId === peerId) this.#settle(requestId, new ClusterError(409, `Machine ${peerId.slice(0, 8)} disconnected`));
    }
    // Whatever either side was doing for the other cannot go on without the other.
    Promise.all([this.#lending.stop(peerId), this.#engine.helperGone(peerId)])
      .catch(e => console.error('[cluster] could not stop after a machine left:', e));
  }
}
