// Seeder and leecher counts from BitTorrent UDP trackers (BEP-15), many infohashes a packet,
// backing off when trackers are blocked so the DHT can answer instead.
import dgram from 'node:dgram';
import { lookup as dnsLookup } from 'node:dns/promises';

import { UDP_TRACKER_HOST, UDP_TRACKER_PORT } from './magnet-links.ts';

export const UDP_SCRAPE_BATCH_SIZE = 74; // BEP-15 spec max (16 + 74*20 = 1496 bytes < 1500 MTU)
const UDP_SCRAPE_TIMEOUT_MS = 2_500;
const UDP_CONN_TTL_MS = 50_000;
const UDP_BACKOFF_MS = 60_000;

// Standard BEP-15 BitTorrent UDP tracker batch scraper (up to 74 infohashes per UDP packet).
// Automatically detects DNS sinkholes (0.0.0.0 / loopback) or blocked UDP and backs off cleanly
// so TorrentIndex seamlessly falls back to trackerless BEP-33 Mainline DHT.
export class UdpTrackerScraper {
  #host;
  #port;
  #sock = null;
  #ip = null;
  #ipAt = 0;
  #connId = null;
  #connAt = 0;
  #backoffUntil = 0;
  #connecting = null;
  #pending = new Map(); // txId -> { resolve, reject, timer }
  #closed = false;

  constructor(host = UDP_TRACKER_HOST, port = UDP_TRACKER_PORT) {
    this.#host = host;
    this.#port = port;
  }

  available() {
    return !this.#closed && Date.now() >= this.#backoffUntil;
  }

  #ensureSocket() {
    if (this.#sock) return this.#sock;
    const sock = dgram.createSocket('udp4');
    sock.on('message', msg => {
      if (!Buffer.isBuffer(msg) || msg.length < 8) return;
      const txId = msg.readUInt32BE(4);
      const entry = this.#pending.get(txId);
      if (!entry) return;
      clearTimeout(entry.timer);
      this.#pending.delete(txId);
      entry.resolve(msg);
    });
    sock.on('error', () => {
      this.#markFailed();
    });
    sock.unref?.();
    this.#sock = sock;
    return sock;
  }

  #markFailed() {
    this.#connId = null;
    this.#connAt = 0;
    this.#backoffUntil = Date.now() + UDP_BACKOFF_MS;
  }

  #sendRecv(buf: Buffer, txId: number, timeoutMs = UDP_SCRAPE_TIMEOUT_MS): Promise<Buffer> {
    return new Promise((resolvePromise, reject) => {
      if (this.#closed) return reject(new Error('UDP scraper closed'));
      const sock = this.#ensureSocket();
      const timer = setTimeout(() => {
        this.#pending.delete(txId);
        reject(new Error('UDP tracker timeout'));
      }, timeoutMs);
      timer.unref?.();
      this.#pending.set(txId, { resolve: resolvePromise, reject, timer });
      sock.send(buf, this.#port, this.#ip, err => {
        if (err) {
          clearTimeout(timer);
          this.#pending.delete(txId);
          reject(err);
        }
      });
    });
  }

  async #resolveIp() {
    if (this.#ip && Date.now() - this.#ipAt < 10 * 60 * 1000) return this.#ip;
    const res = await dnsLookup(this.#host, { family: 4 });
    const ip = res?.address;
    if (!ip || ip === '0.0.0.0' || ip.startsWith('127.')) {
      throw new Error(`Tracker DNS sinkholed (${ip || 'none'})`);
    }
    this.#ip = ip;
    this.#ipAt = Date.now();
    return ip;
  }

  async #ensureConnected() {
    if (this.#connId && Date.now() - this.#connAt < UDP_CONN_TTL_MS) return this.#connId;
    if (!this.#connecting) {
      this.#connecting = (async () => {
        await this.#resolveIp();
        const txId = (Math.random() * 0xffffffff) >>> 0;
        const req = Buffer.alloc(16);
        req.writeUInt32BE(0x00000417, 0);
        req.writeUInt32BE(0x27101980, 4);
        req.writeUInt32BE(0, 8); // connect
        req.writeUInt32BE(txId, 12);
        const res = await this.#sendRecv(req, txId);
        if (res.length < 16 || res.readUInt32BE(0) !== 0) {
          throw new Error('Invalid BEP-15 connect reply');
        }
        this.#connId = Buffer.from(res.subarray(8, 16));
        this.#connAt = Date.now();
        return this.#connId;
      })().finally(() => {
        this.#connecting = null;
      });
    }
    return this.#connecting;
  }

  async scrapeBatch(hashes) {
    const out = new Map();
    if (!this.available() || !Array.isArray(hashes) || hashes.length === 0) return out;
    const batch = hashes.slice(0, UDP_SCRAPE_BATCH_SIZE);
    try {
      const connId = await this.#ensureConnected();
      const txId = (Math.random() * 0xffffffff) >>> 0;
      const req = Buffer.alloc(16 + batch.length * 20);
      connId.copy(req, 0);
      req.writeUInt32BE(2, 8); // BEP-15 scrape
      req.writeUInt32BE(txId, 12);
      for (let i = 0; i < batch.length; i++) {
        Buffer.from(batch[i], 'hex').copy(req, 16 + i * 20);
      }
      const res = await this.#sendRecv(req, txId);
      if (res.length < 8 || res.readUInt32BE(0) !== 2) {
        throw new Error('Invalid BEP-15 scrape reply');
      }
      const count = Math.min(batch.length, Math.floor((res.length - 8) / 12));
      for (let i = 0; i < count; i++) {
        const seeders = res.readUInt32BE(8 + i * 12);
        const completed = res.readUInt32BE(8 + i * 12 + 4);
        const leechers = res.readUInt32BE(8 + i * 12 + 8);
        out.set(batch[i], { seeders, leechers, completed });
      }
      return out;
    } catch {
      this.#markFailed();
      return out;
    }
  }

  close() {
    this.#closed = true;
    for (const entry of this.#pending.values()) {
      clearTimeout(entry.timer);
      entry.reject(new Error('UDP scraper closed'));
    }
    this.#pending.clear();
    if (this.#sock) {
      try { this.#sock.close(); } catch {}
      this.#sock = null;
    }
  }
}
