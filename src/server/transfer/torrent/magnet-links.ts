// Magnet links of the PirateFace magnet index: the index's own bootstrap magnet and UDP tracker,
// infohash normalization, and the strict parsing of pasted magnets and index shard lines.
import { isRepoId } from '../../models/hf-snapshot.ts';

export const INDEX_REPO = 'pirateface/magnet-index';
export const UDP_TRACKER_HOST = 'tracker.pirateface.co';
export const UDP_TRACKER_PORT = 6969;
export const UDP_TRACKER_URL = `udp://${UDP_TRACKER_HOST}:${UDP_TRACKER_PORT}/announce`;
// Pure BitTorrent bootstrap magnet for the weekly 139K-model magnet index (UDP tracker + Mainline DHT).
export const BOOTSTRAP_INDEX_MAGNET =
  'magnet:?xt=urn:btih:32326f2d578e4915df0b2e3efcc9ad57f6999917'
  + '&xt=urn:btmh:1220d8072590a58042d254583f7474f3053fa58a83de32de73ad793897fb4f94789f'
  + `&tr=${encodeURIComponent(UDP_TRACKER_URL)}`;

const WS_HOSTS = new Set(['pirateface.co']);
export const HEX_40 = /^[0-9a-f]{40}$/i;
const BASE32_32 = /^[A-Z2-7]{32}$/i;
const BTMH_HEX = /^1220[0-9a-f]{64}$/i;

function base32ToHex(b32) {
  const alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ234567';
  const clean = b32.toUpperCase();
  let bits = 0;
  let value = 0;
  const bytes = [];
  for (const ch of clean) {
    const idx = alphabet.indexOf(ch);
    if (idx === -1) return null;
    value = (value << 5) | idx;
    bits += 5;
    if (bits >= 8) {
      bytes.push((value >>> (bits - 8)) & 0xff);
      bits -= 8;
    }
  }
  return Buffer.from(bytes).toString('hex');
}

export function normalizeInfohash(raw) {
  if (typeof raw !== 'string') return null;
  const s = raw.trim();
  if (HEX_40.test(s)) return s.toLowerCase();
  if (BASE32_32.test(s)) return base32ToHex(s);
  return null;
}

// Parses any user-pasted `magnet:?xt=urn:btih:...` URI and extracts normalized infohash, display name, and trackers.
export function parseRawMagnet(uri) {
  if (typeof uri !== 'string') return null;
  const trimmed = uri.trim();
  if (!trimmed.toLowerCase().startsWith('magnet:?')) return null;
  let params;
  try {
    params = new URLSearchParams(trimmed.slice('magnet:?'.length));
  } catch {
    return null;
  }
  const xts = params.getAll('xt');
  let infohash = null;
  let btmh = null;
  for (const xt of xts) {
    const low = xt.toLowerCase();
    if (low.startsWith('urn:btih:')) {
      infohash = normalizeInfohash(xt.slice('urn:btih:'.length));
    } else if (low.startsWith('urn:btmh:')) {
      const digest = xt.slice('urn:btmh:'.length);
      if (BTMH_HEX.test(digest)) btmh = digest.toLowerCase();
    }
  }
  if (!infohash) return null;
  const dn = (params.get('dn') || '').trim();
  const trackers = params.getAll('tr').filter(tr => /^(?:udp|http|https):\/\//i.test(tr));
  const wsList = params.getAll('ws').filter(ws => /^https?:\/\//i.test(ws));
  return {
    infohash,
    btmh,
    name: dn || `magnet-${infohash.slice(0, 12)}`,
    trackers,
    wsList,
    magnet: trimmed,
  };
}

// Strictly parses one line of a PirateFace weekly magnet-index shard (`shards/YYYY-MM-DD.txt`).
// Mirrors PirateFace's own trust rules: accepts only a single `ws=` pointing to `pirateface.co/api/ws/<org>/<repo>[/<commit>]`
// and rebuilds a clean magnet with validated hashes, web-seed, and PirateFace trackers only.
export function parseMagnetLine(line, build = '') {
  if (typeof line !== 'string') return null;
  const trimmed = line.trim();
  if (!trimmed || !trimmed.startsWith('magnet:?')) return null;
  const parsed = parseRawMagnet(trimmed);
  if (!parsed || parsed.wsList.length !== 1) return null;

  let wsUrl;
  try {
    wsUrl = new URL(parsed.wsList[0]);
  } catch {
    return null;
  }
  if ((wsUrl.protocol !== 'https:' && wsUrl.protocol !== 'http:') || !WS_HOSTS.has(wsUrl.hostname.toLowerCase())) {
    return null;
  }
  const parts = wsUrl.pathname.split('/').filter(Boolean);
  if (parts.length < 4 || parts[0] !== 'api' || parts[1] !== 'ws') return null;
  const repo = `${parts[2]}/${parts[3]}`;
  if (!isRepoId(repo)) return null;
  const commit = parts.length > 4 && HEX_40.test(parts[4]) ? parts[4].toLowerCase() : null;

  // Emit a 100% BitTorrent P2P magnet (UDP tracker + Mainline DHT; direct Hugging Face HTTP web-seed attached at download).
  // Never calls back to pirateface.co HTTP API endpoints.
  const magnetParts = [`xt=urn:btih:${parsed.infohash}`];
  if (parsed.btmh) magnetParts.push(`xt=urn:btmh:${parsed.btmh}`);
  magnetParts.push(`tr=${encodeURIComponent(UDP_TRACKER_URL)}`);

  return {
    repo,
    commit,
    infohash: parsed.infohash,
    btmh: parsed.btmh,
    build,
    magnet: `magnet:?${magnetParts.join('&')}`,
  };
}

export function inferFormatFromRepo(repo) {
  const low = String(repo || '').toLowerCase();
  if (low.includes('gguf')) return 'gguf';
  if (low.startsWith('mlx-community/') || low.includes('-mlx')) return 'mlx';
  if (low.includes('lora')) return 'lora';
  return 'safetensors';
}
