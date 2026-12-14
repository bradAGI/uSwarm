// BEP-33 scrape bloom filters: the 256-byte `BFsd` (seeders) and `BFpe` (leechers) filters a
// Mainline DHT node returns for `get_peers` with `scrape: 1`.

function popcount256(buf) {
  let c = 0;
  for (let i = 0; i < buf.length; i++) {
    let v = buf[i];
    v -= (v >> 1) & 0x55;
    v = (v & 0x33) + ((v >> 2) & 0x33);
    c += (v + (v >> 4)) & 0x0f;
  }
  return c;
}

export function mergeBloom256(target, src) {
  if (!src || src.length !== 256) return false;
  for (let i = 0; i < 256; i++) target[i] |= src[i];
  return true;
}

// BEP-33 bloom-filter cardinality estimator (m = 2048 bits, k = 2 hashes).
export function estimateBloom(buf) {
  if (!buf || buf.length !== 256) return 0;
  const m = 256 * 8;
  const setBits = popcount256(buf);
  if (setBits === 0) return 0;
  const zeroBits = Math.max(1, m - setBits);
  return Math.max(1, Math.round(Math.log(zeroBits / m) / (2 * Math.log(1 - 1 / m))));
}
