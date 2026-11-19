// How a model file becomes a torrent. Every peer applies the same rule, so the
// same file under the same name lands in the same swarm whoever shares it first.
const MIN_PIECE_BYTES = 256 * 1024;
const MAX_PIECE_BYTES = 4 * 1024 * 1024;
const TARGET_PIECES = 2048;

// A power of two that keeps the piece count near the target; the ceiling bounds
// the memory a browser holds per piece in flight.
export function modelPieceLength(sizeBytes) {
  const wanted = 2 ** Math.ceil(Math.log2(Math.max(1, sizeBytes / TARGET_PIECES)));
  return Math.min(MAX_PIECE_BYTES, Math.max(MIN_PIECE_BYTES, wanted));
}

// Peers can announce different torrents for one model (the same file under
// another name); the one most peers seed is the best swarm to join.
export function mostSharedTorrent(torrentIds) {
  const counts = new Map();
  for (const id of torrentIds) {
    if (id) counts.set(id, (counts.get(id) ?? 0) + 1);
  }
  return [...counts].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))[0]?.[0] ?? null;
}
