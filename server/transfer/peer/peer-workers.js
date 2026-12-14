// Fetching pieces from several peers at once: at most MAX_WORKERS_PER_PEER pieces in flight
// per peer and MAX_TOTAL_WORKERS in all, the least loaded peer first, a failed piece put back
// at the head of the queue, and a peer banned after three failures in a row.
import { TransferError } from '../transfer-error.js';

const MAX_WORKERS_PER_PEER = 2;
const MAX_TOTAL_WORKERS = 6;
const PROGRESS_EMIT_MS = 150;

// Calls `worker(peer, item)` for every item of `pending` until none is left, the download is
// aborted, or no peer is left to ask.
export async function runPeerWorkers({ record, pending, getPeers, badPeers, signal, worker }) {
  let lastError = null;
  const peerLoad = new Map();
  const peerFailures = new Map();

  const pickPeer = () => {
    const candidates = getPeers().filter(p => !badPeers.has(p.remotePeerId) && (peerLoad.get(p.remotePeerId) ?? 0) < MAX_WORKERS_PER_PEER);
    if (!candidates.length) return null;
    candidates.sort((a, b) => (peerLoad.get(a.remotePeerId) ?? 0) - (peerLoad.get(b.remotePeerId) ?? 0));
    return candidates[0];
  };

  const activeWorkers = new Set();
  const schedule = () => {
    while (activeWorkers.size < MAX_TOTAL_WORKERS && pending.length > 0 && !signal.aborted) {
      const peer = pickPeer();
      if (!peer) break;
      const item = pending.shift();
      const pid = peer.remotePeerId;
      peerLoad.set(pid, (peerLoad.get(pid) ?? 0) + 1);
      record.activePeers = new Set([...peerLoad.entries()].filter(([, n]) => n > 0).map(([id]) => id)).size;
      const work = (async () => {
        try {
          await worker(peer, item);
          peerFailures.delete(pid);
        } catch (e) {
          if (signal.aborted) return;
          lastError = e;
          const fails = (peerFailures.get(pid) ?? 0) + 1;
          peerFailures.set(pid, fails);
          if (fails >= 3) badPeers.add(pid);
          pending.unshift(item);
        } finally {
          peerLoad.set(pid, Math.max(0, (peerLoad.get(pid) ?? 1) - 1));
          record.activePeers = new Set([...peerLoad.entries()].filter(([, n]) => n > 0).map(([id]) => id)).size;
          activeWorkers.delete(work);
        }
      })();
      activeWorkers.add(work);
    }
  };

  while ((pending.length > 0 || activeWorkers.size > 0) && !signal.aborted) {
    schedule();
    if (!activeWorkers.size) {
      throw lastError ?? new Error('All peers stopped serving this model');
    }
    await Promise.race(activeWorkers);
  }
  if (signal.aborted) throw new TransferError(499, 'Download canceled');
}

// Returns a function to call with each delta of bytes received: it keeps `record.bytesPerSecond`
// over a rolling window and calls `emitChanged` at most every PROGRESS_EMIT_MS.
export function progressTracker(record, emitChanged) {
  let lastEmit = 0;
  let bytesWindow = 0;
  let windowStart = performance.now();
  return deltaBytes => {
    bytesWindow += deltaBytes;
    const now = performance.now();
    if (now - lastEmit < PROGRESS_EMIT_MS) return;
    const elapsedSec = Math.max(0.05, (now - windowStart) / 1000);
    record.bytesPerSecond = Math.round(bytesWindow / elapsedSec);
    if (now - windowStart > 2000) {
      bytesWindow = 0;
      windowStart = now;
    }
    lastEmit = now;
    emitChanged();
  };
}
