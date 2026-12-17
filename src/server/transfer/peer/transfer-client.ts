// The asker's side of a model transfer: asking peers for a manifest it can trust and for single
// pieces, each request on its own secondary QUIC stream.
import { TransferError } from '../transfer-error.ts';
import { isValidDirManifest, isValidFileManifest, isValidPartsManifest } from './transfer-manifests.ts';
import { MAX_MANIFEST_BYTES, STREAM_TIMEOUT_MS, readReply, withTimeout, writeFrame } from './transfer-protocol.ts';

// Asks each peer not yet known to be bad, in turn, for the manifest of `modelId` until one
// sends a manifest `isValid` accepts. A peer that sends an invalid one is marked bad.
async function fetchManifest({ modelId, getPeers, badPeers, signal, isValid, invalid, none }) {
  let lastError = null;
  for (const peer of getPeers()) {
    if (signal.aborted) throw new TransferError(499, 'Download canceled');
    if (badPeers.has(peer.remotePeerId)) continue;
    let stream = null;
    try {
      stream = await withTimeout(peer.link.openStream(), STREAM_TIMEOUT_MS, signal, 'open stream');
      await writeFrame(stream.send, JSON.stringify({ op: 'manifest', model_id: modelId }), signal);
      await stream.send.finish().catch(() => {});
      const body = await readReply(stream.recv, MAX_MANIFEST_BYTES, signal);
      const manifest = JSON.parse(body.toString('utf8'));
      if (!isValid(manifest)) {
        badPeers.add(peer.remotePeerId);
        throw new Error(invalid);
      }
      return manifest;
    } catch (e) {
      lastError = e;
      if (signal.aborted) throw e;
    } finally {
      stream?.recv.stop(0n).catch(() => {});
    }
  }
  throw lastError ?? new Error(none);
}

export function fetchFileManifest(modelId, expectedSha256, expectedFileBytes, getPeers, badPeers, signal) {
  return fetchManifest({
    modelId,
    getPeers,
    badPeers,
    signal,
    isValid: manifest => isValidFileManifest(manifest, expectedSha256, expectedFileBytes),
    invalid: 'Peer sent an invalid file manifest',
    none: 'No peer provided a valid file manifest',
  });
}

function manifestMatchesHfDigests(manifest, expectedHfDigests) {
  if (!expectedHfDigests) return true;
  if (!Array.isArray(manifest.files) || manifest.files.length === 0) return false;
  for (const entry of manifest.files) {
    const listed = expectedHfDigests.get(entry.name);
    if (!listed) return false;
    if (listed.size !== null && entry.size !== listed.size) return false;
    if (listed.sha256) {
      if (entry.sha256 !== listed.sha256) return false;
    } else if (!listed.git_oid) {
      return false;
    }
  }
  return true;
}

export function fetchDirManifest(modelId, expectedRevision, getPeers, badPeers, signal, expectedHfDigests = null) {
  return fetchManifest({
    modelId,
    getPeers,
    badPeers,
    signal,
    isValid: manifest => isValidDirManifest(manifest, expectedRevision) && manifestMatchesHfDigests(manifest, expectedHfDigests),
    invalid: 'Peer sent an invalid snapshot manifest',
    none: 'No peer provided a valid snapshot manifest',
  });
}

export function fetchPartsManifest(modelId, expectedPartsSha, getPeers, badPeers, signal) {
  return fetchManifest({
    modelId,
    getPeers,
    badPeers,
    signal,
    isValid: manifest => isValidPartsManifest(manifest, expectedPartsSha),
    invalid: 'Peer sent an invalid multi-part manifest',
    none: 'No peer provided a valid multi-part manifest',
  });
}

export async function fetchPiece(peer, request, expectedSize, signal) {
  let stream = null;
  try {
    stream = await withTimeout(peer.link.openStream(), STREAM_TIMEOUT_MS, signal, 'open stream');
    await writeFrame(stream.send, JSON.stringify(request), signal);
    await stream.send.finish().catch(() => {});
    const data = await readReply(stream.recv, expectedSize, signal);
    if (data.length !== expectedSize) throw new Error(`Expected ${expectedSize} bytes, got ${data.length}`);
    return data;
  } finally {
    stream?.recv.stop(0n).catch(() => {});
  }
}
