// Checks on what a peer asks a helper to download: only Hugging Face (or a local test server), and
// only into the snapshot folder of a valid repository and revision.

import { resolve } from 'node:path';

import { ClusterError } from '../../cluster/cluster-programs.ts';
import { validateRevision } from '../../models/hf-download.js';
import { isRepoId } from '../../models/hf-snapshot.js';

export function validateRemoteShardOrigin(origin, { allowLocalTestOrigin = false } = {}) {
  if (!origin) return undefined;
  let parsed;
  try {
    parsed = new URL(String(origin));
  } catch {
    throw new ClusterError(400, 'Invalid shard_origin URL');
  }
  if (parsed.protocol === 'https:' && parsed.hostname === 'huggingface.co' && !parsed.port) {
    return 'https://huggingface.co';
  }
  if (allowLocalTestOrigin && parsed.protocol === 'http:' && (parsed.hostname === '127.0.0.1' || parsed.hostname === 'localhost')) {
    return parsed.origin;
  }
  throw new ClusterError(403, `Untrusted shard_origin refused: ${parsed.origin}`);
}

export function validateRemoteShardPath(targetBase, repo, revision) {
  const cleanRepo = String(repo || '').trim();
  if (!isRepoId(cleanRepo)) throw new ClusterError(400, 'Invalid repository id in remote pipeline request');
  const cleanRev = validateRevision(revision || 'main');
  const safeSlug = cleanRepo.replace('/', '--');
  const resolvedBase = resolve(targetBase);
  const targetDir = resolve(resolvedBase, `models--${safeSlug}`, 'snapshots', cleanRev);
  if (!targetDir.startsWith(`${resolvedBase}/`) && !targetDir.startsWith(`${resolvedBase}\\`)) {
    throw new ClusterError(403, 'Path traversal refused in remote pipeline request');
  }
  return { cleanRepo, cleanRev, targetDir };
}
