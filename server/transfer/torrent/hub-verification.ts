// Checking a model that arrived over BitTorrent against what Hugging Face says its repository
// holds. BitTorrent's own piece hashes only prove the files are the torrent's; whoever made the
// torrent (or the magnet index entry pointing at it) chose its content. When a download names a
// repository, every file is therefore checked against the hub's digests at the exact commit:
// the SHA-256 of a file kept in LFS, the git blob id of any other. A file the repository does not
// hold, or one that differs, stops the download before anything reaches `models_dir`.
// A pasted magnet that names no repository has nothing to be checked against beyond its pieces.

import { basename } from 'node:path';

import { listHfFileDigests } from '../../models/hf-download.ts';
import type { HfFileDigest, HfFileDigests } from '../../models/hf-download.ts';
import { gitBlobSha1File, sha256File } from '../file-safety.ts';

// The hub's digests for `repo` at `revision`, or an error saying the download cannot be verified.
export async function hubDigestsFor(repo, revision, { hubUrl, fileDigests = listHfFileDigests }) {
  try {
    return await fileDigests(repo, { revision, hubUrl });
  } catch (e) {
    throw new Error(`Cannot verify ${repo} at ${revision} against Hugging Face (${e?.message || e}), so it is not downloaded`);
  }
}

// A torrent file's path inside the repository: multi-file torrents put every file under a folder
// named after the torrent.
export function repoPathOf(torrentPath, torrentName) {
  const path = String(torrentPath || '').replace(/\\/g, '/');
  const root = `${String(torrentName || '').replace(/\\/g, '/')}/`;
  return root !== '/' && path.startsWith(root) ? path.slice(root.length) : path;
}

// The hub's entry for a torrent file: by its path in the repository, else by its name when exactly
// one file of the repository has that name.
function entryFor(repoPath: string, digests: HfFileDigests): HfFileDigest | null {
  const exact = digests.files.get(repoPath);
  if (exact) return exact;
  const name = basename(repoPath);
  const sameName = [...digests.files].filter(([path]) => basename(path) === name);
  return sameName.length === 1 ? sameName[0][1] : null;
}

// Checks every staged file against the hub's digests; throws on the first that is not the
// repository's. `stagedPathOf(file)` is where the file is on disk.
export async function verifyAgainstHub(files, { digests, repo, torrentName, stagedPathOf }) {
  const where = `${repo} at ${digests.commit.slice(0, 12)}`;
  for (const file of files) {
    const repoPath = repoPathOf(file.path, torrentName);
    const entry = entryFor(repoPath, digests);
    if (!entry) throw new Error(`${repoPath} is not a file of ${where}`);
    const full = stagedPathOf(file);
    if (entry.sha256) {
      const actual = await sha256File(full);
      if (actual !== entry.sha256) {
        throw new Error(`Checksum mismatch on ${repoPath} (expected ${entry.sha256.slice(0, 12)}…, got ${actual.slice(0, 12)}…)`);
      }
    } else if (entry.git_oid) {
      const actual = await gitBlobSha1File(full);
      if (actual !== entry.git_oid) {
        throw new Error(`Checksum mismatch on ${repoPath} (expected git blob ${entry.git_oid.slice(0, 12)}…, got ${actual.slice(0, 12)}…)`);
      }
    } else {
      throw new Error(`Hugging Face gives no digest for ${repoPath} in ${where}`);
    }
  }
}
