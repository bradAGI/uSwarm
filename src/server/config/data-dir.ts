// Where a node keeps its identity, settings, ledger and receipts unless told otherwise, and the
// one-time move of the directory it kept them in before µSwarm took its name.
import { existsSync, mkdirSync, renameSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join } from 'node:path';

export const defaultDataDir = (home = homedir()) => join(home, '.uswarm');

// Migration only: the default data directory under the earlier name, read by nothing but the move.
export const earlierDataDir = (home = homedir()) => join(home, '.sidecar');

// Moves the directory `from` to `to`, by one rename, so the identity key, the ledger, the
// receipts and the settings move together and the node comes up with the same peer id. Nothing
// moves when `from` does not exist or `to` already holds a node (an identity.json). A `to` that
// exists without one (a folder made before anything was kept in it) is set aside beside it, never
// deleted. Returns whether it moved.
export function moveDataDir(from: string, to: string): boolean {
  if (from === to || !existsSync(from) || existsSync(join(to, 'identity.json'))) return false;
  if (existsSync(to)) renameSync(to, `${to}.set-aside-${Date.now()}`);
  mkdirSync(dirname(to), { recursive: true });
  renameSync(from, to);
  return true;
}
