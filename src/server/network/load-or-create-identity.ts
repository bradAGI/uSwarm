// The node's identity, the P-256 key pair its peer id is derived from, kept in a file only the
// owner can read.
import { readFile, writeFile } from 'node:fs/promises';

import { exportKeyPair, generateKeyPair, identityFrom, importKeyPair } from '../../shared/protocol/identity.ts';

const OWNER_ONLY = 0o600;

// The node's identity: its key pair, its public key as base64 and the peer id derived from it.
export type Identity = Awaited<ReturnType<typeof identityFrom>>;

const isErrorCode = (e: unknown, code: string): boolean => (e as NodeJS.ErrnoException)?.code === code;

// The node's key pair lives in a file only its owner can read; losing it means a new peer id.
export async function loadOrCreateIdentity(path: string): Promise<Identity> {
  let stored: unknown;
  try {
    stored = JSON.parse(await readFile(path, 'utf8'));
  } catch (e) {
    if (!isErrorCode(e, 'ENOENT')) throw e;
    const keys = await generateKeyPair({ extractable: true });
    const serialized = JSON.stringify(await exportKeyPair(keys));
    try {
      await writeFile(path, serialized, { flag: 'wx', mode: OWNER_ONLY, flush: true });
      return identityFrom(keys);
    } catch (writeErr) {
      if (!isErrorCode(writeErr, 'EEXIST')) throw writeErr;
      stored = JSON.parse(await readFile(path, 'utf8'));
    }
  }
  return identityFrom(await importKeyPair(stored));
}
