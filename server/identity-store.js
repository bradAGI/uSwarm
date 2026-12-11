import { readFile, writeFile } from 'node:fs/promises';

import { exportKeyPair, generateKeyPair, identityFrom, importKeyPair } from '../lib/identity.js';

const OWNER_ONLY = 0o600;

// The node's key pair lives in a file only its owner can read; losing it means a new peer id.
export async function loadOrCreateIdentity(path) {
  let stored;
  try {
    stored = JSON.parse(await readFile(path, 'utf8'));
  } catch (e) {
    if (e.code !== 'ENOENT') throw e;
    const keys = await generateKeyPair({ extractable: true });
    const serialized = JSON.stringify(await exportKeyPair(keys));
    try {
      await writeFile(path, serialized, { flag: 'wx', mode: OWNER_ONLY, flush: true });
      return identityFrom(keys);
    } catch (writeErr) {
      if (writeErr.code !== 'EEXIST') throw writeErr;
      stored = JSON.parse(await readFile(path, 'utf8'));
    }
  }
  return identityFrom(await importKeyPair(stored));
}
