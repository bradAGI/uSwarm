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
    await writeFile(path, JSON.stringify(await exportKeyPair(keys)), { mode: OWNER_ONLY });
    return identityFrom(keys);
  }
  return identityFrom(await importKeyPair(stored));
}
