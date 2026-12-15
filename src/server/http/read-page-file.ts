// The files the page loads, as the browser takes them. The page's own code and the src/shared/ modules
// it imports are TypeScript; there is no build step, so a .ts file is sent with its types
// stripped (Node's `stripTypeScriptTypes`, which replaces each annotation with spaces, so line
// and column numbers in the browser's errors are the file's own). Every other file is sent as it is.

import { readFile } from 'node:fs/promises';
import { stripTypeScriptTypes } from 'node:module';

export async function readPageFile(path: string): Promise<string | Buffer> {
  if (!path.endsWith('.ts')) return readFile(path);
  return stripTypeScriptTypes(await readFile(path, 'utf8'), { mode: 'strip' });
}
