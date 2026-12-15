// Puts the llama.cpp build `npm run test:setup` downloaded (tests/engines/llama-cpp.json, into
// .test-engines/) first on PATH, so the tests and every node and child they start find its
// `llama-server` without one being installed on the machine. With nothing downloaded, PATH is left
// as it is and an installed `llama-server` is used, if there is one.
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { delimiter, dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = fileURLToPath(new URL('../..', import.meta.url));
const PINNED = JSON.parse(readFileSync(join(ROOT, 'tests/engines/llama-cpp.json'), 'utf8'));

// Where `npm run test:setup` unpacks the pinned build.
export const TEST_ENGINE_DIR = join(ROOT, '.test-engines', `llama.cpp-${PINNED.tag}`);
const BINARY = process.platform === 'win32' ? 'llama-server.exe' : 'llama-server';

function findBinary(dir: string, depth = 0): string | null {
  let entries;
  try {
    entries = readdirSync(dir, { withFileTypes: true });
  } catch {
    return null;
  }
  const here = entries.find(entry => entry.name === BINARY && !entry.isDirectory());
  if (here) return join(dir, here.name);
  if (depth >= 3) return null;
  for (const entry of entries) {
    if (!entry.isDirectory()) continue;
    const found = findBinary(join(dir, entry.name), depth + 1);
    if (found) return found;
  }
  return null;
}

// The downloaded `llama-server`, or null when `npm run test:setup` has not been run.
export const TEST_LLAMA_SERVER = (() => {
  const found = findBinary(TEST_ENGINE_DIR);
  return found && statSync(found).isFile() ? found : null;
})();

if (TEST_LLAMA_SERVER) {
  const bin = dirname(TEST_LLAMA_SERVER);
  const path = process.env.PATH ?? process.env.Path ?? '';
  if (!path.split(delimiter).includes(bin)) {
    process.env.PATH = `${bin}${delimiter}${path}`;
    if (process.platform === 'win32') process.env.Path = process.env.PATH;
  }
}
