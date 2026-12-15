// What some tests need beyond Node.js and `npm ci`, each checked once per test process. A test
// that needs a piece this machine lacks is skipped with the reason `absent()` gives, never
// failed, so a contributor can tell their own breakage from the machine's; where the piece is
// there the test runs as it always did. `npm run test:doctor` prints the same table
// (scripts/test-doctor.ts), and docs/21-development.md says how to install each piece.
import { spawnSync } from 'node:child_process';
import { constants, existsSync, statSync } from 'node:fs';
import { access, mkdtemp, rm, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { delimiter, join } from 'node:path';

// A llama.cpp build `npm run test:setup` downloaded counts as installed: this puts it first on PATH.
import './test-engines.ts';

const SEE = 'see docs/21-development.md';

interface Requirement {
  // What the piece is, for the doctor's table.
  what: string;
  // Which tests run only with it.
  unlocks: string;
  // How to get it.
  install: string;
  // Resolves to what was found (a path, a version, true), or null when the piece is missing.
  check: () => Promise<string | true | null>;
}

// The path of a program on PATH, or null. On Windows a program is a file whose name ends in one
// of PATHEXT's extensions; elsewhere, a file this user may run.
export async function programOnPath(name: string, env = process.env): Promise<string | null> {
  const windows = process.platform === 'win32';
  const extensions = windows ? (env.PATHEXT ?? '.COM;.EXE;.BAT;.CMD').split(';').filter(Boolean) : [''];
  for (const directory of (env.PATH ?? env.Path ?? '').split(delimiter).filter(Boolean)) {
    for (const extension of extensions) {
      const path = join(directory, name + extension.toLowerCase());
      try {
        if (!statSync(path).isFile()) continue;
        if (!windows) await access(path, constants.X_OK);
        return path;
      } catch {
        // Not there, or not this user's to run.
      }
    }
  }
  return null;
}

// Python 3 with numpy (workers/pipeline/wire.py imports it), resolved to its real `sys.executable`
// (not a mise/pyenv/asdf shim, which breaks when a test clears PATH). Windows' `python3` in WindowsApps is a Store stub.
async function python3() {
  for (const name of process.platform === 'win32' ? ['python', 'python3'] : ['python3', 'python']) {
    const path = await programOnPath(name);
    if (!path || /WindowsApps/i.test(path)) continue;
    const said = spawnSync(path, ['-c', 'import sys, numpy; print(sys.executable if sys.version_info[0] == 3 else "")'], { encoding: 'utf8', timeout: 10_000 });
    const resolved = said.stdout?.trim();
    if (resolved) return resolved;
  }
  return null;
}

async function loads(load: () => Promise<unknown>) {
  try {
    await load();
    return true as const;
  } catch {
    return null;
  }
}

async function makesSymlinks() {
  const dir = await mkdtemp(join(tmpdir(), 'sidecar-requirement-'));
  try {
    await writeFile(join(dir, 'target'), '');
    await symlink(join(dir, 'target'), join(dir, 'link'));
    return true as const;
  } catch {
    return null;
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

const LLAMA_CPP = '`npm run test:setup` (downloads the pinned llama.cpp build into .test-engines/), or llama.cpp\'s programs on PATH: `brew install llama.cpp`, a release from github.com/ggml-org/llama.cpp, or a build of it';

export const REQUIREMENTS: Record<string, Requirement> = {
  'llama-server': {
    what: 'llama.cpp\'s inference server',
    unlocks: 'tests of what is particular to llama-server (its /metrics, real tokens, routers, relative paths, split files, aliases of one file); the others run against tests/support/engines/gguf-engine.ts without it',
    install: LLAMA_CPP,
    check: () => programOnPath('llama-server'),
  },
  'llama-gguf-split': {
    what: 'llama.cpp\'s GGUF splitter',
    unlocks: 'tests of split models (sha256-parts, shards)',
    install: LLAMA_CPP,
    check: () => programOnPath('llama-gguf-split'),
  },
  'llama-quantize': {
    what: 'llama.cpp\'s quantizer',
    unlocks: 'tests of quantized copies and listings of several copies',
    install: LLAMA_CPP,
    check: () => programOnPath('llama-quantize'),
  },
  'llama-gguf': {
    what: 'llama.cpp\'s GGUF reader',
    unlocks: 'the test that checks the mixture-of-experts GGUF the helpers write against llama.cpp\'s own reader',
    install: LLAMA_CPP,
    check: () => programOnPath('llama-gguf'),
  },
  python: {
    what: 'Python 3 with numpy',
    unlocks: 'the pipeline\'s Python transport test (workers/pipeline)',
    install: 'python.org, or your package manager\'s python3; then `python3 -m pip install numpy`',
    check: python3,
  },
  hardhat: {
    what: 'Hardhat\'s EDR native module (installed by npm ci where it has a build for this platform and Node.js)',
    unlocks: 'payment tests on a local chain (tests/server/payments/payments.test.ts, paid.test.ts)',
    install: 'npm ci on a platform @nomicfoundation/edr has a build for; reinstall if npm skipped its optional dependency',
    check: () => loads(() => import('@nomicfoundation/edr')),
  },
  'better-sqlite3': {
    what: 'better-sqlite3 built for this Node.js',
    unlocks: 'nothing more: without it the tests\' Nostr relay keeps its events in tests/support/memory-event-repository.ts',
    install: 'npm ci with a Node.js better-sqlite3 has a prebuilt binary for, or a C++ toolchain',
    check: () => loads(async () => {
      const { default: Database } = await import('better-sqlite3');
      new Database(':memory:').close();
    }),
  },
  chromium: {
    what: 'Playwright\'s Chromium',
    unlocks: 'tests that open the page in a headless browser (tests/desktop/updates.test.ts)',
    install: 'npx playwright install chromium',
    check: () => loads(async () => {
      const { chromium } = await import('playwright');
      if (!existsSync(chromium.executablePath())) throw new Error('not installed');
    }),
  },
  symlinks: {
    what: 'symbolic links this user may create',
    unlocks: 'tests of links out of a folder and of the Hugging Face cache\'s links',
    install: 'on Windows, turn on Developer Mode (Settings, System, For developers), or run as an administrator',
    check: makesSymlinks,
  },
  posix: {
    what: 'a POSIX system: file permissions, signals a process can catch, scripts run as programs, /usr/bin/tar',
    unlocks: 'tests of file modes, of a node process stopped gracefully, and of programs written as scripts',
    install: 'macOS or Linux',
    check: async () => (process.platform === 'win32' ? null : true),
  },
};

const found = new Map<string, Promise<string | true | null>>();

// What was found of a requirement (a path, or true), or null when it is missing.
export function requirement(name: string): Promise<string | true | null> {
  if (!REQUIREMENTS[name]) throw new Error(`no requirement named ${name}`);
  if (!found.has(name)) found.set(name, REQUIREMENTS[name].check());
  return found.get(name);
}

// A test's `skip`: false when every piece named is here, else the reason it is skipped.
export async function absent(...names: string[]): Promise<string | false> {
  const absent = [];
  for (const name of names) if (await requirement(name) === null) absent.push(name);
  if (!absent.length) return false;
  const setup = absent.some(name => name.startsWith('llama-')) ? 'run npm run test:setup; ' : '';
  return `needs ${absent.join(' and ')} (${setup}${SEE})`;
}
