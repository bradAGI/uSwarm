// Downloads the llama.cpp build the tests run, as pinned in tests/engines/llama-cpp.json, for this
// machine into .test-engines/ (git-ignored): `npm run test:setup`. The release's asset must still
// carry the pinned SHA-256, and the download is checked against it before anything is unpacked.
// tests/support/test-engines.ts then puts its `llama-server` first on PATH for every test.
import { execFile as execFileCb } from 'node:child_process';
import { mkdir, readFile, rename, rm } from 'node:fs/promises';
import { join } from 'node:path';
import { promisify } from 'node:util';

import { downloadReleaseAsset, fetchRelease } from '../../src/server/system/release-download.ts';
import { TEST_ENGINE_DIR, TEST_LLAMA_SERVER } from '../support/test-engines.ts';

const execFile = promisify(execFileCb);
const pinned = JSON.parse(await readFile(new URL('llama-cpp.json', import.meta.url), 'utf8'));
const machine = `${process.platform}-${process.arch}`;
const build = pinned.builds[machine];

if (!build) {
  console.error(`llama.cpp ${pinned.tag} has no pinned build for ${machine}; install llama-server yourself to run the tests that need it.`);
  process.exit(1);
}
if (TEST_LLAMA_SERVER) {
  console.log(`llama.cpp ${pinned.tag} is already set up: ${TEST_LLAMA_SERVER}`);
  process.exit(0);
}

const releaseApi = `https://api.github.com/repos/${pinned.repository}/releases/tags/${pinned.tag}`;
const release = await fetchRelease(releaseApi);
const asset = (Array.isArray(release.assets) ? release.assets : []).find(a => a?.name === build.asset);
if (!asset) throw new Error(`${pinned.tag} no longer lists ${build.asset}`);
if (asset.digest !== `sha256:${build.sha256}`) {
  throw new Error(`${build.asset} on GitHub is not the pinned build (its digest is ${asset.digest}, not sha256:${build.sha256})`);
}

const staging = `${TEST_ENGINE_DIR}.partial`;
await rm(staging, { recursive: true, force: true });
await mkdir(staging, { recursive: true });
const archive = join(staging, build.asset);
console.error(`Downloading ${build.asset} (${(build.size / 1e6).toFixed(1)} MB) from ${pinned.repository} ${pinned.tag}...`);
await downloadReleaseAsset(asset, archive, { releaseApiUrl: releaseApi, maxBytes: build.size + 1024 });
// bsdtar unpacks a zip as well as a tarball: Windows' own (System32, not a GNU tar from Git that
// reads `C:` as a host name) and macOS's; Linux builds are tarballs.
const tar = process.platform === 'win32' ? join(process.env.SystemRoot ?? 'C:\\Windows', 'System32', 'tar.exe') : 'tar';
await execFile(tar, ['-xf', archive, '-C', staging]);
await rm(archive);
if (process.platform === 'darwin') await execFile('/usr/bin/xattr', ['-cr', staging]).catch(() => {});
await rm(TEST_ENGINE_DIR, { recursive: true, force: true });
await rename(staging, TEST_ENGINE_DIR);
console.log(`llama.cpp ${pinned.tag} set up in ${TEST_ENGINE_DIR}`);
