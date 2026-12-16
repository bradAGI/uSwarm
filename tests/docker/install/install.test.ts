// The installer, run for real: in disposable Linux containers, and on a Mac inside a scratch
// home directory. Needs Docker and the network (npm, and the container images on first use).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFile, spawn } from 'node:child_process';
import { chmod, mkdtemp } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';

const exec = promisify(execFile);
const ROOT = fileURLToPath(new URL('../../..', import.meta.url));
const TIMEOUT_MS = 900_000;
// Debian and Ubuntu, with systemd and git added by tests/docker/install/Dockerfile.
const DEBIAN = 'uswarm-install-test:debian';
const UBUNTU = 'uswarm-install-test:ubuntu';
// Another family: musl instead of glibc, BusyBox account tools, no systemd.
const ALPINE = 'node:22-alpine';
// The unprivileged account each image comes with.
const USERS = { [DEBIAN]: 'node', [UBUNTU]: 'ubuntu', [ALPINE]: 'node' };
const SHELLCHECK = 'koalaman/shellcheck:stable';
// The tree is mounted read-only: the installer may write nowhere in it.
const MOUNT = ['-v', `${ROOT}:/src:ro`];
const CHECK = ['node', '/src/tests/docker/install/check.ts'];
// The last release whose installer installed under the earlier name: the migration tests install
// it first, from a tarball of its tag that `git archive` makes here and the containers read.
const PREVIOUS_TAG = 'v3.2.0';
let previous = { mount: [], env: {} };

const docker = (...args) => exec('docker', args, { maxBuffer: 64 * 1024 * 1024 });

// Runs a check and fails with its whole output, which is where the reason is.
async function passes(run) {
  try {
    await run();
  } catch (e) {
    if (e.stdout === undefined) throw e;
    assert.fail(`${e.message}\n${e.stdout}\n${e.stderr}`);
  }
}

test.before(async () => {
  const dir = await mkdtemp(join(tmpdir(), 'uswarm-previous-'));
  // Read by the unprivileged user of each container too.
  await chmod(dir, 0o755);
  await exec('git', ['-C', ROOT, 'archive', '--format=tar.gz', `--prefix=previous-${PREVIOUS_TAG}/`, '-o', join(dir, 'release.tar.gz'), PREVIOUS_TAG]);
  await chmod(join(dir, 'release.tar.gz'), 0o644);
  previous = { mount: ['-v', `${dir}:/previous:ro`, '-e', 'PREVIOUS_RELEASE=/previous/release.tar.gz'], env: { PREVIOUS_RELEASE: join(dir, 'release.tar.gz') } };
  await Promise.all([[DEBIAN, 'debian'], [UBUNTU, 'ubuntu']].map(([tag, target]) =>
    docker('build', '-q', '--target', target, '-t', tag, join(ROOT, 'tests/docker/install'))));
}, { timeout: TIMEOUT_MS });

test('the installer is clean POSIX shell', { timeout: TIMEOUT_MS }, () =>
  passes(() => docker('run', '--rm', ...MOUNT, SHELLCHECK, '--shell=sh', '/src/scripts/install.sh')));

for (const [image, source] of [[DEBIAN, 'dir'], [DEBIAN, 'git'], [UBUNTU, 'git'], [ALPINE, 'tarball']]) {
  test(`a machine-wide install from a ${source} on ${image} runs, upgrades and is removed whole`, { timeout: TIMEOUT_MS }, () =>
    passes(() => docker('run', '--rm', ...MOUNT, image, ...CHECK, 'system', source)));
}

for (const image of [DEBIAN, UBUNTU, ALPINE]) {
  test(`a per-user install on ${image} runs and is removed whole`, { timeout: TIMEOUT_MS }, () =>
    passes(() => docker('run', '--rm', '--user', USERS[image], ...MOUNT, image, ...CHECK, 'user')));
}

for (const image of [DEBIAN, UBUNTU]) {
  test(`a machine-wide install under the earlier name on ${image} is moved to uswarm, data included, and keeps its identity`, { timeout: TIMEOUT_MS }, () =>
    passes(() => docker('run', '--rm', ...MOUNT, ...previous.mount, image, ...CHECK, 'migrate', 'system')));
  test(`a per-user install under the earlier name on ${image} is moved to uswarm, data included, and keeps its identity`, { timeout: TIMEOUT_MS }, () =>
    passes(() => docker('run', '--rm', '--user', USERS[image], ...MOUNT, ...previous.mount, image, ...CHECK, 'migrate', 'user')));
}

// Boots systemd in a container and runs check.ts with `args` inside it.
async function underSystemd(t, image, ...args) {
  const { stdout } = await docker('run', '-d', '-t', '--privileged', '--cgroupns=private', '--tmpfs', '/run', '--tmpfs', '/run/lock', '--tmpfs', '/tmp',
    ...MOUNT, ...previous.mount, image, '/lib/systemd/systemd', '--show-status=true');
  const container = stdout.trim();
  t.after(() => docker('rm', '-f', container));
  // systemd reports each step of its start on the console, which is the container's log.
  const log = spawn('docker', ['logs', '-f', container], { stdio: ['ignore', 'pipe', 'inherit'] });
  for await (const line of createInterface({ input: log.stdout })) {
    if (line.includes('multi-user.target')) break;
  }
  log.kill();
  await passes(() => docker('exec', container, ...CHECK, ...args));
}

for (const image of [DEBIAN, UBUNTU]) {
  test(`under a running systemd on ${image} the service starts as its own user, inside its sandbox`, { timeout: TIMEOUT_MS }, t =>
    underSystemd(t, image, 'booted'));
  test(`under a running systemd on ${image} a running service of the earlier name is replaced by uswarm, as the same node, with its data moved`, { timeout: TIMEOUT_MS }, t =>
    underSystemd(t, image, 'migrate', 'booted'));
}

// XDG variables of the real session would lead the installer out of the scratch home.
const { XDG_DATA_HOME, XDG_CONFIG_HOME, ...macEnv } = process.env;
const onMac = { timeout: TIMEOUT_MS, skip: process.platform !== 'darwin' && 'macOS only' };

test('a per-user install on macOS runs from a scratch home and is removed whole', onMac, async () => {
  const home = await mkdtemp(join(tmpdir(), 'uswarm-home-'));
  await passes(() => exec('node', [join(ROOT, 'tests/docker/install/check.ts'), 'user'], { env: { ...macEnv, HOME: home } }));
});

test('a per-user install under the earlier name on macOS is moved to uswarm, data included, and keeps its identity', onMac, async () => {
  const home = await mkdtemp(join(tmpdir(), 'uswarm-home-'));
  await passes(() => exec('node', [join(ROOT, 'tests/docker/install/check.ts'), 'migrate', 'user'], { env: { ...macEnv, ...previous.env, HOME: home } }));
});
