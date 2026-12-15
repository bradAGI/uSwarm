// Runs the real installer on the machine it is started on and checks what it leaves behind.
// It installs for whoever runs it, so it is only ever started inside a disposable container
// or with HOME pointing at a scratch directory: see install.test.ts.
//
//   node check.ts system <dir|tarball|git>   as root: a machine-wide install from that kind of source
//   node check.ts user                       as anyone else: an install in $HOME
//   node check.ts booted                     as root under a running systemd: the service itself
import assert from 'node:assert/strict';
import { execFileSync, spawn } from 'node:child_process';
import { once } from 'node:events';
import { appendFileSync, cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:net';
import type { AddressInfo } from 'node:net';
import { homedir, networkInterfaces, tmpdir, userInfo } from 'node:os';
import { join } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';

const ROOT = fileURLToPath(new URL('../../..', import.meta.url));
const INSTALLER = join(ROOT, 'scripts/install.sh');
// The tree a release holds, as far as the installer reads it.
const RELEASE_FILES = ['package.json', 'package-lock.json', 'public', 'lib', 'server', 'scripts'];
const ON_MAC = process.platform === 'darwin';
const HAS_SYSTEMD = !ON_MAC && existsSync('/usr/bin/systemctl');
const TAG = 'v0.0.0-test';
const ABSENT_COMMIT = '0'.repeat(40);

const run = (command, args, options = {}) => execFileSync(command, args, { encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'], ...options });
// npm keeps its download cache in the home directory. That is npm's, not the installer's,
// so it is kept out of the places this script compares.
const INSTALL_ENV = { ...process.env, npm_config_cache: mkdtempSync(join(tmpdir(), 'sidecar-npm-cache-')) };
const install = (...args) => run('sh', [INSTALLER, ...args], { env: INSTALL_ENV, stdio: ['ignore', 'inherit', 'inherit'] });
const exists = path => existsSync(path);
const mode = path => statSync(path).mode & 0o777;
const idOf = (flag, user) => Number(run('id', [flag, user]).trim());

// Every path under `roots`, to compare the machine before an install with the machine after its removal.
function listing(roots) {
  const walk = dir => readdirSync(dir, { withFileTypes: true }).flatMap(entry => {
    const path = join(dir, entry.name);
    return entry.isDirectory() ? [path, ...walk(path)] : [path];
  });
  return roots.filter(exists).flatMap(walk).sort();
}

async function freePort() {
  const server = createServer().listen(0, '127.0.0.1');
  await once(server, 'listening');
  const { port } = server.address() as AddressInfo;
  server.close();
  return port;
}

// A copy of the release files alone, as a tagged release would hold them.
function releaseTree() {
  const tree = join(mkdtempSync(join(tmpdir(), 'sidecar-release-')), 'sidecar-release');
  mkdirSync(tree);
  for (const file of RELEASE_FILES) cpSync(join(ROOT, file), join(tree, file), { recursive: true });
  return tree;
}

function releaseTarball() {
  const tree = releaseTree();
  const tarball = `${tree}.tar.gz`;
  run('tar', ['-czf', tarball, '-C', join(tree, '..'), 'sidecar-release']);
  return tarball;
}

// A repository holding one tagged release. Resolves the commit the tag names.
function releaseRepository() {
  const tree = releaseTree();
  const git = (...args) => run('git', ['-C', tree, '-c', 'user.name=test', '-c', 'user.email=test@example.com', ...args]);
  git('init', '-q');
  git('add', '.');
  git('commit', '-q', '-m', 'release');
  git('tag', '-a', TAG, '-m', TAG);
  return { url: `file://${tree}`, commit: git('rev-parse', 'HEAD').trim() };
}

// Starts the installed launcher as `identity` ({ uid, gid } or {}) and resolves once the node says it is ready.
async function startLauncher(launcher, identity) {
  const child = spawn(launcher, [], { ...identity, stdio: ['ignore', 'pipe', 'inherit'] });
  const lines = createInterface({ input: child.stdout });
  for await (const line of lines) {
    if (!line.includes('"ready"')) continue;
    lines.on('line', () => {});
    return { child, ready: JSON.parse(line) };
  }
  throw new Error(`${launcher} exited before the node was ready`);
}

async function stop(child) {
  child.kill();
  await once(child, 'exit');
}

const getJson = async url => (await fetch(url)).json();

// The installer leaves the node on loopback: were it listening on every interface, the
// same port on another of this machine's addresses would be taken.
async function assertLoopbackOnly(port) {
  const outside = Object.values(networkInterfaces()).flat().find(address => address.family === 'IPv4' && !address.internal);
  if (!outside) return;
  const server = createServer().listen(port, outside.address);
  await once(server, 'listening');
  server.close();
}

// The node the launcher starts serves its page and API on the configured port, from the given data directory.
async function assertNodeRuns({ launcher, configFile, dataDir, identity }) {
  const port = await freePort();
  const shared = ['first-model', 'second-model'];
  // A nickname with a space must reach the node as one name.
  const nickname = 'rack 7';
  const options = `SIDECAR_PORT="${port}"\nSIDECAR_NOSTR_RELAYS=""\nSIDECAR_IROH_RELAYS=""\nSIDECAR_SHARE="${shared.join(' ')}"\nSIDECAR_NICKNAME="${nickname}"\n`;
  appendFileSync(configFile, options);
  const { child, ready } = await startLauncher(launcher, identity);
  try {
    assert.equal(ready.url, `http://localhost:${port}`);
    const state = await getJson(`${ready.url}/api/state`);
    assert.equal(state.peer_id, ready.peer_id);
    assert.deepEqual([state.settings.nostr_relays, state.settings.iroh_relays], [[], []]);
    assert.deepEqual(state.settings.shared_models.toSorted(), shared);
    assert.equal(state.settings.nickname, nickname);
    for (const path of ['/', '/icon.svg', '/shared/ui/html.ts', '/shared/protocol/sse.ts']) assert.equal((await fetch(ready.url + path)).status, 200, path);
    await assertLoopbackOnly(port);
  } finally {
    await stop(child);
  }
  assert.ok(exists(join(dataDir, 'identity.json')));
  return options;
}

const SOURCES = {
  dir: () => ['--source', ROOT],
  tarball: () => ['--source', releaseTarball()],
  git() {
    const { url, commit } = releaseRepository();
    // A commit the repository does not hold must stop the install before it writes anything.
    assert.throws(() => run('sh', [INSTALLER, '--repo', url, '--ref', ABSENT_COMMIT], { env: INSTALL_ENV, stdio: 'ignore' }));
    assert.ok(!exists('/opt/sidecar') && !exists('/usr/local/bin/sidecar'));
    // A full commit id is accepted only when it is the commit that arrives.
    install('--repo', url, '--ref', commit);
    return ['--repo', url, '--version', TAG];
  },
};

async function checkSystemInstall(sourceKind) {
  const paths = {
    prefix: '/opt/sidecar', launcher: '/usr/local/bin/sidecar', configFile: '/etc/sidecar/sidecar.env',
    dataDir: '/var/lib/sidecar', unit: '/etc/systemd/system/sidecar.service',
  };
  const roots = ['/opt', '/usr/local', '/etc', '/var/lib', '/home'];
  // Account tools keep a backup of each file they edit (passwd-, group-, ...); those are theirs.
  const ownFiles = () => listing(roots).filter(path => !path.endsWith('-'));
  const accounts = () => ['/etc/passwd', '/etc/group'].map(file => readFileSync(file, 'utf8'));
  const before = { files: ownFiles(), accounts: accounts() };

  const source = SOURCES[sourceKind]();
  install(...source);

  const user = { uid: idOf('-u', 'sidecar'), gid: idOf('-g', 'sidecar') };
  const config = statSync(paths.configFile);
  assert.deepEqual([config.uid, config.gid, mode(paths.configFile)], [0, user.gid, 0o640]);
  const data = statSync(paths.dataDir);
  assert.deepEqual([data.uid, data.gid, mode(paths.dataDir)], [user.uid, user.gid, 0o700]);
  // The entry point is src/server/cli.ts, or in an earlier release src/server/cli.ts, src/server/cli.js or src/server/node.js.
  const entry = ['app/src/server/cli.ts', 'app/server/cli.ts', 'app/server/cli.js', 'app/server/node.js'].map(file => join(paths.prefix, file)).find(exists);
  assert.ok(entry, 'the installed app has an entry point');
  assert.equal(statSync(entry).uid, 0);
  assert.ok(!exists(join(paths.prefix, 'app/tests')) && !exists(join(paths.prefix, 'app/desktop')) && !exists(join(paths.prefix, 'app/src/desktop')));
  assert.equal(exists(paths.unit), HAS_SYSTEMD);
  if (HAS_SYSTEMD) run('systemd-analyze', ['verify', paths.unit]);

  const options = await assertNodeRuns({ ...paths, identity: user });

  // A second run upgrades in place: same account, and the owner's options are left alone.
  const edited = readFileSync(paths.configFile, 'utf8');
  assert.ok(edited.endsWith(options));
  install(...source);
  assert.equal(readFileSync(paths.configFile, 'utf8'), edited);
  assert.equal(idOf('-u', 'sidecar'), user.uid);
  const identity = readFileSync(join(paths.dataDir, 'identity.json'), 'utf8');

  install('--uninstall');
  assert.deepEqual(ownFiles().filter(path => !before.files.includes(path)), listing([paths.dataDir]).concat(paths.dataDir).sort());
  assert.deepEqual(accounts(), before.accounts);
  assert.equal(readFileSync(join(paths.dataDir, 'identity.json'), 'utf8'), identity);

  install('--uninstall', '--purge');
  assert.deepEqual(ownFiles(), before.files);
}

async function checkUserInstall() {
  const home = homedir();
  const paths = {
    prefix: join(home, '.local/share/sidecar'), launcher: join(home, '.local/bin/sidecar'),
    configFile: join(home, '.config/sidecar/sidecar.env'), dataDir: join(home, '.sidecar'),
    service: ON_MAC ? join(home, 'Library/LaunchAgents/app.sidecar.node.plist') : join(home, '.config/systemd/user/sidecar.service'),
  };
  // Directories the installer may create on the way to its own files, and shares with other programs.
  const shared = ['.local', '.local/bin', '.local/share', '.config', '.config/systemd', '.config/systemd/user', 'Library', 'Library/LaunchAgents', 'Library/Logs']
    .map(dir => join(home, dir));
  const ownFiles = () => listing([home]).filter(path => !shared.includes(path));
  const before = ownFiles();

  // The service is written and checked, never registered with the session that runs this.
  install('--source', ROOT, '--no-start');

  assert.equal(mode(paths.configFile), 0o600);
  assert.equal(exists(paths.service), ON_MAC || HAS_SYSTEMD);
  if (ON_MAC) {
    run('plutil', ['-lint', paths.service]);
    const agent = JSON.parse(run('plutil', ['-convert', 'json', '-o', '-', paths.service]));
    assert.deepEqual(agent.ProgramArguments, [paths.launcher]);
  } else if (HAS_SYSTEMD) {
    // No session is running here; the check only needs a runtime directory to exist.
    const env = { ...process.env, XDG_RUNTIME_DIR: mkdtempSync(join(tmpdir(), 'sidecar-runtime-')) };
    run('systemd-analyze', ['--user', 'verify', paths.service], { env });
  }

  await assertNodeRuns({ ...paths, identity: {} });
  const edited = readFileSync(paths.configFile, 'utf8');
  install('--source', ROOT, '--no-start');
  assert.equal(readFileSync(paths.configFile, 'utf8'), edited);

  install('--uninstall');
  assert.deepEqual(ownFiles().filter(path => !before.includes(path)), listing([paths.dataDir]).concat(paths.dataDir).sort());
  install('--uninstall', '--purge');
  assert.deepEqual(ownFiles(), before);
}

// Where the journal ends now, to read on from later.
const journalCursor = () => run('journalctl', ['-n', '0', '--show-cursor']).match(/cursor: (\S+)/)[1];

// Resolves with the first line the unit logged after `cursor` that announces a ready node.
async function readyFromJournal(unit, cursor) {
  const journal = spawn('journalctl', ['-u', unit, '-f', '-o', 'cat', `--after-cursor=${cursor}`], { stdio: ['ignore', 'pipe', 'inherit'] });
  try {
    for await (const line of createInterface({ input: journal.stdout })) {
      if (line.includes('"ready"')) return JSON.parse(line);
    }
    throw new Error('the journal ended before the node was ready');
  } finally {
    journal.kill();
  }
}

// Under a running systemd the installer starts the service, as the service user, inside the unit's sandbox.
async function checkBootedService() {
  const show = property => run('systemctl', ['show', '-p', property, '--value', 'sidecar']).trim();
  // Written first, as an owner's own file: the node must meet nobody, and the installer must leave the file alone.
  mkdirSync('/etc/sidecar');
  const options = 'SIDECAR_NOSTR_RELAYS=""\nSIDECAR_IROH_RELAYS=""\n';
  writeFileSync('/etc/sidecar/sidecar.env', options);

  const beforeInstall = journalCursor();
  install('--source', ROOT);
  const ready = await readyFromJournal('sidecar', beforeInstall);
  assert.equal((await getJson(`${ready.url}/api/state`)).peer_id, ready.peer_id);
  assert.deepEqual([show('ActiveState'), show('UnitFileState'), show('User'), show('NRestarts')], ['active', 'enabled', 'sidecar', '0']);
  const pid = show('MainPID');
  assert.equal(statSync(`/proc/${pid}`).uid, idOf('-u', 'sidecar'));
  // The sandbox leaves the node one writable place: seen from inside it, even root can write nowhere else.
  const inSandbox = (...command) => run('nsenter', ['-t', pid, '-m', ...command], { stdio: 'ignore' });
  assert.throws(() => inSandbox('touch', '/opt/sidecar/app/probe'));
  inSandbox('touch', '/var/lib/sidecar/probe');
  assert.ok(exists('/var/lib/sidecar/identity.json'));

  // Installing again restarts the service on the new files.
  const beforeUpgrade = journalCursor();
  install('--source', ROOT);
  await readyFromJournal('sidecar', beforeUpgrade);
  assert.notEqual(show('MainPID'), pid);
  assert.equal(show('ActiveState'), 'active');

  install('--uninstall');
  assert.equal(show('LoadState'), 'not-found');
  assert.equal(readFileSync('/etc/sidecar/sidecar.env', 'utf8'), options);
  assert.ok(!exists('/opt/sidecar') && !exists('/usr/local/bin/sidecar'));
}

const [scenario, sourceKind] = process.argv.slice(2);
const isRoot = userInfo().uid === 0;
if (scenario === 'system' && isRoot && Object.hasOwn(SOURCES, sourceKind)) await checkSystemInstall(sourceKind);
else if (scenario === 'user' && !isRoot) await checkUserInstall();
else if (scenario === 'booted' && isRoot) await checkBootedService();
else throw new Error(`cannot run "${process.argv.slice(2).join(' ')}" as ${userInfo().username}`);
console.log(`ok: ${process.argv.slice(2).join(' ')}`);
