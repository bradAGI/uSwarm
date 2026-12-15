// Runs the real installer on the machine it is started on and checks what it leaves behind.
// It installs for whoever runs it, so it is only ever started inside a disposable container
// or with HOME pointing at a scratch directory: see install.test.ts.
//
//   node check.ts system <dir|tarball|git>   as root: a machine-wide install from that kind of source
//   node check.ts user                       as anyone else: an install in $HOME
//   node check.ts booted                     as root under a running systemd: the service itself
//   node check.ts migrate <system|user|booted>
//                                            the same, over an install the previous release made
//                                            under the name sidecar; PREVIOUS_RELEASE names that
//                                            release's tarball (see install.test.ts)
import assert from 'node:assert/strict';
import { execFileSync, spawn, spawnSync } from 'node:child_process';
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
const RELEASE_FILES = ['package.json', 'package-lock.json', 'src/server', 'src/shared', 'src/page', 'workers', 'scripts'];
const ON_MAC = process.platform === 'darwin';
const HAS_SYSTEMD = !ON_MAC && existsSync('/usr/bin/systemctl');
const TAG = 'v0.0.0-test';
const ABSENT_COMMIT = '0'.repeat(40);

const run = (command, args, options = {}) => execFileSync(command, args, { encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'], ...options });
// npm keeps its download cache in the home directory. That is npm's, not the installer's,
// so it is kept out of the places this script compares.
const INSTALL_ENV = { ...process.env, npm_config_cache: mkdtempSync(join(tmpdir(), 'uswarm-npm-cache-')) };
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
  const tree = join(mkdtempSync(join(tmpdir(), 'uswarm-release-')), 'uswarm-release');
  mkdirSync(tree);
  for (const file of RELEASE_FILES) cpSync(join(ROOT, file), join(tree, file), { recursive: true });
  return tree;
}

function releaseTarball() {
  const tree = releaseTree();
  const tarball = `${tree}.tar.gz`;
  run('tar', ['-czf', tarball, '-C', join(tree, '..'), 'uswarm-release']);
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
    for (const path of ['/', '/icon.svg', '/shared/ui/escape-html.ts', '/shared/protocol/sse-events.ts']) assert.equal((await fetch(ready.url + path)).status, 200, path);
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
    assert.ok(!exists('/opt/uswarm') && !exists('/usr/local/bin/uswarm'));
    // A full commit id is accepted only when it is the commit that arrives.
    install('--repo', url, '--ref', commit);
    return ['--repo', url, '--version', TAG];
  },
};

// Where a machine-wide install puts things. The data directory keeps its earlier name.
const SYSTEM_PATHS = {
  prefix: '/opt/uswarm', launcher: '/usr/local/bin/uswarm', configFile: '/etc/uswarm/uswarm.env',
  dataDir: '/var/lib/sidecar', unit: '/etc/systemd/system/uswarm.service',
};
// And where the previous release put them, under the name sidecar.
const PREVIOUS_SYSTEM_PATHS = {
  prefix: '/opt/sidecar', launcher: '/usr/local/bin/sidecar', configFile: '/etc/sidecar/sidecar.env',
  dataDir: '/var/lib/sidecar', unit: '/etc/systemd/system/sidecar.service',
};
const userPaths = (home = homedir()) => ({
  prefix: join(home, '.local/share/uswarm'), launcher: join(home, '.local/bin/uswarm'),
  configFile: join(home, '.config/uswarm/uswarm.env'), dataDir: join(home, '.sidecar'),
  service: ON_MAC ? join(home, 'Library/LaunchAgents/app.uswarm.node.plist') : join(home, '.config/systemd/user/uswarm.service'),
});
const previousUserPaths = (home = homedir()) => ({
  prefix: join(home, '.local/share/sidecar'), launcher: join(home, '.local/bin/sidecar'),
  configFile: join(home, '.config/sidecar/sidecar.env'), dataDir: join(home, '.sidecar'),
  service: ON_MAC ? join(home, 'Library/LaunchAgents/app.sidecar.node.plist') : join(home, '.config/systemd/user/sidecar.service'),
});

async function checkSystemInstall(sourceKind) {
  const paths = SYSTEM_PATHS;
  const roots = ['/opt', '/usr/local', '/etc', '/var/lib', '/home'];
  // Account tools keep a backup of each file they edit (passwd-, group-, ...); those are theirs.
  const ownFiles = () => listing(roots).filter(path => !path.endsWith('-'));
  const accounts = () => ['/etc/passwd', '/etc/group'].map(file => readFileSync(file, 'utf8'));
  const before = { files: ownFiles(), accounts: accounts() };

  const source = SOURCES[sourceKind]();
  install(...source);

  const user = { uid: idOf('-u', 'uswarm'), gid: idOf('-g', 'uswarm') };
  const config = statSync(paths.configFile);
  assert.deepEqual([config.uid, config.gid, mode(paths.configFile)], [0, user.gid, 0o640]);
  const data = statSync(paths.dataDir);
  assert.deepEqual([data.uid, data.gid, mode(paths.dataDir)], [user.uid, user.gid, 0o700]);
  // The entry point is src/server/cli.ts, or in an earlier release server/cli.ts, server/cli.js or server/node.js.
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
  assert.equal(idOf('-u', 'uswarm'), user.uid);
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
  const paths = userPaths(home);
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
    const env = { ...process.env, XDG_RUNTIME_DIR: mkdtempSync(join(tmpdir(), 'uswarm-runtime-')) };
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
const showUnit = (unit, property) => run('systemctl', ['show', '-p', property, '--value', unit]).trim();

async function checkBootedService() {
  const show = property => showUnit('uswarm', property);
  // Written first, as an owner's own file: the node must meet nobody, and the installer must leave the file alone.
  mkdirSync('/etc/uswarm');
  const options = 'SIDECAR_NOSTR_RELAYS=""\nUSWARM_IROH_RELAYS=""\n';
  writeFileSync('/etc/uswarm/uswarm.env', options);

  const beforeInstall = journalCursor();
  install('--source', ROOT);
  const ready = await readyFromJournal('uswarm', beforeInstall);
  const state = await getJson(`${ready.url}/api/state`);
  assert.equal(state.peer_id, ready.peer_id);
  // Both spellings of an option reach the node.
  assert.deepEqual([state.settings.nostr_relays, state.settings.iroh_relays], [[], []]);
  assert.deepEqual([show('ActiveState'), show('UnitFileState'), show('User'), show('NRestarts')], ['active', 'enabled', 'uswarm', '0']);
  const pid = show('MainPID');
  assert.equal(statSync(`/proc/${pid}`).uid, idOf('-u', 'uswarm'));
  // The sandbox leaves the node one writable place: seen from inside it, even root can write nowhere else.
  const inSandbox = (...command) => run('nsenter', ['-t', pid, '-m', ...command], { stdio: 'ignore' });
  assert.throws(() => inSandbox('touch', '/opt/uswarm/app/probe'));
  inSandbox('touch', '/var/lib/sidecar/probe');
  assert.ok(exists('/var/lib/sidecar/identity.json'));

  // Installing again restarts the service on the new files.
  const beforeUpgrade = journalCursor();
  install('--source', ROOT);
  await readyFromJournal('uswarm', beforeUpgrade);
  assert.notEqual(show('MainPID'), pid);
  assert.equal(show('ActiveState'), 'active');

  install('--uninstall');
  assert.equal(show('LoadState'), 'not-found');
  assert.equal(readFileSync('/etc/uswarm/uswarm.env', 'utf8'), options);
  assert.ok(!exists('/opt/uswarm') && !exists('/usr/local/bin/uswarm'));
}

// --- Moving an install the previous release made under the name sidecar ---

// The previous release's own installer, taken from its tarball, installing that release.
function installPrevious(...args) {
  const tarball = process.env.PREVIOUS_RELEASE;
  assert.ok(tarball && exists(tarball), 'PREVIOUS_RELEASE names the previous release\'s tarball');
  const dir = mkdtempSync(join(tmpdir(), 'uswarm-previous-'));
  run('tar', ['-xzf', tarball, '-C', dir]);
  const [tree] = readdirSync(dir);
  run('sh', [join(dir, tree, 'scripts/install.sh'), '--source', tarball, ...args], { env: INSTALL_ENV, stdio: ['ignore', 'inherit', 'inherit'] });
}

// Starts a launcher of either release once, so that the node makes its identity; resolves with its peer id.
async function firstRun(launcher, configFile, identity) {
  appendFileSync(configFile, `SIDECAR_PORT="${await freePort()}"\nSIDECAR_NOSTR_RELAYS=""\nSIDECAR_IROH_RELAYS=""\n`);
  const { child, ready } = await startLauncher(launcher, identity);
  await stop(child);
  return ready.peer_id;
}

// `sidecar status --json`, through the launcher left for that name: it reaches the running
// node and says, on stderr only, that the command is now uswarm.
function statusThroughOldName(launcher) {
  const { status, stdout, stderr } = spawnSync(launcher, ['status', '--json'], { encoding: 'utf8' });
  assert.equal(status, 0, stderr);
  assert.match(stderr, /sidecar is now named uswarm/);
  return JSON.parse(stdout);
}

// What the new install left of the old one: the sidecar command runs uswarm and is the new
// install's to remove, and the old prefix, launcher and service are gone.
function assertMoved(paths, previous, service, previousService) {
  assert.ok(!exists(previous.prefix), `${previous.prefix} is gone`);
  assert.ok(!exists(previousService), `${previousService} is gone`);
  assert.ok(!exists(previous.configFile), `${previous.configFile} moved`);
  assert.ok(readFileSync(previous.launcher, 'utf8').includes(`exec "${paths.launcher}" "$@"`), 'sidecar runs uswarm');
  const manifest = readFileSync(join(paths.prefix, 'manifest'), 'utf8').split('\n');
  for (const line of ['name uswarm', `file ${paths.launcher}`, `file ${previous.launcher}`]) assert.ok(manifest.includes(line), line);
  if (exists(service)) assert.ok(manifest.includes(`file ${service}`));
}

async function checkSystemMigration() {
  const paths = SYSTEM_PATHS;
  const previous = PREVIOUS_SYSTEM_PATHS;
  const roots = ['/opt', '/usr/local', '/etc', '/var/lib', '/home'];
  const ownFiles = () => listing(roots).filter(path => !path.endsWith('-'));
  const accounts = () => ['/etc/passwd', '/etc/group'].map(file => readFileSync(file, 'utf8'));
  const before = { files: ownFiles(), accounts: accounts() };

  installPrevious();
  const sidecar = { uid: idOf('-u', 'sidecar'), gid: idOf('-g', 'sidecar') };
  const peerId = await firstRun(previous.launcher, previous.configFile, sidecar);
  const identity = readFileSync(join(paths.dataDir, 'identity.json'), 'utf8');
  const options = readFileSync(previous.configFile, 'utf8');

  install('--source', ROOT);
  assertMoved(paths, previous, paths.unit, previous.unit);
  // The options moved unchanged, still readable by the account that runs the node, and that
  // account is still sidecar, which owns the data: no uswarm account was made.
  assert.equal(readFileSync(paths.configFile, 'utf8'), options);
  const config = statSync(paths.configFile);
  assert.deepEqual([config.uid, config.gid, mode(paths.configFile)], [0, sidecar.gid, 0o640]);
  assert.throws(() => idOf('-u', 'uswarm'));
  const manifest = readFileSync(join(paths.prefix, 'manifest'), 'utf8').split('\n');
  assert.ok(manifest.includes('account sidecar') && manifest.includes('user sidecar'));
  if (HAS_SYSTEMD) {
    assert.match(readFileSync(paths.unit, 'utf8'), /^User=sidecar$/m);
    run('systemd-analyze', ['verify', paths.unit]);
  }

  // The same node, with the same identity, from the new command; the old one still reaches it.
  const { child, ready } = await startLauncher(paths.launcher, sidecar);
  try {
    assert.equal(ready.peer_id, peerId);
    assert.equal(statusThroughOldName(previous.launcher).peer_id, peerId);
  } finally {
    await stop(child);
  }
  assert.equal(readFileSync(join(paths.dataDir, 'identity.json'), 'utf8'), identity);

  // Installing again keeps it as it is.
  install('--source', ROOT);
  assert.ok(readFileSync(join(paths.prefix, 'manifest'), 'utf8').split('\n').includes(`file ${previous.launcher}`));
  assert.equal(idOf('-u', 'sidecar'), sidecar.uid);

  // Removing it removes both commands and the account, and keeps the data until --purge.
  install('--uninstall');
  assert.ok(!exists(previous.launcher) && !exists(paths.launcher));
  assert.deepEqual(accounts(), before.accounts);
  assert.equal(readFileSync(join(paths.dataDir, 'identity.json'), 'utf8'), identity);
  install('--uninstall', '--purge');
  assert.deepEqual(ownFiles(), before.files);
}

async function checkUserMigration() {
  const home = homedir();
  const paths = userPaths(home);
  const previous = previousUserPaths(home);
  const shared = ['.local', '.local/bin', '.local/share', '.config', '.config/systemd', '.config/systemd/user', 'Library', 'Library/LaunchAgents', 'Library/Logs']
    .map(dir => join(home, dir));
  const ownFiles = () => listing([home]).filter(path => !shared.includes(path));
  const before = ownFiles();

  installPrevious('--no-start');
  const peerId = await firstRun(previous.launcher, previous.configFile, {});
  const identity = readFileSync(join(paths.dataDir, 'identity.json'), 'utf8');
  const options = readFileSync(previous.configFile, 'utf8');

  install('--source', ROOT, '--no-start');
  assertMoved(paths, previous, paths.service, previous.service);
  assert.equal(readFileSync(paths.configFile, 'utf8'), options);
  assert.equal(mode(paths.configFile), 0o600);
  if (ON_MAC) assert.ok(!exists(join(home, 'Library/Logs/sidecar.log')));

  const { child, ready } = await startLauncher(paths.launcher, {});
  try {
    assert.equal(ready.peer_id, peerId);
    assert.equal(statusThroughOldName(previous.launcher).peer_id, peerId);
  } finally {
    await stop(child);
  }
  assert.equal(readFileSync(join(paths.dataDir, 'identity.json'), 'utf8'), identity);

  install('--uninstall');
  assert.ok(!exists(previous.launcher) && !exists(paths.launcher));
  assert.deepEqual(ownFiles().filter(path => !before.includes(path)), listing([paths.dataDir]).concat(paths.dataDir).sort());
  install('--uninstall', '--purge');
  assert.deepEqual(ownFiles(), before);
}

// Under a running systemd: the old service stops for good, and the new one runs the same node.
async function checkBootedMigration() {
  // The node must meet nobody: the owner's options file, written before the previous release is installed.
  mkdirSync('/etc/sidecar');
  const options = 'SIDECAR_NOSTR_RELAYS=""\nSIDECAR_IROH_RELAYS=""\n';
  writeFileSync('/etc/sidecar/sidecar.env', options);
  const beforePrevious = journalCursor();
  installPrevious();
  const old = await readyFromJournal('sidecar', beforePrevious);
  assert.equal(showUnit('sidecar', 'ActiveState'), 'active');
  const identity = readFileSync('/var/lib/sidecar/identity.json', 'utf8');

  const beforeInstall = journalCursor();
  install('--source', ROOT);
  const ready = await readyFromJournal('uswarm', beforeInstall);
  assert.equal(ready.peer_id, old.peer_id);
  assert.equal(showUnit('sidecar', 'LoadState'), 'not-found');
  assert.deepEqual(['ActiveState', 'UnitFileState', 'User'].map(property => showUnit('uswarm', property)), ['active', 'enabled', 'sidecar']);
  assert.equal(readFileSync('/etc/uswarm/uswarm.env', 'utf8'), options);
  assert.ok(!exists('/etc/sidecar/sidecar.env') && !exists('/opt/sidecar'));
  assert.equal(statusThroughOldName('/usr/local/bin/sidecar').peer_id, old.peer_id);
  assert.equal(readFileSync('/var/lib/sidecar/identity.json', 'utf8'), identity);

  install('--uninstall');
  assert.equal(showUnit('uswarm', 'LoadState'), 'not-found');
  assert.ok(!exists('/usr/local/bin/sidecar') && !exists('/usr/local/bin/uswarm'));
  // The options file was the owner's before either install, so it stays.
  assert.equal(readFileSync('/etc/uswarm/uswarm.env', 'utf8'), options);
}

const [scenario, sourceKind] = process.argv.slice(2);
const isRoot = userInfo().uid === 0;
if (scenario === 'system' && isRoot && Object.hasOwn(SOURCES, sourceKind)) await checkSystemInstall(sourceKind);
else if (scenario === 'user' && !isRoot) await checkUserInstall();
else if (scenario === 'booted' && isRoot) await checkBootedService();
else if (scenario === 'migrate' && sourceKind === 'system' && isRoot) await checkSystemMigration();
else if (scenario === 'migrate' && sourceKind === 'user' && !isRoot) await checkUserMigration();
else if (scenario === 'migrate' && sourceKind === 'booted' && isRoot) await checkBootedMigration();
else throw new Error(`cannot run "${process.argv.slice(2).join(' ')}" as ${userInfo().username}`);
console.log(`ok: ${process.argv.slice(2).join(' ')}`);
