// What can be said of the installer without installing anything. Running it for real, in
// containers and in a scratch home, is `npm run test:install`. The tests below load the
// script's functions into `sh` without running `main`, and run them on scratch directories.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { promisify } from 'node:util';

import { ROOT } from '../support/helpers.ts';

const exec = promisify(execFile);
const INSTALLER = join(ROOT, 'scripts/install.sh');
// The shell takes forward slashes on every system, Git's sh on Windows included.
const posix = path => path.replaceAll('\\', '/');
const scratch = () => posix(mkdtempSync(join(tmpdir(), 'uswarm-installer-')));

// The installer's functions, without the call to main at its end.
const functions = (() => {
  const script = readFileSync(INSTALLER, 'utf8');
  assert.match(script, /\nmain "\$@"\n$/);
  const file = join(scratch(), 'functions.sh');
  writeFileSync(file, script.replace(/\nmain "\$@"\n$/, '\n'));
  return posix(file);
})();

// Runs `body` after the installer's functions, on the system and as the user given (uname and
// id are replaced, so this works anywhere), and resolves with what it printed. Git's sh on
// Windows sees HOME under another name, which is written back as the test's own.
async function inInstaller(body, { os = 'Linux', root = false, home = scratch(), env = {} } = {}) {
  const prelude = `. "${functions}"
uname() { echo ${os}; }
id() { if [ "\${1-}" = -u ]; then echo ${root ? 0 : 1000}; else command id "$@"; fi; }
opt_prefix=""
printf '%s\\n' "$HOME"
`;
  const { XDG_DATA_HOME, XDG_CONFIG_HOME, ...rest } = process.env;
  const { stdout: printed, stderr } = await exec('sh', ['-c', prelude + body], { env: { ...rest, HOME: home, ...env } });
  const [shellHome, ...lines] = printed.split('\n');
  return { stdout: lines.join('\n').replaceAll(shellHome, home), stderr, home };
}

const PATHS = 'layout; printf "%s\\n" "$prefix" "$launcher" "$compat_launcher" "$config_file" "$data_dir" "$service_file" "$old_prefix" "$old_config_file" "$old_service_file" "$old_data_dir"';
const pathsOf = async options => {
  const { stdout, home } = await inInstaller(PATHS, options);
  return { home, paths: stdout.trim().split('\n') };
};

test('the installer parses as POSIX shell', async () => {
  await exec('sh', ['-n', INSTALLER]);
});

test('the installer names everything uswarm: the command, the service, the account', async () => {
  const script = await readFile(INSTALLER, 'utf8');
  for (const line of ['NAME="uswarm"', 'SERVICE_USER="uswarm"', 'SYSTEMD_UNIT="uswarm.service"', 'LAUNCHD_LABEL="app.uswarm.node"',
    'OLD_NAME="sidecar"', 'OLD_SYSTEMD_UNIT="sidecar.service"', 'OLD_LAUNCHD_LABEL="app.sidecar.node"']) {
    assert.ok(script.includes(`\n${line}\n`), line);
  }
  // Both units describe the node by its name.
  assert.equal(script.match(/^Description=µSwarm node$/gm).length, 2);
});

test('a machine-wide install goes under uswarm and keeps its data in /var/lib/uswarm', async () => {
  const { paths } = await pathsOf({ root: true });
  // The last four are where an install and its data under the earlier name are looked for.
  assert.deepEqual(paths, ['/opt/uswarm', '/usr/local/bin/uswarm', '/usr/local/bin/sidecar', '/etc/uswarm/uswarm.env', '/var/lib/uswarm',
    '/etc/systemd/system/uswarm.service', '/opt/sidecar', '/etc/sidecar/sidecar.env', '/etc/systemd/system/sidecar.service', '/var/lib/sidecar']);
});

test('a per-user install goes under uswarm and keeps its data in ~/.uswarm', async () => {
  const { home, paths } = await pathsOf({});
  assert.deepEqual(paths, [`${home}/.local/share/uswarm`, `${home}/.local/bin/uswarm`, `${home}/.local/bin/sidecar`, `${home}/.config/uswarm/uswarm.env`,
    `${home}/.uswarm`, `${home}/.config/systemd/user/uswarm.service`, `${home}/.local/share/sidecar`, `${home}/.config/sidecar/sidecar.env`,
    `${home}/.config/systemd/user/sidecar.service`, `${home}/.sidecar`]);
  const mac = await pathsOf({ os: 'Darwin' });
  assert.equal(mac.paths[5], `${mac.home}/Library/LaunchAgents/app.uswarm.node.plist`);
  assert.equal(mac.paths[8], `${mac.home}/Library/LaunchAgents/app.sidecar.node.plist`);
  const { stdout } = await inInstaller('layout; echo "$log_file"', { os: 'Darwin', home: mac.home });
  assert.equal(stdout.trim(), `${mac.home}/Library/Logs/uswarm.log`);
});

// A stand-in for Node.js that prints the options it was given and the USWARM_ variables it sees.
function fakeNode(dir) {
  const node = `${dir}/node`;
  writeFileSync(node, '#!/bin/sh\nenv | grep "^USWARM_" | sort\nprintf "arg %s\\n" "$@"\n');
  chmodSync(node, 0o755);
  return node;
}

test('the launcher takes each USWARM_ option, and the old SIDECAR_ spelling for one release with a warning', async () => {
  const dir = scratch();
  const node = fakeNode(dir);
  writeFileSync(`${dir}/uswarm.env`, 'SIDECAR_NICKNAME="old name"\nUSWARM_NICKNAME="new name"\nSIDECAR_PORT="9001"\nUSWARM_LEND_GPU="public"\n');
  await inInstaller(`launcher="${dir}/uswarm"; bin_dir="${dir}"; prefix="${dir}/prefix"; config_file="${dir}/uswarm.env"; data_dir="${dir}/data"; node_path="${node}"; write_launcher`);
  const { stdout, stderr } = await exec('sh', [`${dir}/uswarm`, 'start'], { env: { ...process.env, USWARM_ENGINES: 'http://a/v1 http://b/v1' } });
  const lines = stdout.trim().split('\n');
  for (const line of ['USWARM_NICKNAME=new name', 'USWARM_PORT=9001', 'USWARM_LEND_GPU=public', 'USWARM_ENGINES=http://a/v1 http://b/v1']) assert.ok(lines.includes(line), line);
  assert.match(stderr, /rename these options USWARM_<NAME> .*: SIDECAR_NICKNAME SIDECAR_PORT|rename these options USWARM_<NAME> .*: SIDECAR_PORT SIDECAR_NICKNAME/);
  const args = lines.filter(line => line.startsWith('arg ')).map(line => line.slice(4));
  assert.deepEqual(args, [`${dir}/prefix/app/server/node.js`, '--data-dir', `${dir}/data`,
    '--engine', 'http://b/v1', '--engine', 'http://a/v1', '--nickname', 'new name', '--lend-gpu', 'public', '--port', '9001', 'start']);
  // A command that talks to the running node is sent to the port, whichever spelling set it.
  writeFileSync(`${dir}/uswarm.env`, '');
  const status = await exec('sh', [`${dir}/uswarm`, 'status'], { env: { ...process.env, USWARM_PORT: '9002' } });
  assert.deepEqual(status.stdout.trim().split('\n').filter(line => line.startsWith('arg ')), [`arg ${dir}/prefix/app/server/node.js`, 'arg status', 'arg --url', 'arg http://127.0.0.1:9002']);
  assert.equal(status.stderr, '');
});

// An install the previous installer made for one user, as its manifest, launcher and options
// file lay it out, in the prefix $P (by default its own). Written by the shell, in its own paths.
const PREVIOUS = `p="\${P:-$HOME/.local/share/sidecar}"; l="$HOME/.local/bin/sidecar"; c="$HOME/.config/sidecar/sidecar.env"
mkdir -p "$p/app" "$HOME/.local/bin" "$HOME/.config/sidecar" "$HOME/.sidecar"
printf '#!/bin/sh\\n# Starts the µSwarm node installed in %s with the options in %s.\\n' "$p" "$c" > "$l"
printf 'SIDECAR_NICKNAME="kept"\\n' > "$c"
printf '{"the":"identity"}' > "$HOME/.sidecar/identity.json"
printf 'file %s\\nfile %s\\ndir %s\\n' "$l" "$c" "$HOME/.config/sidecar" > "$p/manifest"
`;
const previousIn = home => ({
  prefix: `${home}/.local/share/sidecar`, launcher: `${home}/.local/bin/sidecar`, configFile: `${home}/.config/sidecar/sidecar.env`,
});

const MIGRATE = `layout; work=$(mktemp -d); created_user=0; created_old_user=0; created_config=0; moved_config=0; service_user=$SERVICE_USER
find_previous; echo "previous=$previous"; migrate_previous; move_data; echo "created_config=$created_config"`;

test('an install made under the earlier name is moved: options kept, old files gone, data moved whole', async () => {
  const home = scratch();
  const previous = previousIn(home);
  const { stdout } = await inInstaller(PREVIOUS + MIGRATE, { home });
  assert.ok(stdout.includes(`previous=${previous.prefix}/manifest\n`), stdout);
  assert.ok(stdout.includes('created_config=1\n'), stdout);
  assert.equal(readFileSync(`${home}/.config/uswarm/uswarm.env`, 'utf8'), 'SIDECAR_NICKNAME="kept"\n');
  for (const gone of [previous.prefix, previous.launcher, previous.configFile, `${home}/.config/sidecar`, `${home}/.sidecar`]) assert.ok(!existsSync(gone), gone);
  assert.equal(readFileSync(`${home}/.uswarm/identity.json`, 'utf8'), '{"the":"identity"}');
});

test('the data of the earlier name is moved only where the new directory does not exist yet', async () => {
  const home = scratch();
  mkdirSync(`${home}/.sidecar`);
  writeFileSync(`${home}/.sidecar/identity.json`, 'old');
  mkdirSync(`${home}/.uswarm`);
  writeFileSync(`${home}/.uswarm/identity.json`, 'new');
  const { stdout } = await inInstaller('layout; move_data', { home });
  assert.match(stdout, /\.sidecar was left in place, since .*\.uswarm already exists/);
  assert.equal(readFileSync(`${home}/.uswarm/identity.json`, 'utf8'), 'new');
  assert.equal(readFileSync(`${home}/.sidecar/identity.json`, 'utf8'), 'old');
});

test('the earlier install is found where its launcher says, and an options file already in place is kept', async () => {
  const home = scratch();
  const previous = previousIn(home);
  // Installed with --prefix: only its launcher knows where.
  const elsewhere = `${home}/srv/node`;
  mkdirSync(`${home}/.config/uswarm`, { recursive: true });
  writeFileSync(`${home}/.config/uswarm/uswarm.env`, 'USWARM_NICKNAME="newer"\n');
  const { stdout } = await inInstaller(`P="$HOME/srv/node"\n${PREVIOUS}${MIGRATE}`, { home });
  assert.ok(stdout.includes(`previous=${elsewhere}/manifest\n`), stdout);
  assert.ok(stdout.includes('created_config=0\n'), stdout);
  assert.ok(!existsSync(elsewhere) && !existsSync(previous.launcher));
  assert.equal(readFileSync(`${home}/.config/uswarm/uswarm.env`, 'utf8'), 'USWARM_NICKNAME="newer"\n');
  assert.equal(readFileSync(previous.configFile, 'utf8'), 'SIDECAR_NICKNAME="kept"\n');
});

test('an earlier install whose manifest is missing stops the installer before it changes anything', async () => {
  const home = scratch();
  const previous = previousIn(home);
  const FIND = 'layout; if (find_previous) 2>/dev/null; then find_previous; echo "previous=$previous"; else echo stopped; fi';
  assert.equal((await inInstaller(`${PREVIOUS}rm "$p/manifest"\n${FIND}`, { home })).stdout.trim(), 'stopped');
  // A manifest this installer wrote there is not an earlier install, and with no earlier launcher there is none.
  writeFileSync(`${previous.prefix}/manifest`, 'name uswarm\n');
  rmSync(previous.launcher);
  assert.equal((await inInstaller(FIND, { home })).stdout.trim(), 'previous=');
});

test('the steps of a move come in a safe order', async () => {
  const script = await readFile(INSTALLER, 'utf8');
  const body = name => script.match(new RegExp(`^${name}\\(\\) \\{\\n([\\s\\S]*?)\\n\\}$`, 'm'))[1];
  const install = body('run_install');
  // The new files are in place before the earlier install is touched, and the service is started last.
  const order = ['find_previous', 'install_app', 'migrate_previous', 'move_data', 'chown -R', 'write_launcher', 'install_service', 'write_manifest'];
  const at = order.map(step => install.indexOf(step));
  assert.ok(at.every((index, i) => index >= 0 && (i === 0 || index > at[i - 1])), order.join(' < '));
  const migrate = body('migrate_previous');
  // The earlier service stops before its files go; the options file is moved, never rewritten;
  // its prefix is removed only when it is not the one being installed to.
  assert.ok(migrate.indexOf('stop_service') < migrate.indexOf('rm -f'));
  assert.match(migrate, /mv "\$old_config_file" "\$config_file"/);
  assert.match(migrate, /if \[ "\$previous_prefix" != "\$prefix" \]; then rm -rf -- "\$previous_prefix"; fi/);
  assert.doesNotMatch(migrate, /data_dir/);
  // The data moves by one rename, after this install's own service stopped; the command of the
  // earlier name is removed, never written.
  const move = body('move_data');
  assert.ok(move.indexOf('stop_service') < move.indexOf('mv "$old_data_dir" "$data_dir"'));
  assert.match(move, /if \[ -f "\$data_dir\/identity\.json" \]/);
  assert.match(move, /set-aside-/);
  assert.match(move, /stop_service.*\|\| die/);
  assert.match(install, /rm -f -- "\$compat_launcher"/);
  assert.doesNotMatch(script, /write_compat_launcher/);
});

test('move_data sets aside an empty destination folder without an identity and preserves a destination that holds one', async () => {
  const home = scratch();
  const res = await inInstaller(`
    layout
    mkdir -p "$old_data_dir" "$data_dir"
    printf '{"id":"old"}' > "$old_data_dir/identity.json"
    move_data
  `, { home });
  assert.equal(await readFile(join(home, '.uswarm', 'identity.json'), 'utf8'), '{"id":"old"}');
  assert.ok(readdirSync(home).some(f => f.startsWith('.uswarm.set-aside-')), 'empty destination was set aside');
  assert.match(res.stdout, /Moved the data/);

  const home2 = scratch();
  const res2 = await inInstaller(`
    layout
    mkdir -p "$old_data_dir" "$data_dir"
    printf '{"id":"old"}' > "$old_data_dir/identity.json"
    printf '{"id":"new"}' > "$data_dir/identity.json"
    move_data
  `, { home: home2 });
  assert.equal(await readFile(join(home2, '.uswarm', 'identity.json'), 'utf8'), '{"id":"new"}');
  assert.equal(await readFile(join(home2, '.sidecar', 'identity.json'), 'utf8'), '{"id":"old"}');
  assert.match(res2.stdout, /left in place/);
});

test('the installer copies everything the packaged desktop app ships of the node', async () => {
  const script = await readFile(INSTALLER, 'utf8');
  // What app_files says for a tree laid out under src/ (its first answer; the second is for
  // releases from before src/).
  const installed = script.match(/^app_files\(\) \{\n[^\n]*\n {4}say "(.*)"$/m)[1].split(' ');
  const { build } = JSON.parse(await readFile(join(ROOT, 'package.json'), 'utf8'));
  // The desktop shell and its icons are the only parts a headless node does without; src/ ships
  // whole in the app, so each of its folders but src/desktop must be installed.
  const shipped = build.files.map(pattern => pattern.replace(/\/\*\*$/, '')).filter(file => !file.startsWith('build/'))
    .flatMap(file => (file === 'src' ? readdirSync(join(ROOT, 'src')).filter(dir => dir !== 'desktop').map(dir => `src/${dir}`) : [file]));
  assert.deepEqual(shipped.filter(file => !installed.includes(file)), []);
  assert.ok(installed.includes('package.json') && installed.includes('package-lock.json'));
  assert.ok(!installed.includes('src/desktop'), 'the desktop shell stays behind');
});
