// `uswarm doctor`: checks this machine and a running node, and says what to do about each thing
// it finds. It asks only the node at --url (its port and its HTTP API), never a public server.
import { connect } from 'node:net';

import { isLoopbackAddress } from '../../system/is-loopback-address.ts';
import { APP_VERSION } from '../../system/app-version.ts';
import { clientFor, NODE_OPTIONS, NODE_OPTIONS_USAGE, parseOptions, println, styleOf } from '../cli-command.ts';
import type { CliCommand, CliIo } from '../cli-command.ts';
import { CONTROL_TOKEN_VARIABLE } from '../node-client.ts';
import { columns } from '../terminal-style.ts';
import type { TerminalStyle } from '../terminal-style.ts';

// The oldest Node.js that runs µSwarm (package.json's engines).
const MIN_NODE_VERSION = '22.18.0';
// How long the port may take to accept a connection.
const CONNECT_TIMEOUT_MS = 3000;

type CheckStatus = 'ok' | 'warn' | 'fail';
interface DoctorCheck {
  name: string;
  status: CheckStatus;
  detail: string;
  advice: string | null;
}

const DOCTOR_USAGE = `Usage: uswarm doctor [--url <url>] [--json]

Checks this machine and a running node, one line each, ok, warn or fail, with what to do:
Node.js's version, the node's port and API, its engines, how it finds peers, relay-only privacy,
the control token a node elsewhere needs, and whether the node runs this version. Asks only the
node, never a public server. Exits with 1 when a check fails.

${NODE_OPTIONS_USAGE}`;

const check = (name: string, status: CheckStatus, detail: string, advice: string | null = null): DoctorCheck => ({ name, status, detail, advice });

// Whether version `a` (as "22.18.0" or "v22.18.0") is `b` or later.
export function atLeast(a: string, b: string): boolean {
  const parts = (v: string) => v.replace(/^v/, '').split(/[.-]/).slice(0, 3).map(n => Number.parseInt(n, 10) || 0);
  const [x, y] = [parts(a), parts(b)];
  for (let i = 0; i < 3; i++) if (x[i] !== y[i]) return x[i] > y[i];
  return true;
}

export function nodeVersionCheck(version: string): DoctorCheck {
  return atLeast(version, MIN_NODE_VERSION)
    ? check('Node.js', 'ok', version)
    : check('Node.js', 'fail', `${version}, older than ${MIN_NODE_VERSION}`, `Install Node.js ${MIN_NODE_VERSION} or newer (https://nodejs.org)`);
}

// A node on another machine answers only with its control token.
export function controlTokenCheck(host: string, env: Record<string, string | undefined>): DoctorCheck {
  if (isLoopbackAddress(host)) return check('Control token', 'ok', 'not needed on this machine');
  if (env[CONTROL_TOKEN_VARIABLE]) return check('Control token', 'ok', `${CONTROL_TOKEN_VARIABLE} is set`);
  return check('Control token', 'fail', `${host} is another machine, and ${CONTROL_TOKEN_VARIABLE} is not set`, `Copy control-token from that node's data directory into ${CONTROL_TOKEN_VARIABLE}`);
}

function portOpen(host: string, port: number): Promise<string | null> {
  return new Promise(resolve => {
    const socket = connect({ host, port });
    const done = (error: string | null) => {
      socket.destroy();
      resolve(error);
    };
    socket.setTimeout(CONNECT_TIMEOUT_MS, () => done('timed out'));
    socket.once('connect', () => done(null));
    socket.once('error', e => done((e as NodeJS.ErrnoException).code ?? e.message));
  });
}

// What the node's own state says, as checks.
export function stateChecks(state: any): DoctorCheck[] {
  const checks: DoctorCheck[] = [];
  const settings = state.settings ?? {};
  const engines: any[] = state.engines ?? [];
  const up = engines.filter(e => !e.error);
  if (!engines.length) {
    checks.push(check('Engines', 'warn', 'none: this node can only ask its peers', 'Add one: uswarm start --engine http://localhost:11434/v1, or in the page'));
  } else if (!up.length) {
    checks.push(check('Engines', 'fail', `none of ${engines.length} answers: ${engines.map(e => `${e.url} (${e.error})`).join(', ')}`, 'Start the inference server, or fix its URL: uswarm config set engines \'["<url>"]\''));
  } else if (up.length < engines.length) {
    const down = engines.filter(e => e.error);
    checks.push(check('Engines', 'warn', `${up.length} of ${engines.length} answer; ${down.map(e => `${e.url} (${e.error})`).join(', ')}`, 'Start the ones that fail, or take them off: uswarm config set engines \'[...]\''));
  } else {
    const models = up.reduce((n, e) => n + (e.models?.length ?? 0), 0);
    checks.push(check('Engines', 'ok', `${up.length} answering, ${models} model${models === 1 ? '' : 's'}`));
  }

  const ways = ['nostr_relays', 'dht_bootstrap', 'iroh_relays'].filter(k => (settings[k] ?? []).length > 0);
  if (settings.public_network === false) checks.push(check('Discovery', 'ok', 'public network off: private groups only'));
  else if (!ways.length) checks.push(check('Discovery', 'warn', 'nostr_relays, dht_bootstrap and iroh_relays are all empty', 'Peers can find this node only from peers it remembers: set one of them, or turn public_network off'));
  else checks.push(check('Discovery', 'ok', ways.join(', ')));

  checks.push(settings.privacy_relay_only
    ? check('Privacy', 'ok', 'relay-only: no direct addresses, nickname hidden; connections are slower')
    : check('Privacy', 'ok', 'direct connections allowed (privacy_relay_only is off)'));

  if (state.version && state.version !== APP_VERSION) {
    checks.push(check('Version', 'warn', `the node runs ${state.version}, this command is ${APP_VERSION}`, 'Restart the node from this copy, or run the command from the node\'s'));
  } else {
    checks.push(check('Version', 'ok', state.version ?? APP_VERSION));
  }
  return checks;
}

// Every check, in order. Those that need the node's state are left out when it cannot be read.
async function diagnose(url: string, io: CliIo, nodeVersion: string = process.versions.node): Promise<DoctorCheck[]> {
  const checks = [nodeVersionCheck(nodeVersion)];
  const { hostname, port, protocol } = new URL(url);
  const host = hostname.replace(/^\[|\]$/g, '');
  const portNumber = Number(port) || (protocol === 'https:' ? 443 : 80);

  checks.push(controlTokenCheck(host, io.env));

  const refused = await portOpen(host, portNumber);
  if (refused) {
    checks.push(check('Port', 'fail', `nothing accepts connections at ${host}:${portNumber} (${refused})`, 'Start a node with "uswarm start", or name the right one with --url'));
    return checks;
  }
  checks.push(check('Port', 'ok', `${host}:${portNumber} accepts connections`));

  let state;
  try {
    state = await clientFor(url, io).state();
  } catch (e) {
    checks.push(check('Node', 'fail', e.message, 'Check that --url names a µSwarm node, and its control token'));
    return checks;
  }
  checks.push(check('Node', 'ok', `${state.settings?.nickname || 'unnamed'} answers at ${url}`));
  return [...checks, ...stateChecks(state)];
}

function renderChecks(checks: DoctorCheck[], style: TerminalStyle): string {
  const paint = { ok: style.good, warn: style.warn, fail: style.bad };
  const rows = checks.flatMap(c => [
    [paint[c.status](c.status), c.name, c.detail],
    ...(c.advice ? [['', '', style.dim(`→ ${c.advice}`)]] : []),
  ]);
  const failed = checks.filter(c => c.status === 'fail').length;
  const warned = checks.filter(c => c.status === 'warn').length;
  const summary = failed ? style.bad(`${failed} failed`) : warned ? style.warn(`${warned} to look at`) : style.good('All good');
  return `${columns(rows)}\n\n${summary}${failed && warned ? `, ${warned} to look at` : ''}`;
}

export const doctorCommand: CliCommand = {
  summary: 'Check this machine and a running node, and say what to fix',
  usage: DOCTOR_USAGE,
  async run(args, io) {
    const { values } = parseOptions(args, NODE_OPTIONS);
    if (values.help) {
      println(io.stdout, DOCTOR_USAGE);
      return 0;
    }
    // Refuses a URL that is not http(s), as every other command does.
    clientFor(values.url as string, io);
    const checks = await diagnose(values.url as string, io);
    const ok = checks.every(c => c.status !== 'fail');
    println(io.stdout, values.json ? JSON.stringify({ ok, checks }, null, 2) : renderChecks(checks, styleOf(io.stdout, io)));
    return ok ? 0 : 1;
  },
};
