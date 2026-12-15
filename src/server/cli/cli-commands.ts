// The commands of the `uswarm` command line. `start` runs a node; `status`, `models` and `chat`
// talk to one that is running, through the same HTTP API as the page; `version` and `help` say
// what this copy is and how to use it. `runCli` reads the command from the first argument, and a
// first argument that is an option (or none at all) means `start`, as before commands existed.
import { parseArgs } from 'node:util';

import { formatCredits } from '../../shared/economy/money.ts';
import { InvalidSettingsError } from '../config/settings-store.ts';
import { APP_VERSION } from '../system/app-version.ts';
import { banner } from './banner.ts';
import { CONTROL_TOKEN_VARIABLE, DEFAULT_NODE_URL, NodeClient, NodeClientError } from './node-client.ts';
import type { AnsweredBy, ChatTurn } from './node-client.ts';
import { ENGINE_KEYS_VARIABLE, readStartOptions, START_USAGE } from './start-options.ts';
import { columns, terminalStyle } from './terminal-style.ts';
import type { TerminalStyle } from './terminal-style.ts';

// Where a command writes and reads. The real process in cli.ts; plain objects in the tests.
export interface CliOutput {
  write(text: string): unknown;
  isTTY?: boolean;
}
export interface CliIo {
  stdout: CliOutput;
  stderr: CliOutput;
  stdin: AsyncIterable<Buffer | string> & { isTTY?: boolean };
  env: Record<string, string | undefined>;
}

// What a command resolves to: an exit code, or 'running' for a node that keeps the process alive.
export type CliOutcome = number | 'running';

interface CliCommand {
  summary: string;
  usage: string;
  run(args: string[], io: CliIo): Promise<CliOutcome>;
}

// The options every command that talks to a running node takes.
const NODE_OPTIONS = {
  url: { type: 'string', default: DEFAULT_NODE_URL },
  json: { type: 'boolean', default: false },
  help: { type: 'boolean', short: 'h', default: false },
} as const;

const NODE_OPTIONS_USAGE = `  --url <url>     The node to ask (default: ${DEFAULT_NODE_URL}; the desktop app's is
                  http://127.0.0.1:47600)
  --json          Print the node's own JSON instead of a summary, for scripts
  A node on another machine needs its control token, in ${CONTROL_TOKEN_VARIABLE}.`;

const println = (out: CliOutput, text = '') => out.write(`${text}\n`);
const styleOf = (out: CliOutput, io: CliIo) => terminalStyle({ isTTY: Boolean(out.isTTY), env: io.env });
const short = (id: string | null | undefined) => (id ? `${id.slice(0, 8)}…` : '');

function parse(args: string[], options: Record<string, any>, allowPositionals = false) {
  try {
    return parseArgs({ args, options, allowPositionals, strict: true });
  } catch (e) {
    throw new InvalidSettingsError({ arguments: e.message });
  }
}

// --- What the commands print, kept apart from the asking so the tests can read it ---

// A running node at a glance, from its state (GET /api/state).
export function renderStatus(state: any, url: string, style: TerminalStyle): string {
  const engines = state.engines ?? [];
  const up = engines.filter(e => !e.error);
  const own = up.flatMap(e => e.models ?? []);
  const shared = own.filter(m => m.shared).length;
  const peers = state.peers ?? [];
  const sharing = state.sharing?.status ?? 'unknown';
  const pool = state.pipeline?.status ?? 'idle';
  const rows = [
    ['Node', `${style.bold(state.settings?.nickname || 'unnamed')}  ${style.dim(state.peer_id ?? '')}`],
    ['Version', `${state.version ?? '?'}${state.shell ? ' (desktop app)' : ''}`],
    ['Sharing', sharing === 'active' ? style.good(sharing) : style.warn(sharing)],
    ['Engines', engines.length ? `${up.length} answering${engines.length > up.length ? style.bad(`, ${engines.length - up.length} failing`) : ''}` : style.warn('none yet: add one with "uswarm start --engine <url>", or in the page')],
    ...engines.map(e => ['', `${e.url}  ${e.error ? style.bad(e.error) : style.dim(`${e.models.length} model${e.models.length === 1 ? '' : 's'}`)}`]),
    ['Models', `${own.length} here (${shared} shared), ${(state.network_models ?? []).length} from peers`],
    ['Peers', `${peers.length} connected${state.settings?.public_network === false ? ', private groups only' : ''}`],
    ['Credit', `served ${formatCredits(state.totals?.served ?? 0)}, used ${formatCredits(state.totals?.used ?? 0)}`],
    ['GPU Pool', pool],
  ];
  return [`${style.accent('µSwarm')} at ${url}`, columns(rows.map(([k, v]) => [style.dim(k), v]), '  ')].join('\n');
}

// The models a node can answer with (GET /v1/models), as a table.
export function renderModels(models: any[], style: TerminalStyle): string {
  if (!models.length) return style.warn('No models yet: give the node an engine (uswarm start --engine <url>), or wait for peers.');
  const rows = models.map(m => [m.id, m.owned_by === 'local' ? 'this machine' : 'peers', (m.sidecar?.capabilities ?? []).join(', ') || style.dim('not asked yet')]);
  return columns([[style.dim('MODEL'), style.dim('FROM'), style.dim('CAN DO')], ...rows]);
}

// Who answered a chat, in one line.
export function renderAnsweredBy(by: AnsweredBy | null, style: TerminalStyle): string {
  if (!by) return '';
  const who = by.mode === 'local' ? 'this machine' : `peer ${by.nickname || short(by.peer)}`;
  const facts = [by.model_id && short(by.model_id), by.cost ? `${formatCredits(by.cost)} credits` : null, by.tokens_per_second ? `${Math.round(by.tokens_per_second)} tok/s` : null].filter(Boolean);
  return style.dim(`answered by ${who}${facts.length ? ` · ${facts.join(' · ')}` : ''}`);
}

// --- The commands ---

async function readAll(stdin: CliIo['stdin']): Promise<string> {
  let text = '';
  for await (const chunk of stdin) text += chunk;
  return text;
}

const clientFor = (url: string, io: CliIo) => new NodeClient(url, { token: io.env[CONTROL_TOKEN_VARIABLE] || null });

export const COMMANDS: Record<string, CliCommand> = {
  start: {
    summary: 'Run a node: the page, the OpenAI and Anthropic APIs, and its place in the swarm (the default)',
    usage: START_USAGE,
    async run(args, io) {
      const options = readStartOptions({ args, env: io.env });
      // Engine keys must not reach the programs the node starts.
      delete io.env[ENGINE_KEYS_VARIABLE];
      if (options.help !== false) {
        println(io.stdout, START_USAGE);
        return 0;
      }
      // Asked to stop, the node leaves its peers, finishes writing what it remembers of them,
      // and stops any Ollama it started. Asked during start, it stops once it has started;
      // asked twice, it stops at once.
      let node = null;
      let stopping = false;
      const stop = () => node.close().then(() => process.exit(0), e => {
        console.error(e);
        process.exit(1);
      });
      for (const signal of ['SIGINT', 'SIGTERM'] as const) {
        process.on(signal, () => {
          if (stopping) process.exit(130);
          stopping = true;
          if (node) stop();
        });
      }
      const { startApp } = await import('../app.ts');
      node = await startApp(options);
      if (stopping) {
        stop();
        return 'running';
      }
      if (io.stdout.isTTY) {
        const style = styleOf(io.stdout, io);
        const state = node.facade.state();
        const models = state.engines.reduce((n, e) => n + e.models.length, 0);
        println(io.stdout, banner(style, APP_VERSION));
        println(io.stdout);
        println(io.stdout, columns([
          ['Page', style.bold(node.url)],
          ['OpenAI API', `${node.url}/v1`],
          ['Anthropic API', node.url],
          ['Peer id', state.peer_id],
          ['Data', options.dataDir],
          ['Engines', state.engines.length ? `${state.engines.length}, with ${models} model${models === 1 ? '' : 's'}` : style.warn('none yet: add one with --engine <url>, or in the page')],
        ].map(([k, v]) => [style.dim(k), v]), '  '));
        println(io.stdout);
        const at = new URL(node.url).port === String(new URL(DEFAULT_NODE_URL).port) ? '' : ` --url ${node.url}`;
        println(io.stdout, style.dim(`Ctrl-C stops the node. In another terminal: uswarm status${at}, uswarm models${at}, uswarm chat${at} "hello"`));
      } else {
        // One JSON object on its own line, so a program that starts the node can find it.
        println(io.stdout, JSON.stringify({ event: 'ready', peer_id: node.facade.peerId, url: node.url }));
        println(io.stdout, `µSwarm is running. Open ${node.url}`);
      }
      return 'running';
    },
  },

  status: {
    summary: 'Show what a running node is doing: engines, models, peers, credit',
    usage: `Usage: uswarm status [--url <url>] [--json]\n\nShows what a running node is doing: its engines and models, its peers, its credit and its GPU Pool.\n\n${NODE_OPTIONS_USAGE}`,
    async run(args, io) {
      const { values } = parse(args, NODE_OPTIONS);
      if (values.help) {
        println(io.stdout, COMMANDS.status.usage);
        return 0;
      }
      const state = await clientFor(values.url as string, io).state();
      println(io.stdout, values.json ? JSON.stringify(state, null, 2) : renderStatus(state, values.url as string, styleOf(io.stdout, io)));
      return 0;
    },
  },

  models: {
    summary: 'List the models a running node can answer with, its own and its peers\'',
    usage: `Usage: uswarm models [--url <url>] [--json]\n\nLists the models a running node can answer with: those of its own engines, and those its peers serve.\nThe names are what a client puts in "model".\n\n${NODE_OPTIONS_USAGE}`,
    async run(args, io) {
      const { values } = parse(args, NODE_OPTIONS);
      if (values.help) {
        println(io.stdout, COMMANDS.models.usage);
        return 0;
      }
      const models = await clientFor(values.url as string, io).models();
      println(io.stdout, values.json ? JSON.stringify(models, null, 2) : renderModels(models, styleOf(io.stdout, io)));
      return 0;
    },
  },

  chat: {
    summary: 'Ask a running node one question and print its answer as it arrives',
    usage: `Usage: uswarm chat [options] <question...>
       echo "question" | uswarm chat [options]

Asks a running node one question and prints the answer as it arrives, then who answered it:
this machine, or a peer, and what it cost.

  --model <name>       The model to ask, as "uswarm models" names it (default: one on this machine)
  --system <text>      Instructions given before the question
  --max-tokens <n>     Most tokens the answer may have
${NODE_OPTIONS_USAGE.split('\n').filter(line => !line.includes('--json')).join('\n')}`,
    async run(args, io) {
      const { values, positionals } = parse(args, { ...NODE_OPTIONS, model: { type: 'string' }, system: { type: 'string' }, 'max-tokens': { type: 'string' } }, true);
      if (values.help) {
        println(io.stdout, COMMANDS.chat.usage);
        return 0;
      }
      let question = positionals.join(' ').trim();
      if ((!question || question === '-') && !io.stdin.isTTY) question = (await readAll(io.stdin)).trim();
      if (!question) throw new InvalidSettingsError({ question: 'Ask something: uswarm chat "why is the sky blue?"' });
      const maxTokens = values['max-tokens'] === undefined ? undefined : Number(values['max-tokens']);
      if (maxTokens !== undefined && !(Number.isSafeInteger(maxTokens) && maxTokens > 0 && /^\d+$/.test(values['max-tokens'] as string))) {
        throw new InvalidSettingsError({ max_tokens: 'Must be a whole number, 1 or more' });
      }
      const messages: ChatTurn[] = [...(values.system ? [{ role: 'system' as const, content: values.system as string }] : []), { role: 'user', content: question }];
      const answeredBy = await clientFor(values.url as string, io).chat({ model: values.model as string, messages, maxTokens, onText: text => io.stdout.write(text) });
      println(io.stdout);
      const line = renderAnsweredBy(answeredBy, styleOf(io.stderr, io));
      if (line) println(io.stderr, line);
      return 0;
    },
  },

  version: {
    summary: 'Print the version of this copy',
    usage: 'Usage: uswarm version\n\nPrints the version of this copy of µSwarm.',
    async run(_args, io) {
      println(io.stdout, APP_VERSION);
      return 0;
    },
  },

  help: {
    summary: 'Show this help, or a command\'s: uswarm help start',
    usage: 'Usage: uswarm help [command]',
    async run(args, io) {
      const name = args.find(arg => !arg.startsWith('-'));
      if (name && Object.hasOwn(COMMANDS, name)) {
        println(io.stdout, COMMANDS[name].usage);
        return 0;
      }
      println(io.stdout, overview(styleOf(io.stdout, io)));
      if (!name) return 0;
      println(io.stderr, `There is no command "${name}".`);
      return 1;
    },
  },
};

// The help shown by `uswarm help`, `uswarm --help` and a command that does not exist.
export function overview(style: TerminalStyle): string {
  const list = columns(Object.entries(COMMANDS).map(([name, { summary }]) => [style.bold(name), summary]), '  ');
  return `${banner(style, APP_VERSION)}

Usage: uswarm <command> [options]

Commands
${list}

Run "uswarm help <command>" for a command's options. With no command, or options alone, uswarm
starts a node. The installer's command is uswarm too (sidecar still works where an install
was moved from that name); from a copy of the repository, run "npm start -- <command>" or
"node src/server/cli.ts <command>".`;
}

// Runs the command line `argv` (the arguments after the program's name).
export async function runCli(argv: string[], io: CliIo): Promise<CliOutcome> {
  const [first, ...rest] = argv;
  try {
    if (first === '--help' || first === '-h') return await COMMANDS.help.run([], io);
    if (first === '--version' || first === '-v') return await COMMANDS.version.run([], io);
    if (first === undefined || first.startsWith('-')) return await COMMANDS.start.run(argv, io);
    if (Object.hasOwn(COMMANDS, first)) return await COMMANDS[first].run(rest, io);
    return await COMMANDS.help.run([first], io);
  } catch (e) {
    if (e instanceof InvalidSettingsError) {
      println(io.stderr, e.message);
      println(io.stderr, `Run "uswarm help ${Object.hasOwn(COMMANDS, first ?? '') ? first : 'start'}" for the options.`);
      return 1;
    }
    if (e instanceof NodeClientError) {
      println(io.stderr, e.message);
      return 1;
    }
    throw e;
  }
}
