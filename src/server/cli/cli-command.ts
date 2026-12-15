// What every `uswarm` command is made of: where it reads and writes, the options shared by the
// commands that talk to a running node, and the small helpers they print and parse with. The
// commands themselves are in cli-commands.ts and commands/.
import { parseArgs } from 'node:util';

import { CONTROL_TOKEN_VARIABLE, DEFAULT_NODE_URL, NodeClient } from './node-client.ts';
import { terminalStyle } from './terminal-style.ts';
import type { TerminalStyle } from './terminal-style.ts';
import { UswarmError } from '../core/uswarm-error.ts';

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

export interface CliCommand {
  summary: string;
  usage: string;
  run(args: string[], io: CliIo): Promise<CliOutcome>;
}

// An argument or option a command could not use. The command line prints it with the command's
// help to read, and exits with 1.
export class CliUsageError extends UswarmError {
  static code = 'cli_usage' as const;
}

// The options every command that talks to a running node takes.
export const NODE_OPTIONS = {
  url: { type: 'string', default: DEFAULT_NODE_URL },
  json: { type: 'boolean', default: false },
  help: { type: 'boolean', short: 'h', default: false },
} as const;

export const NODE_OPTIONS_USAGE = `  --url <url>     The node to ask (default: ${DEFAULT_NODE_URL}; the desktop app's is
                  http://127.0.0.1:47600)
  --json          Print JSON instead of a summary, for scripts
  A node on another machine needs its control token, in ${CONTROL_TOKEN_VARIABLE}.`;

export const println = (out: CliOutput, text = '') => out.write(`${text}\n`);
export const styleOf = (out: CliOutput, io: CliIo): TerminalStyle => terminalStyle({ isTTY: Boolean(out.isTTY), env: io.env });
export const short = (id: string | null | undefined) => (id ? `${id.slice(0, 8)}…` : '');
export const clientFor = (url: string, io: CliIo) => new NodeClient(url, { token: io.env[CONTROL_TOKEN_VARIABLE] || null });

export function parseOptions(args: string[], options: Record<string, any>, allowPositionals = false) {
  try {
    return parseArgs({ args, options, allowPositionals, strict: true });
  } catch (e) {
    throw new CliUsageError(e.message);
  }
}

export async function readAll(stdin: CliIo['stdin']): Promise<string> {
  let text = '';
  for await (const chunk of stdin) text += chunk;
  return text;
}

// Asks a yes-or-no question on the terminal; only "y" or "yes" is a yes.
export async function confirmed(io: CliIo, question: string): Promise<boolean> {
  io.stderr.write(`${question} [y/N] `);
  let line = '';
  for await (const chunk of io.stdin) {
    line += chunk;
    if (line.includes('\n')) break;
  }
  return /^y(es)?$/i.test(line.split('\n')[0].trim());
}
