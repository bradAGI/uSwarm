// The node's log: lines at four levels (error, warn, info, debug), as text or as JSON, written to
// stderr, since stdout carries `uswarm start`'s `ready` line for programs. A line is written as
// `console` would write its arguments (`log.warn('[p2p] could not reach', id)`); a message that
// starts with `[scope]` names its scope, which a JSON line carries as `scope`. `child(fields)`
// adds fields to every line, such as the `request_id` of the request a line is about.
//
// Each node logs through the logger `startApp({ logger })` was given, or a default one (info,
// text): `runWithLogger` makes it the current logger for everything the node starts, and `log`,
// which every module imports, writes through whichever logger is current where it is called.
// Several nodes in one process (the tests) so keep their own loggers.
//
// Never log what a key, a token or a URL that can carry a key is, nor the text the content check
// judges; errors from viem by their `shortMessage` only (AGENTS.md).
import { AsyncLocalStorage } from 'node:async_hooks';
import { formatWithOptions } from 'node:util';

export const LOG_LEVELS = ['error', 'warn', 'info', 'debug'] as const;
export const LOG_FORMATS = ['text', 'json'] as const;
export type LogLevel = typeof LOG_LEVELS[number];
export type LogFormat = typeof LOG_FORMATS[number];

export interface Logger {
  readonly level: LogLevel;
  error(message: unknown, ...rest: unknown[]): void;
  warn(message: unknown, ...rest: unknown[]): void;
  info(message: unknown, ...rest: unknown[]): void;
  debug(message: unknown, ...rest: unknown[]): void;
  child(fields: Record<string, unknown>): Logger;
}

export interface LoggerOptions {
  level?: LogLevel;
  format?: LogFormat;
  // Where each line goes, newline included: stderr unless given (a test gives an array's push).
  write?: (line: string) => void;
  fields?: Record<string, unknown>;
}

const SCOPED = /^\[([^\]\n]{1,40})\] ?/;
const serializedError = (e: Error) => ({
  name: e.name,
  message: e.message,
  ...((e as { code?: unknown }).code !== undefined && { code: (e as { code?: unknown }).code }),
  ...(e.stack && { stack: e.stack }),
});

function textLine(level: LogLevel, parts: unknown[], fields: Record<string, unknown>) {
  const text = formatWithOptions({ colors: false, depth: 4 }, ...parts);
  const extra = Object.entries(fields).map(([key, value]) => ` ${key}=${typeof value === 'string' ? value : JSON.stringify(value)}`).join('');
  return `${level} ${text}${extra}\n`;
}

function jsonLine(level: LogLevel, parts: unknown[], fields: Record<string, unknown>) {
  const errors = parts.filter(part => part instanceof Error) as Error[];
  let text = formatWithOptions({ colors: false, depth: 4, breakLength: Infinity }, ...parts.map(part => (part instanceof Error ? part.message : part)));
  const scope = text.match(SCOPED)?.[1];
  if (scope !== undefined) text = text.replace(SCOPED, '');
  const line = {
    time: new Date().toISOString(),
    level,
    ...(scope !== undefined && { scope }),
    msg: text,
    ...fields,
    ...(errors.length === 1 && { err: serializedError(errors[0]) }),
    ...(errors.length > 1 && { errs: errors.map(serializedError) }),
  };
  return `${JSON.stringify(line)}\n`;
}

export function createLogger({ level = 'info', format = 'text', write = line => process.stderr.write(line), fields = {} }: LoggerOptions = {}): Logger {
  if (!LOG_LEVELS.includes(level)) throw new TypeError(`level must be one of: ${LOG_LEVELS.join(', ')}`);
  if (!LOG_FORMATS.includes(format)) throw new TypeError(`format must be one of: ${LOG_FORMATS.join(', ')}`);
  const most = LOG_LEVELS.indexOf(level);
  const line = format === 'json' ? jsonLine : textLine;
  const at = (lineLevel: LogLevel) => (...parts: unknown[]) => {
    if (LOG_LEVELS.indexOf(lineLevel) <= most) write(line(lineLevel, parts, fields));
  };
  return {
    level,
    error: at('error'),
    warn: at('warn'),
    info: at('info'),
    debug: at('debug'),
    child: more => createLogger({ level, format, write, fields: { ...fields, ...more } }),
  };
}

let fallback: Logger = createLogger();
const current = new AsyncLocalStorage<Logger>();

// The logger lines are written through here: the one `runWithLogger` set, else the default.
export const currentLogger = (): Logger => current.getStore() ?? fallback;

// Runs `fn` with `logger` as the current logger, for everything it starts, timers and sockets included.
export const runWithLogger = <T>(logger: Logger, fn: () => T): T => current.run(logger, fn);

// The logger every module writes through, resolved where each line is written.
export const log: Logger = {
  get level() {
    return currentLogger().level;
  },
  error: (...parts) => currentLogger().error(...parts),
  warn: (...parts) => currentLogger().warn(...parts),
  info: (...parts) => currentLogger().info(...parts),
  debug: (...parts) => currentLogger().debug(...parts),
  child: fields => currentLogger().child(fields),
};

// The logger used where no node set one: the command line's own before a node starts, a test's.
export function setDefaultLogger(logger: Logger) {
  fallback = logger;
}
