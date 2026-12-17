// `uswarm config`: reads and changes a running node's settings through its HTTP API, one at a
// time. Values are as `settings.json` and the API hold them (amounts of credit in base units).
// Secrets are never shown: the state leaves engine keys out (only whether an engine has one),
// and a secret is set from stdin, never from an argument that every user
// of the machine could read.
import { clientFor, CliUsageError, NODE_OPTIONS, NODE_OPTIONS_USAGE, parseOptions, println, readAll, styleOf } from '../cli-command.ts';
import type { CliCommand } from '../cli-command.ts';
import { columns } from '../terminal-style.ts';
import type { TerminalStyle } from '../terminal-style.ts';

// Settings that hold a secret: set only from stdin.
const SECRET_SETTINGS = new Set(['engine_keys', 'hf_token']);
// How an engine's key is shown: that there is one, never what it is.
const KEY_SHOWN = '(set)';

const CONFIG_USAGE = `Usage: uswarm config list [--url <url>] [--json]
       uswarm config get <key> [--url <url>] [--json]
       uswarm config set <key> <value> [--url <url>] [--json]
       uswarm config set <key> - < file

Reads and changes the settings of a running node, as the page does. Every setting is in
docs/16-settings.md; amounts of Swarm Points are whole base units (10,000 per point), as the node
keeps them.

  list              Every setting and its value
  get <key>         One setting's value: text as it is, anything else as JSON
  set <key> <value> Change one setting. The value is read as JSON when it is JSON (5, true,
                    ["a","b"], {"x":1}), and as text otherwise: '"123"' is the text 123. With -,
                    the value is read from stdin, which is the only way to set engine_keys
                    and hf_token.
                    The node checks the change and refuses it whole, naming
                    the setting at fault

${NODE_OPTIONS_USAGE}`;

// The settings as the command shows them: the state's own, with each engine that has a key named
// in `engine_keys`, never with the key.
export function shownSettings(state: any): Record<string, unknown> {
  const keyed = (state.engines ?? []).filter(e => e.has_key).map(e => [e.url, KEY_SHOWN]);
  return { ...state.settings, engine_keys: Object.fromEntries(keyed), hf_token: state.has_hf_token ? KEY_SHOWN : '' };
}

// A value as one line of text: JSON, so that text, numbers and lists read apart.
const asText = (value: unknown) => JSON.stringify(value) ?? 'null';

function renderSettings(settings: Record<string, unknown>, style: TerminalStyle): string {
  const rows = Object.keys(settings).sort().map(key => [key, asText(settings[key])]);
  return columns([[style.dim('SETTING'), style.dim('VALUE')], ...rows]);
}

// What `config set` sends for a value typed on the command line.
export function typedValue(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return text;
  }
}

export const configCommand: CliCommand = {
  summary: 'Read and change a running node\'s settings, one at a time',
  usage: CONFIG_USAGE,
  async run(args, io) {
    const { values, positionals } = parseOptions(args, NODE_OPTIONS, true);
    if (values.help) {
      println(io.stdout, CONFIG_USAGE);
      return 0;
    }
    const [action, key, value, ...extra] = positionals as string[];
    const wanted = { list: 0, get: 1, set: 2 }[action];
    if (wanted === undefined) throw new CliUsageError(action ? `There is no "config ${action}": use list, get or set` : 'Say what to do: config list, config get <key> or config set <key> <value>');
    const given = [key, value].filter(v => v !== undefined).length;
    if (given !== wanted || extra.length) throw new CliUsageError(action === 'list' ? '"config list" takes no argument' : action === 'get' ? '"config get" takes one setting' : '"config set" takes a setting and its value');
    const client = clientFor(values.url as string, io);
    const style = styleOf(io.stdout, io);

    if (action === 'set') {
      if (SECRET_SETTINGS.has(key) && value !== '-') throw new CliUsageError(`${key} can hold a secret: give it on stdin, "uswarm config set ${key} -", never as an argument`);
      const typed = value === '-' && !io.stdin.isTTY ? (await readAll(io.stdin)).trim() : value;
      if (typed === '-') throw new CliUsageError(`Pipe the value in: uswarm config set ${key} - < file`);
      const state = await client.updateSettings({ [key]: typedValue(typed) });
      const now = shownSettings(state)[key];
      println(io.stdout, values.json ? JSON.stringify({ [key]: now ?? null }, null, 2) : `${key} = ${asText(now)}`);
      return 0;
    }

    const settings = shownSettings(await client.state());
    if (action === 'list') {
      println(io.stdout, values.json ? JSON.stringify(settings, null, 2) : renderSettings(settings, style));
      return 0;
    }
    if (!Object.hasOwn(settings, key)) throw new CliUsageError(`There is no setting "${key}": "uswarm config list" names them all`);
    // Text alone, unquoted, so that $(uswarm config get nickname) is the name itself.
    const shown = settings[key];
    println(io.stdout, values.json ? JSON.stringify(shown, null, 2) : typeof shown === 'string' ? shown : asText(shown));
    return 0;
  },
};
