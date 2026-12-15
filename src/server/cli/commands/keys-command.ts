// `uswarm keys`: the API keys of a running node's keyed listener (`api_listen`). Lists them,
// creates one, printing its secret this once, and revokes one.
import { formatCredits, typedCount, typedCredits } from '../../../shared/economy/money.ts';
import { clientFor, CliUsageError, NODE_OPTIONS, NODE_OPTIONS_USAGE, parseOptions, println, styleOf } from '../cli-command.ts';
import type { CliCommand } from '../cli-command.ts';
import { columns } from '../terminal-style.ts';
import type { TerminalStyle } from '../terminal-style.ts';

const KEYS_USAGE = `Usage: uswarm keys list [--url <url>] [--json]
       uswarm keys create <name> [--models <a,b>] [--rpm <n>] [--tokens-per-day <n>]
                                 [--max-price-per-million <points>]
       uswarm keys revoke <id>

The API keys of the node's keyed listener, which serves the OpenAI and Anthropic routes to
whoever holds a key (the api_listen setting says where it listens).

  list              Every key: its id, name, the start of the key, whether it is revoked, its
                    limits and what it used today
  create <name>     Make a key. The key goes to stdout this once and is never shown again: the
                    node keeps only its hash. Limits, each optional:
    --models <a,b>                The only models a request may name, written exactly
    --rpm <n>                     Requests let in per minute
    --tokens-per-day <n>          Tokens read and written per UTC day (e.g. 200000 or 200k)
    --max-price-per-million <n>   Most Swarm Points per million tokens a peer may ask for this key (e.g. 200)
  revoke <id>       Revoke a key at once, for good

${NODE_OPTIONS_USAGE}`;

// A key's limits in a few words: "20 rpm, 200,000 tokens a day, 2 models".
export function describeLimits(limits: any = {}): string {
  const parts = [
    limits.requests_per_minute != null && `${limits.requests_per_minute} rpm`,
    limits.tokens_per_day != null && `${limits.tokens_per_day.toLocaleString('en-US')} tokens a day`,
    limits.max_price_per_million != null && `at most ${formatCredits(limits.max_price_per_million)} points per million`,
    limits.models != null && `only ${limits.models.join(', ')}`,
  ].filter(Boolean);
  return parts.length ? parts.join(', ') : 'none';
}

function renderKeys(keys: any[], style: TerminalStyle): string {
  if (!keys.length) return style.dim('No API keys yet: make one with "uswarm keys create <name>".');
  const rows = keys.map(k => [
    k.id,
    k.name,
    k.prefix ?? '',
    k.revoked ? style.bad('revoked') : style.good('active'),
    describeLimits(k.limits),
    `${k.today?.requests ?? 0} requests, ${((k.today?.prompt_tokens ?? 0) + (k.today?.completion_tokens ?? 0)).toLocaleString('en-US')} tokens`,
  ]);
  return columns([['ID', 'NAME', 'KEY', 'STATE', 'LIMITS', 'TODAY'].map(h => style.dim(h)), ...rows]);
}

// The limits `keys create` asks for, from its options; only those given.
export function limitsFrom(values: Record<string, any>): Record<string, unknown> {
  const limits: Record<string, unknown> = {};
  const count = (option: string, setting: string) => {
    if (values[option] === undefined) return;
    const n = typedCount(values[option]);
    if (!n) throw new CliUsageError(`--${option} must be a whole number, 1 or more, such as 20 or 200k`);
    limits[setting] = n;
  };
  count('rpm', 'requests_per_minute');
  count('tokens-per-day', 'tokens_per_day');
  if (values['max-price-per-million'] !== undefined) {
    const units = typedCredits(values['max-price-per-million']);
    if (!units) throw new CliUsageError('--max-price-per-million must be an amount of Swarm Points above 0, such as 200, 0.5 or 1.5k, of at most four decimals');
    limits.max_price_per_million = units;
  }
  if (values.models !== undefined) {
    const models = String(values.models).split(',').map(m => m.trim()).filter(Boolean);
    if (!models.length) throw new CliUsageError('--models must name at least one model');
    limits.models = models;
  }
  return limits;
}

export const keysCommand: CliCommand = {
  summary: 'List, create and revoke the API keys of a running node\'s keyed listener',
  usage: KEYS_USAGE,
  async run(args, io) {
    const { values, positionals } = parseOptions(args, {
      ...NODE_OPTIONS,
      models: { type: 'string' },
      rpm: { type: 'string' },
      'tokens-per-day': { type: 'string' },
      'max-price-per-million': { type: 'string' },
    }, true);
    if (values.help) {
      println(io.stdout, KEYS_USAGE);
      return 0;
    }
    const [action, target, ...extra] = positionals as string[];
    if (!['list', 'create', 'revoke'].includes(action)) throw new CliUsageError(action ? `There is no "keys ${action}": use list, create or revoke` : 'Say what to do: keys list, keys create <name> or keys revoke <id>');
    if (extra.length || (action === 'list' ? target !== undefined : !target)) throw new CliUsageError(action === 'list' ? '"keys list" takes no argument' : action === 'create' ? '"keys create" takes one name' : '"keys revoke" takes one key id');
    const limitOptions = ['models', 'rpm', 'tokens-per-day', 'max-price-per-million'].filter(o => values[o] !== undefined);
    if (action !== 'create' && limitOptions.length) throw new CliUsageError(`--${limitOptions[0]} goes with "keys create" only`);
    const client = clientFor(values.url as string, io);
    const style = styleOf(io.stdout, io);

    if (action === 'list') {
      const keys = (await client.state()).api_keys?.keys ?? [];
      println(io.stdout, values.json ? JSON.stringify(keys, null, 2) : renderKeys(keys, style));
      return 0;
    }
    if (action === 'create') {
      const created = await client.createKey(target, limitsFrom(values));
      if (values.json) {
        println(io.stdout, JSON.stringify(created, null, 2));
      } else {
        // The key alone on stdout, so that KEY=$(uswarm keys create alice) holds it; the rest to stderr.
        println(io.stdout, created.key);
        println(io.stderr, styleOf(io.stderr, io).warn(`This is the only time key "${target}" (id ${created.id}) is shown: store it now. The node keeps only its hash.`));
      }
      return 0;
    }
    await client.revokeKey(target);
    println(io.stdout, values.json ? JSON.stringify({ id: target, revoked: true }, null, 2) : `Revoked key ${target}. It opens nothing from now on.`);
    return 0;
  },
};
