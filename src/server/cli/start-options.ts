// What `uswarm start` and the environment ask of a node: `readStartOptions` turns them into
// `startApp`'s options, and refuses what it cannot read with an InvalidSettingsError.
import { parseArgs } from 'node:util';

import { typedCredits } from '../../shared/economy/money.ts';
import { defaultDataDir } from '../config/data-dir.ts';
import { envName, envOf } from '../config/env.ts';
import { InvalidSettingsError } from '../config/settings-store.ts';
import { LOG_FORMATS, LOG_LEVELS } from '../core/logger.ts';
import type { LogFormat, LogLevel } from '../core/logger.ts';

export const DEFAULT_PORT = 8000;
export const START_USAGE = `Usage: uswarm start [options]

Runs a node: the page and the OpenAI and Anthropic APIs on this machine, the engines behind them,
and the node's place in the swarm. Options given here are saved as settings; the page changes
the same values. Every switch has a --no- form that turns it off again.

Engines and sharing
  --engine <url>                OpenAI-compatible base URL of an inference server; repeat for more, e.g.
                                http://localhost:11434/v1 (Ollama), http://localhost:8080/v1 (llama-server,
                                MLX), http://localhost:8001/v1 (vLLM started with --port 8001)
  --share <model>               A model, named as its engine reports it, to offer to peers; repeat for more.
                                A model is private until it is shared here or in the Models list
  --share-new-models            Share each model an engine lists for the first time when its license is
                                known to allow that; models listed before are left as they are
  --moderation-model <model>    Safety model on one of the engines that judges every peer request
                                ("" for none)
  --peer-images                 Serve peers' requests that carry images, which the built-in check cannot read
  --no-license-lookup           Never ask huggingface.co for the license of a model whose card is not on
                                this device. Asking sends the repository's name and revision, nothing else

Serving peers
  --nickname <name>             Name shown to peers
  --lend-gpu <mode>             Lend this machine's GPU to GPU Pools: off, own (your paired devices
                                only), friends (paired devices and private groups), or public
                                (friends plus any public peer)
  --max-tokens <n>              Most tokens a single peer request may generate
  --max-concurrent <n>          Most peer requests served at once; further ones are refused as busy
  --spot-check-every <n>        Check a peer against another copy of the model about once in this many
                                requests to the network (0 for never); each check is billed like a request

Swarm Points and rates
  --newcomer-credit <n>         Starter Swarm Points a peer gets with nothing behind it (e.g. 0.2): how far its
                                standing may go below zero
  --receipt-credit-cap <n>      Most extra Swarm Points a peer gets at a time for work it did for others,
                                which this node knows only from receipts
  --newcomer-credit-budget <n>  Most Swarm Points all peers together may owe with nothing behind it; past
                                it, newcomers get no starter allowance
  --price-floor <x>             Lowest rate asked for a model, as a multiple of its base rate
  --price-ceiling <x>           Highest rate demand may push a model to, as a multiple of its base rate
  --max-price <x>               Most this node spends with a peer, as a multiple of what the other peers serving
                                the same model typically ask (or of the rate its size suggests)
  --price-cap-per-million <n>   Most Swarm Points this node spends per million tokens, read or written,
                                whatever the model (e.g. 2000 or 2k)

Network
  --no-public-network           Stay out of the public network: announce only to this node's private
                                groups and refuse every peer that is not a member
  --nostr-relays <a,b>          Nostr relays where nodes find each other ("" to use none)
  --dht-bootstrap <a,b>         Entry points to the BitTorrent DHT, each host:port ("" to stay out of it)
  --iroh-relays <a,b>           iroh relays that help nodes connect ("" for direct connections only)

This node's server
  --port <n>                    Port for the page and the API (default: ${DEFAULT_PORT}; 0 picks a free one)
  --host <address>              Interface to listen on (default: 127.0.0.1). Beyond loopback, other
                                machines need the control token the node prints at start
  --api-listen <host:port>      Also serve the inference API alone, to holders of this node's API keys,
                                on this address ("" for none). It does not encrypt: put TLS in front of it
  --data-dir <dir>              Where the identity, settings, ledger and receipts are kept
                                (default: ~/.uswarm)

Logging (to stderr; stdout carries only the ready line or the banner)
  --log-level <level>           error, warn, info or debug (default: info). debug adds a line per
                                HTTP request, with its request id
  --log-format <format>         text, or json for one JSON object per line (default: text)

Units and secrets
  Swarm Points are given in points, to four decimals at most (0.0001), with k, M, B or T for thousands and
  up (2k), and kept in base units, 10,000 per point. An engine's key is given in the environment,
  because a command line is visible to every user of the machine:
  USWARM_ENGINE_KEYS="<engine url>=<key> ..." sets the key of each engine named, which must be one
  of the engines. Each key is sent to its own engine only. USWARM_HF_TOKEN="<token>" sets the
  Hugging Face token gated repositories need, sent to huggingface.co only.`;

// The environment variable that carries engines' keys (envOf's name), and what separates an engine's URL from its key.
export const ENGINE_KEYS = 'ENGINE_KEYS';
const ENGINE_KEYS_VARIABLE = envName(ENGINE_KEYS);
const KEY_SEPARATOR = '=';
// The environment variable that carries the owner's Hugging Face token (envOf's name).
export const HF_TOKEN = 'HF_TOKEN';

// The engine keys given in the environment, as the `engine_keys` setting takes them. A bad
// entry is reported without its text, which may be a key.
function engineKeysFrom(value) {
  const entries = value.split(/\s+/).filter(Boolean).map(entry => {
    const at = entry.indexOf(KEY_SEPARATOR);
    if (at < 1) throw new InvalidSettingsError({ engine_keys: `Each entry of ${ENGINE_KEYS_VARIABLE} must be <engine url>${KEY_SEPARATOR}<key>` });
    return [entry.slice(0, at), entry.slice(at + 1)];
  });
  return Object.fromEntries(entries);
}

// The base units of the credits given on the command line, or undefined when none were.
function creditsFrom(setting, text) {
  if (text === undefined) return undefined;
  const credits = typedCredits(text);
  if (credits === null) throw new InvalidSettingsError({ [setting]: 'Must be an amount of Swarm Points, such as 2000, 0.2 or 1.5k, of at most four decimals' });
  return credits;
}

// A number given on the command line, or undefined when it was not given. Only plain decimal
// digits are taken: Number() alone would also take "", " 5", "0x10" and "1e3".
function numberFrom(setting, text, { whole = false } = {}) {
  if (text === undefined) return undefined;
  if (!(whole ? /^\d+$/ : /^\d+(?:\.\d+)?$/).test(text)) {
    throw new InvalidSettingsError({ [setting]: whole ? 'Must be a whole number, such as 4' : 'Must be a number, such as 4 or 1.5' });
  }
  return Number(text);
}

// Maps `--lend-gpu off|own|friends|public` to `pipeline_own_helper`, `pipeline_helper` and `pipeline_public_helper`.
function lendGpuFrom(text: string | undefined) {
  if (text === undefined) return {};
  const mode = text.trim().toLowerCase();
  if (mode === 'off') return { pipeline_own_helper: false, pipeline_helper: false, pipeline_public_helper: false };
  if (mode === 'own') return { pipeline_own_helper: true, pipeline_helper: false, pipeline_public_helper: false };
  if (mode === 'friends') return { pipeline_own_helper: true, pipeline_helper: true, pipeline_public_helper: false };
  if (mode === 'public') return { pipeline_own_helper: true, pipeline_helper: true, pipeline_public_helper: true };
  throw new InvalidSettingsError({ lend_gpu: 'Must be one of: off, own, friends, public' });
}

// `args` and `env` default to this process's own. `help` is true when the usage was asked for.
export function readStartOptions({ args = process.argv.slice(2), env = process.env }: { args?: string[]; env?: Record<string, string | undefined> } = {}) {
  const { values } = parseArgs({
    args,
    // Every switch also has a --no- form, so a saved choice can be undone from the command line.
    allowNegative: true,
    options: {
      engine: { type: 'string', multiple: true },
      share: { type: 'string', multiple: true },
      'share-new-models': { type: 'boolean' },
      port: { type: 'string', default: String(DEFAULT_PORT) },
      host: { type: 'string', default: '127.0.0.1' },
      'api-listen': { type: 'string' },
      nickname: { type: 'string' },
      'lend-gpu': { type: 'string' },
      'max-tokens': { type: 'string' },
      'max-concurrent': { type: 'string' },
      'newcomer-credit': { type: 'string' },
      'receipt-credit-cap': { type: 'string' },
      'newcomer-credit-budget': { type: 'string' },
      'moderation-model': { type: 'string' },
      'license-lookup': { type: 'boolean' },
      'peer-images': { type: 'boolean' },
      'price-floor': { type: 'string' },
      'price-ceiling': { type: 'string' },
      'max-price': { type: 'string' },
      'price-cap-per-million': { type: 'string' },
      'spot-check-every': { type: 'string' },
      'public-network': { type: 'boolean' },
      'nostr-relays': { type: 'string' },
      'dht-bootstrap': { type: 'string' },
      'iroh-relays': { type: 'string' },
      'data-dir': { type: 'string' },
      'log-level': { type: 'string' },
      'log-format': { type: 'string' },
      help: { type: 'boolean', default: false },
    },
  });
  if (values.help) return { help: true as const };
  const given = {
    engines: values.engine,
    shared_models: values.share,
    // Each switch, left out, leaves the stored choice standing.
    share_new_models: values['share-new-models'],
    nickname: values.nickname,
    ...lendGpuFrom(values['lend-gpu']),
    api_listen: values['api-listen'],
    max_tokens: numberFrom('max_tokens', values['max-tokens'], { whole: true }),
    max_concurrent: numberFrom('max_concurrent', values['max-concurrent'], { whole: true }),
    newcomer_credit: creditsFrom('newcomer_credit', values['newcomer-credit']),
    receipt_credit_cap: creditsFrom('receipt_credit_cap', values['receipt-credit-cap']),
    newcomer_credit_budget: creditsFrom('newcomer_credit_budget', values['newcomer-credit-budget']),
    moderation_model: values['moderation-model'],
    license_lookup: values['license-lookup'],
    peer_images: values['peer-images'],
    price_floor: numberFrom('price_floor', values['price-floor']),
    price_ceiling: numberFrom('price_ceiling', values['price-ceiling']),
    max_price: numberFrom('max_price', values['max-price']),
    price_cap_per_million: creditsFrom('price_cap_per_million', values['price-cap-per-million']),
    spot_check_every: numberFrom('spot_check_every', values['spot-check-every'], { whole: true }),
    public_network: values['public-network'],
    nostr_relays: values['nostr-relays']?.split(',').filter(Boolean),
    dht_bootstrap: values['dht-bootstrap']?.split(',').filter(Boolean),
    iroh_relays: values['iroh-relays']?.split(',').filter(Boolean),
    // Set but empty, the variable names no keys, and the saved ones stand.
    engine_keys: envOf(ENGINE_KEYS, env)?.trim() ? engineKeysFrom(envOf(ENGINE_KEYS, env)) : undefined,
    // Likewise, set but empty, the saved token stands.
    hf_token: envOf(HF_TOKEN, env)?.trim() || undefined,
  };
  const port = Number(values.port);
  if (!/^\d+$/.test(values.port) || !Number.isInteger(port) || port < 0 || port > 65535) {
    throw new InvalidSettingsError({ port: 'Must be an integer from 0 to 65535' });
  }
  const logLevel = values['log-level'] as LogLevel | undefined;
  if (logLevel !== undefined && !LOG_LEVELS.includes(logLevel)) throw new InvalidSettingsError({ log_level: `Must be one of: ${LOG_LEVELS.join(', ')}` });
  const logFormat = values['log-format'] as LogFormat | undefined;
  if (logFormat !== undefined && !LOG_FORMATS.includes(logFormat)) throw new InvalidSettingsError({ log_format: `Must be one of: ${LOG_FORMATS.join(', ')}` });
  return {
    help: false as const,
    dataDir: values['data-dir'] ?? defaultDataDir(),
    // Only the default directory takes over the one of the earlier name (src/server/config/data-dir.ts).
    dataDirGiven: values['data-dir'] !== undefined,
    port,
    host: values.host,
    // How the node logs, only when asked: the default is info, as text.
    ...(logLevel !== undefined && { logLevel }),
    ...(logFormat !== undefined && { logFormat }),
    settings: Object.fromEntries(Object.entries(given).filter(([, value]) => value !== undefined)),
  };
}

