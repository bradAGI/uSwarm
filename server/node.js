#!/usr/bin/env node
// Runs a Sidecar node: the local page and API, the engines behind it, and its place in the swarm.
import { homedir } from 'node:os';
import { join } from 'node:path';
import { parseArgs } from 'node:util';

import { startSidecar } from './app.js';
import { InvalidSettings } from './settings.js';

const DEFAULT_PORT = 8000;
const USAGE = `Usage: node server/node.js [options]

  --engine <url>           OpenAI-compatible base URL of an inference server; repeat for more, e.g.
                           http://localhost:8000/v1 (vLLM), http://localhost:11434/v1 (Ollama),
                           http://localhost:8080/v1 (llama-server, MLX)
  --share <model>          Name of a model, as its engine reports it, to offer to peers; repeat for more.
                           A model is private until it is shared here or in the Models list
  --share-new-models       Share each model an engine lists for the first time when its license is known
                           to allow that. Models listed before are left as they are
  --port <n>               Port for the page and the API (default: ${DEFAULT_PORT}; 0 picks a free one)
  --host <address>         Interface to listen on (default: 127.0.0.1)
  --nickname <name>        Name shown to peers
  --max-tokens <n>         Most tokens a single peer request may generate
  --max-concurrent <n>     Most peer requests served at once; further ones are refused as busy
  --refuse-threshold=<n>   How far below zero a peer's balance may go with nothing behind it (a negative
                           number); its size is the credit a newcomer gets
  --unconfirmed-credit-cap <n>  Most extra credit a peer gets at a time for work it did for others, which
                           this node knows only from receipts
  --newcomer-budget <n>    Most all peers together may owe with nothing behind it; past it, newcomers
                           get no credit
  --no-license-lookup      Never ask huggingface.co for the license of a model whose card is not on this
                           device. Asking sends the repository's name and revision, and nothing else
  --moderation-model <m>   Safety model on one of the engines that judges every peer request ("" for none)
  --peer-images            Serve peers' requests that carry images, which the built-in check cannot read
  --price-floor <x>        Lowest price asked for a model, as a multiple of its base price
  --price-ceiling <x>      Highest price demand may push a model to, as a multiple of its base price
  --max-price <x>          Most this node pays a peer, as a multiple of what the other peers serving the
                           same model typically ask, or of the price the model's size suggests where it is the only one
  --max-price-per-million <n>  Most this node pays a peer in credits per million tokens, read or written, whatever the model
  --spot-check-every <n>   Check a peer against another copy of the model about once in this many
                           requests to the network (0 for never); each check is billed like a request
  --no-public-network      Stay out of the public network: announce only to this node's private groups
                           and refuse every peer that is not a member. Groups are made and joined in
                           the page, or through its API (/api/groups)
  --payment-price <n>      What 1,000 credits cost a peer that buys them, in base units of the payment
                           token (USDC: 1000000 is one dollar)
  --payment-facilitator <url>  Who settles the payments received: an x402 facilitator's URL, or "self"
  --payment-max-price <n>  Most this node pays for 1,000 credits, in base units
  --payment-max-per-payment <n>  Most this node pays at a time, in base units
  --payment-max-per-day <n>  Most this node pays in any 24 hours, in base units
  --nostr-relays <a,b>     Nostr relays where nodes find each other, comma separated ("" to use none)
  --dht-bootstrap <a,b>    Entry points to the BitTorrent DHT, where nodes also find each other, each as
                           host:port, comma separated ("" to stay out of the DHT)
  --iroh-relays <a,b>      iroh relays that help nodes connect, comma separated ("" for direct connections only)
  --data-dir <dir>         Where the identity key, settings, ledger, receipts and remembered peers are kept
                           (default: ~/.sidecar); the node also reads blocked-terms.txt, licenses.json and
                           sanctions.txt from it when it starts, and keeps its wallet and payment records there

  Options given here are saved as settings; the Settings page changes the same values.
  Payments are switched on in the page, or through its API, after the disclosure there is accepted;
  the RPC URL is set there too, because a command line is visible to every user of the machine.
  For the same reason an engine's bearer key is given in the environment, never as an option:
  SIDECAR_ENGINE_KEYS="<engine url>=<key> ..." (pairs separated by spaces) sets the key of each
  engine named, which must be one of the engines. Each key is sent to its own engine only.`;

// The environment variable that carries engines' keys, and what separates an engine's URL from its key.
const ENGINE_KEYS_VARIABLE = 'SIDECAR_ENGINE_KEYS';
const KEY_SEPARATOR = '=';

// The engine keys given in the environment, as the `engine_keys` setting takes them. A bad
// entry is reported without its text, which may be a key.
function engineKeysFrom(value) {
  const entries = value.split(/\s+/).filter(Boolean).map(entry => {
    const at = entry.indexOf(KEY_SEPARATOR);
    if (at < 1) throw new InvalidSettings({ engine_keys: `Each entry of ${ENGINE_KEYS_VARIABLE} must be <engine url>${KEY_SEPARATOR}<key>` });
    return [entry.slice(0, at), entry.slice(at + 1)];
  });
  return Object.fromEntries(entries);
}

function readOptions() {
  const { values } = parseArgs({
    options: {
      engine: { type: 'string', multiple: true },
      share: { type: 'string', multiple: true },
      'share-new-models': { type: 'boolean' },
      port: { type: 'string', default: String(DEFAULT_PORT) },
      host: { type: 'string', default: '127.0.0.1' },
      nickname: { type: 'string' },
      'max-tokens': { type: 'string' },
      'max-concurrent': { type: 'string' },
      'refuse-threshold': { type: 'string' },
      'unconfirmed-credit-cap': { type: 'string' },
      'newcomer-budget': { type: 'string' },
      'moderation-model': { type: 'string' },
      'no-license-lookup': { type: 'boolean' },
      'peer-images': { type: 'boolean' },
      'price-floor': { type: 'string' },
      'price-ceiling': { type: 'string' },
      'max-price': { type: 'string' },
      'max-price-per-million': { type: 'string' },
      'spot-check-every': { type: 'string' },
      'no-public-network': { type: 'boolean' },
      'payment-price': { type: 'string' },
      'payment-facilitator': { type: 'string' },
      'payment-max-price': { type: 'string' },
      'payment-max-per-payment': { type: 'string' },
      'payment-max-per-day': { type: 'string' },
      'nostr-relays': { type: 'string' },
      'dht-bootstrap': { type: 'string' },
      'iroh-relays': { type: 'string' },
      'data-dir': { type: 'string', default: join(homedir(), '.sidecar') },
      help: { type: 'boolean', default: false },
    },
  });
  if (values.help) {
    console.log(USAGE);
    process.exit(0);
  }
  const given = {
    engines: values.engine,
    shared_models: values.share,
    // Given, new models are shared as their licenses allow; left out, the stored choice stands.
    share_new_models: values['share-new-models'] ? true : undefined,
    nickname: values.nickname,
    max_tokens: values['max-tokens'] && Number(values['max-tokens']),
    max_concurrent: values['max-concurrent'] && Number(values['max-concurrent']),
    refuse_threshold: values['refuse-threshold'] && Number(values['refuse-threshold']),
    unconfirmed_credit_cap: values['unconfirmed-credit-cap'] && Number(values['unconfirmed-credit-cap']),
    newcomer_budget: values['newcomer-budget'] && Number(values['newcomer-budget']),
    moderation_model: values['moderation-model'],
    // Given, it turns lookups off; left out, the stored choice stands.
    license_lookup: values['no-license-lookup'] ? false : undefined,
    // Given, it lets images through; left out, the stored choice stands.
    peer_images: values['peer-images'] ? true : undefined,
    price_floor: values['price-floor'] && Number(values['price-floor']),
    price_ceiling: values['price-ceiling'] && Number(values['price-ceiling']),
    max_price: values['max-price'] && Number(values['max-price']),
    max_price_per_million: values['max-price-per-million'] && Number(values['max-price-per-million']),
    spot_check_every: values['spot-check-every'] && Number(values['spot-check-every']),
    // Given, it takes the node out of the public network; left out, the stored choice stands.
    public_network: values['no-public-network'] ? false : undefined,
    payment_price: values['payment-price'] && Number(values['payment-price']),
    payment_facilitator: values['payment-facilitator'],
    payment_max_price: values['payment-max-price'] && Number(values['payment-max-price']),
    payment_max_per_payment: values['payment-max-per-payment'] && Number(values['payment-max-per-payment']),
    payment_max_per_day: values['payment-max-per-day'] && Number(values['payment-max-per-day']),
    nostr_relays: values['nostr-relays']?.split(',').filter(Boolean),
    dht_bootstrap: values['dht-bootstrap']?.split(',').filter(Boolean),
    iroh_relays: values['iroh-relays']?.split(',').filter(Boolean),
    engine_keys: process.env[ENGINE_KEYS_VARIABLE] && engineKeysFrom(process.env[ENGINE_KEYS_VARIABLE]),
  };
  return {
    dataDir: values['data-dir'],
    port: Number(values.port),
    host: values.host,
    settings: Object.fromEntries(Object.entries(given).filter(([, value]) => value !== undefined)),
  };
}

async function main() {
  const node = await startSidecar(readOptions());
  // One JSON object on the first line, so a program that starts the node can find it.
  console.log(JSON.stringify({ event: 'ready', peer_id: node.sidecar.peerId, url: node.url }));
  console.log(`Sidecar is running. Open ${node.url}`);
  // Asked to stop, the node leaves its peers, finishes writing what it remembers of them, and stops
  // any Ollama it started, which must not outlive it.
  for (const signal of ['SIGINT', 'SIGTERM']) process.once(signal, () => node.close().then(() => process.exit(0)).catch(fail));
}

function fail(e) {
  console.error(e instanceof InvalidSettings ? `${e.message}\n\n${USAGE}` : e);
  process.exit(1);
}

main().catch(fail);
