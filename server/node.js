#!/usr/bin/env node
// Headless Sidecar peer: joins the swarm and serves one model from any
// OpenAI-compatible inference server, with no browser involved.
import { createHash } from 'node:crypto';
import { mkdir } from 'node:fs/promises';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { parseArgs } from 'node:util';

import WebTorrent from 'webtorrent';

import { joinBeacon } from '../lib/beacon.js';
import { DEFAULT_REFUSE_THRESHOLD } from '../lib/credits.js';
import { BEACON_CONTENT, BEACON_NAME, DEFAULT_TRACKERS, ICE_SERVERS } from '../lib/network.js';
import { loadOrCreateIdentity } from './identity-store.js';
import { Ledger } from './ledger.js';
import { createProviderWire } from './provider.js';
import { seedModelFile } from './seeder.js';
import { Upstream } from './upstream.js';

const BYTES_PER_GB = 1e9;
const USAGE = `Usage: node server/node.js --upstream <url> --model <name> [options]

  --upstream <url>         OpenAI-compatible base URL, e.g. http://localhost:11434/v1 (Ollama),
                           http://localhost:8000/v1 (vLLM), http://localhost:8080/v1 (llama-server)
  --model <name>           Model name as the inference server knows it
  --seed <file.gguf>       Also offer this model file for peers to download; repeat for more files
  --model-size-gb <n>      Model size, which sets credits per token (default: 0, i.e. 1 credit per token)
  --nickname <name>        Name shown to peers
  --max-tokens <n>         Most tokens a single peer request may generate (default: 2048)
  --refuse-threshold <n>   Stop serving a peer once its balance drops below this (default: ${DEFAULT_REFUSE_THRESHOLD})
  --trackers <a,b>         WebSocket trackers, comma separated (default: the app's public trackers)
  --data-dir <dir>         Where the identity key and ledger are kept (default: ~/.sidecar)

  SIDECAR_UPSTREAM_API_KEY is sent as a bearer token to the inference server when set.`;

function readOptions() {
  const { values } = parseArgs({
    options: {
      upstream: { type: 'string' },
      model: { type: 'string' },
      seed: { type: 'string', multiple: true, default: [] },
      'model-size-gb': { type: 'string', default: '0' },
      nickname: { type: 'string', default: '' },
      'max-tokens': { type: 'string', default: '2048' },
      'refuse-threshold': { type: 'string', default: String(DEFAULT_REFUSE_THRESHOLD) },
      trackers: { type: 'string', default: DEFAULT_TRACKERS.join(',') },
      'data-dir': { type: 'string', default: join(homedir(), '.sidecar') },
    },
  });
  const numbers = {
    modelSizeGb: Number(values['model-size-gb']),
    maxTokens: Number(values['max-tokens']),
    refuseThreshold: Number(values['refuse-threshold']),
  };
  const valid = values.upstream && values.model && numbers.modelSizeGb >= 0
    && Number.isInteger(numbers.maxTokens) && numbers.maxTokens > 0 && numbers.refuseThreshold < 0;
  if (!valid) throw new Error(USAGE);
  return { ...values, ...numbers, trackers: values.trackers.split(',').filter(Boolean) };
}

async function main() {
  const options = readOptions();
  await mkdir(options['data-dir'], { recursive: true });
  const identity = await loadOrCreateIdentity(join(options['data-dir'], 'identity.json'));
  const ledger = await Ledger.open(join(options['data-dir'], 'ledger.json'));
  const upstream = new Upstream({
    baseUrl: options.upstream,
    model: options.model,
    apiKey: process.env.SIDECAR_UPSTREAM_API_KEY,
  });
  await upstream.assertServesModel();

  // Peers only need an id that every node serving this model derives the same way.
  const model = {
    id: createHash('sha1').update(options.model).digest('hex'),
    name: options.model,
    sizeBytes: options.modelSizeGb * BYTES_PER_GB,
  };
  // One JSON object per line, so the output can be read by people and by programs.
  const report = event => console.log(JSON.stringify(event));

  const client = new WebTorrent({ dht: false, lsd: false, utp: false, tracker: { rtcConfig: { iceServers: ICE_SERVERS } } });
  client.on('error', e => console.error('[p2p]', e.message));
  const shared = [];
  for (const path of options.seed) shared.push(await seedModelFile(client, path, options.trackers));
  const beacon = Buffer.from(BEACON_CONTENT);
  beacon.name = BEACON_NAME;
  await joinBeacon(client, {
    input: beacon,
    trackers: options.trackers,
    Wire: createProviderWire({
      identity,
      upstream,
      ledger,
      model,
      shared,
      nickname: options.nickname,
      refuseThreshold: options.refuseThreshold,
      maxTokens: options.maxTokens,
      onServed: served => report({ event: 'served', ...served }),
    }),
  });
  report({
    event: 'ready',
    peer_id: identity.peerId,
    model_id: model.id,
    model: model.name,
    shared: shared.map(({ model_id, name }) => ({ model_id, name })),
  });
}

main().catch(e => {
  console.error(e.message);
  process.exit(1);
});
