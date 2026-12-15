#!/usr/bin/env node
// Runs a µSwarm node: the local page and API, the engines behind it, and its place in the swarm.
import { startApp } from './app.ts';
import { ENGINE_KEYS_VARIABLE, readCliOptions, USAGE } from './config/cli-options.ts';
import { InvalidSettingsError } from './config/settings-store.ts';

async function main() {
  const options = readCliOptions();
  // Scrub engine secrets from the environment so spawned child processes never inherit them.
  delete process.env[ENGINE_KEYS_VARIABLE];
  if (options.help !== false) {
    console.log(USAGE);
    return;
  }
  // Asked to stop, the node leaves its peers, finishes writing what it remembers of them, and stops
  // any Ollama it started, which must not outlive it. Asked during start, it stops as soon as it
  // has started; asked twice, it stops at once.
  let node = null;
  let stopping = false;
  const stop = () => node.close().then(() => process.exit(0)).catch(fail);
  for (const signal of ['SIGINT', 'SIGTERM']) {
    process.on(signal, () => {
      if (stopping) process.exit(130);
      stopping = true;
      if (node) stop();
    });
  }
  node = await startApp(options);
  if (stopping) return stop();
  // One JSON object on the first line, so a program that starts the node can find it.
  console.log(JSON.stringify({ event: 'ready', peer_id: node.sidecar.peerId, url: node.url }));
  console.log(`µSwarm is running. Open ${node.url}`);
}

function fail(e) {
  console.error(e instanceof InvalidSettingsError ? `${e.message}\n\n${USAGE}` : e);
  process.exit(1);
}

main().catch(fail);
