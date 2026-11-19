import { mkdir } from 'node:fs/promises';
import { join } from 'node:path';

import { OLLAMA_URL } from './detect.js';
import { EngineRegistry } from './engines.js';
import { createHttpServer } from './http.js';
import { loadOrCreateIdentity } from './identity-store.js';
import { Ledger } from './ledger.js';
import { PeerNetwork } from './peers.js';
import { SettingsStore } from './settings.js';
import { Sidecar } from './sidecar.js';
import { Starter } from './starter.js';

// Starts a node: its engines, its place in the swarm and its local HTTP server.
// `settings` are saved over the stored ones first. `ollamaUrl` is where a starter model is
// fetched through Ollama. Resolves to { sidecar, url, close }.
export async function startSidecar({ dataDir, port, host = '127.0.0.1', settings: initial = {}, apiKey, ollamaUrl = OLLAMA_URL }) {
  await mkdir(dataDir, { recursive: true });
  const identity = await loadOrCreateIdentity(join(dataDir, 'identity.json'));
  const settings = await SettingsStore.open(join(dataDir, 'settings.json'));
  if (Object.keys(initial).length) await settings.update(initial);
  const ledger = await Ledger.open(join(dataDir, 'ledger.json'));
  const registry = new EngineRegistry(apiKey);
  const network = new PeerNetwork({ identity, settings, registry, ledger });
  const starter = new Starter({ engineUrl: ollamaUrl });
  const sidecar = new Sidecar({ identity, settings, ledger, registry, network, starter });

  await registry.refresh(settings.get('engines'));
  await network.start();
  const server = createHttpServer(sidecar);
  await new Promise((resolve, reject) => server.once('error', reject).listen(port, host, resolve));
  let closing = null;
  const shutDown = async () => {
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
    await sidecar.stop();
  };
  return {
    sidecar,
    url: `http://localhost:${server.address().port}`,
    // Safe to call more than once: every caller waits for the same shutdown.
    close: () => (closing ??= shutDown()),
  };
}
