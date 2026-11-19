import { mkdir } from 'node:fs/promises';
import { join } from 'node:path';

import { EngineRegistry } from './engines.js';
import { createHttpServer } from './http.js';
import { loadOrCreateIdentity } from './identity-store.js';
import { Ledger } from './ledger.js';
import { PeerNetwork } from './peers.js';
import { SettingsStore } from './settings.js';
import { SharingGate } from './sharing.js';
import { Sidecar } from './sidecar.js';

// Starts a node: its engines, its place in the swarm and its local HTTP server.
// `settings` are saved over the stored ones first. `shell` is what a desktop app around the node
// offers it, and is absent for a node on its own:
//   version           the app's version
//   idleSeconds()     how long keyboard and mouse have been untouched
//   onBattery()       whether the machine runs on its battery
//   updates()         { status, version } of the app's own updater
//   setLoginItem(on)  registers the app to start at login; absent where that cannot be done
// The shell calls `sidecar.shellChanged()` when any of what it reports may have changed.
// Resolves to { sidecar, url, close }.
export async function startSidecar({ dataDir, port, host = '127.0.0.1', settings: initial = {}, apiKey, shell = null }) {
  await mkdir(dataDir, { recursive: true });
  const identity = await loadOrCreateIdentity(join(dataDir, 'identity.json'));
  const settings = await SettingsStore.open(join(dataDir, 'settings.json'));
  if (Object.keys(initial).length) await settings.update(initial);
  const ledger = await Ledger.open(join(dataDir, 'ledger.json'));
  const registry = new EngineRegistry(apiKey);
  const network = new PeerNetwork({ identity, settings, registry, ledger });
  const sharing = new SharingGate(settings, shell);
  network.admits = () => sharing.admits();
  const sidecar = new Sidecar({ identity, settings, ledger, registry, network, sharing, shell });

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
