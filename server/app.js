import { mkdir } from 'node:fs/promises';
import { join } from 'node:path';

import { OLLAMA_URL } from './detect.js';
import { EngineError, EngineRegistry } from './engines.js';
import { createHttpServer } from './http.js';
import { loadOrCreateIdentity } from './identity-store.js';
import { Ledger } from './ledger.js';
import { licenseOf, loadLicenseOverrides } from './licenses.js';
import { createModerator, loadBlockedTerms } from './moderation.js';
import { PeerNetwork } from './peers.js';
import { RememberedPeers } from './remembered-peers.js';
import { SettingsStore } from './settings.js';
import { Sidecar } from './sidecar.js';
import { Starter } from './starter.js';

// Enough for any supported verdict; a safety model answers in a few tokens.
const VERDICT_TOKENS = 16;

// Starts a node: its engines, its place in the swarm and its local HTTP server.
// `settings` are saved over the stored ones first. `ollamaUrl` is where a starter model is
// fetched through Ollama. Resolves to { sidecar, url, close }.
export async function startSidecar({ dataDir, port, host = '127.0.0.1', settings: initial = {}, apiKey, ollamaUrl = OLLAMA_URL }) {
  await mkdir(dataDir, { recursive: true });
  const identity = await loadOrCreateIdentity(join(dataDir, 'identity.json'));
  const settings = await SettingsStore.open(join(dataDir, 'settings.json'));
  if (Object.keys(initial).length) await settings.update(initial);
  const ledger = await Ledger.open(join(dataDir, 'ledger.json'));
  const remembered = await RememberedPeers.open(join(dataDir, 'peers.json'));
  const registry = new EngineRegistry(apiKey);
  // Both files are the owner's own statements, read once: a change takes effect when the node starts again.
  const licenseOverrides = await loadLicenseOverrides(join(dataDir, 'licenses.json'));
  const licenses = name => licenseOf(name, licenseOverrides);
  const moderator = createModerator({
    blockedTerms: await loadBlockedTerms(join(dataDir, 'blocked-terms.txt')),
    model: () => settings.get('moderation_model') || null,
    classify: async (model, messages) => {
      const local = registry.find(model);
      if (!local) throw new EngineError(`No engine serves the moderation model "${model}"`);
      return (await local.engine.chat(local.model.name, messages, VERDICT_TOKENS)).text;
    },
  });
  const network = new PeerNetwork({ identity, settings, registry, ledger, remembered, moderator, licenses });
  const starter = new Starter({ engineUrl: ollamaUrl });
  const sidecar = new Sidecar({ identity, settings, ledger, registry, network, moderator, licenses, starter });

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
