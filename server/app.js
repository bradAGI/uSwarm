import { mkdir } from 'node:fs/promises';
import { join } from 'node:path';

import { OLLAMA_URL } from './detect.js';
import { Accounting } from './accounting.js';
import { EngineError, EngineRegistry } from './engines.js';
import { HUB_URL } from './hf-hub.js';
import { createHttpServer } from './http.js';
import { loadOrCreateIdentity } from './identity-store.js';
import { Ledger } from './ledger.js';
import { ModelFacts } from './model-facts.js';
import { licenseOf, loadLicenseOverrides } from './licenses.js';
import { createModerator, loadBlockedTerms } from './moderation.js';
import { PeerNetwork } from './peers.js';
import { ReceiptStore } from './receipt-store.js';
import { RememberedPeers } from './remembered-peers.js';
import { SettingsStore } from './settings.js';
import { SharingGate } from './sharing.js';
import { Sidecar } from './sidecar.js';
import { Starter } from './starter.js';

// Enough for any supported verdict; a safety model answers in a few tokens.
const VERDICT_TOKENS = 16;

// Starts a node: its engines, its place in the swarm and its local HTTP server.
// `settings` are saved over the stored ones first. `ollamaUrl` is where a starter model is
// fetched through Ollama, and `hubUrl` where Hugging Face is asked for the license of a model whose
// card is not on this device. `replyInactivityMs` (how long a peer that owes a reply may stay
// silent) and `countersignTimeoutMs` (how long a peer has to sign a receipt) are the node's
// own defaults unless given. `shell` is what a desktop app around the node offers it, and is
// absent for a node on its own:
//   version           the app's version
//   idleSeconds()     how long keyboard and mouse have been untouched
//   onBattery()       whether the machine runs on its battery
//   updates()         { status, version } of the app's own updater
//   setLoginItem(on)  registers the app to start at login; absent where that cannot be done
// The shell calls `sidecar.shellChanged()` when any of what it reports may have changed.
// Resolves to { sidecar, url, close }.
export async function startSidecar({ dataDir, port, host = '127.0.0.1', settings: initial = {}, apiKey, ollamaUrl = OLLAMA_URL, hubUrl = HUB_URL, replyInactivityMs, countersignTimeoutMs, shell = null }) {
  await mkdir(dataDir, { recursive: true });
  const identity = await loadOrCreateIdentity(join(dataDir, 'identity.json'));
  const settings = await SettingsStore.open(join(dataDir, 'settings.json'));
  if (Object.keys(initial).length) await settings.update(initial);
  const ledger = await Ledger.open(join(dataDir, 'ledger.json'));
  const receipts = await ReceiptStore.open(join(dataDir, 'receipts.jsonl'), identity.peerId);
  const remembered = await RememberedPeers.open(join(dataDir, 'peers.json'));
  const facts = await ModelFacts.open(join(dataDir, 'model-facts.json'), { lookup: { baseUrl: hubUrl, enabled: () => settings.get('license_lookup') } });
  const registry = new EngineRegistry(apiKey, facts);
  // Both files are the owner's own statements, read once: a change takes effect when the node starts again.
  const licenseOverrides = await loadLicenseOverrides(join(dataDir, 'licenses.json'));
  const licenses = model => licenseOf(model, licenseOverrides);
  const moderator = createModerator({
    blockedTerms: await loadBlockedTerms(join(dataDir, 'blocked-terms.txt')),
    model: () => settings.get('moderation_model') || null,
    classify: async (model, messages) => {
      const local = registry.find(model);
      if (!local) throw new EngineError(`No engine serves the moderation model "${model}"`);
      return (await local.engine.chat(local.model.name, messages, VERDICT_TOKENS)).text;
    },
  });
  const accounting = new Accounting({ identity, ledger, receipts, settings, countersignTimeoutMs });
  const network = new PeerNetwork({ identity, settings, registry, accounting, receipts, remembered, moderator, licenses, replyInactivityMs });
  const sharing = new SharingGate(settings, shell);
  network.admits = () => sharing.admits();
  const starter = new Starter({ engineUrl: ollamaUrl });
  const sidecar = new Sidecar({ identity, settings, accounting, registry, network, moderator, licenses, starter, sharing, shell });

  // A fingerprint that took time to work out changes the model's id, and a license that was looked up
  // changes what may be shared and sold; peers and the page are then told.
  const reidentify = () => sidecar.refreshEngines();
  facts.on('changed', reidentify);
  await network.start();
  await sidecar.refreshEngines();
  const server = createHttpServer(sidecar);
  await new Promise((resolve, reject) => server.once('error', reject).listen(port, host, resolve));
  let closing = null;
  const shutDown = async () => {
    facts.off('changed', reidentify);
    await facts.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
    await sidecar.stop();
    accounting.close();
  };
  return {
    sidecar,
    url: `http://localhost:${server.address().port}`,
    // Safe to call more than once: every caller waits for the same shutdown.
    close: () => (closing ??= shutDown()),
  };
}
