import assert from 'node:assert/strict';
import { generateKeyPairSync, sign as cryptoSign } from 'node:crypto';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import type { AddressInfo } from 'node:net';
import { join, resolve, sep } from 'node:path';
import test from 'node:test';

import { verifyReleaseManifestSignature } from '../../src/desktop/updates/mac-updater.ts';
import { Accounting, TRUST_DEBT_TTL_MS } from '../../src/server/economy/accounting.ts';
import { Ledger } from '../../src/server/economy/ledger.ts';
import { ReceiptStore } from '../../src/server/economy/receipt-store.ts';
import { ExternalLinkService } from '../../src/server/facade/services/external-link-service.ts';
import { admitsControl } from '../../src/server/http/control-access.ts';
import { createHttpServer } from '../../src/server/http/http-server.ts';
import { groupChannel } from '../../src/server/network/groups.ts';
import { WantedList } from '../../src/server/network/wanted-list.ts';
import {
  bucketPromptWithDecoys,
  privacyShieldProfile,
  validateRemoteShardOrigin,
  validateRemoteShardPath,
} from '../../src/server/pipeline/pipeline-cluster.ts';
import { computeShieldedLayerSplits } from '../../src/server/pipeline/cluster/layer-plan.ts';
import { resolveHelperModelDir } from '../../src/server/pipeline/cluster/model-dir.ts';
import { isSafeBundleFileName, isSafeGgufPartName } from '../../src/server/transfer/file-safety.ts';
import { createSecretBox, ENC_PREFIX } from '../../src/server/config/secret-box.ts';
import { DEFAULT_SETTINGS, SettingsStore } from '../../src/server/config/settings-store.ts';
import { generateKeyPair, identityFrom } from '../../src/shared/protocol/identity.ts';

test('helper shard origin blocks SSRF and allows only huggingface.co in production', () => {
  assert.equal(validateRemoteShardOrigin(null), undefined);
  assert.equal(validateRemoteShardOrigin('https://huggingface.co'), 'https://huggingface.co');
  assert.equal(validateRemoteShardOrigin('https://huggingface.co/'), 'https://huggingface.co');
  assert.throws(() => validateRemoteShardOrigin('http://169.254.169.254/latest/meta-data'), /Untrusted shard_origin refused/);
  assert.throws(() => validateRemoteShardOrigin('http://192.168.1.1:8080'), /Untrusted shard_origin refused/);
  assert.throws(() => validateRemoteShardOrigin('https://evil.example.com'), /Untrusted shard_origin refused/);
  assert.throws(() => validateRemoteShardOrigin('http://127.0.0.1:9999'), /Untrusted shard_origin refused/);
  assert.equal(
    validateRemoteShardOrigin('http://127.0.0.1:9999', { allowLocalTestOrigin: true }),
    'http://127.0.0.1:9999',
  );
});

test('helper shard path blocks directory traversal in repo and revision', () => {
  const base = '/tmp/uswarm-shards';
  const ok = validateRemoteShardPath(base, 'Qwen/Qwen3-0.6B', 'main');
  assert.equal(ok.cleanRepo, 'Qwen/Qwen3-0.6B');
  assert.equal(ok.cleanRev, 'main');
  // Under the base as this platform resolves it (`C:\\tmp\\uswarm-shards\\` on Windows).
  assert.ok(ok.targetDir.startsWith(`${resolve(base)}${sep}`), ok.targetDir);
  assert.throws(() => validateRemoteShardPath(base, '../etc/passwd', 'main'), /Invalid repository id/);
  assert.throws(() => validateRemoteShardPath(base, 'Qwen/Qwen3-0.6B', '../../.ssh'), /Invalid|revision/i);
  assert.throws(() => validateRemoteShardPath(base, 'Qwen/Qwen3-0.6B', 'a/b'), /Invalid|revision/i);
  assert.throws(() => validateRemoteShardPath(base, 'Qwen/..', 'main'), /Invalid repository id/);
});

test('P2P file seeding defaults to opt-in, legacy torrent_limits drops cleanly, and model bundle safety preserves license/use-policy docs', async () => {
  assert.equal(DEFAULT_SETTINGS.share_model_files, false);
  assert.equal(DEFAULT_SETTINGS.seed_models_dir, false);
  assert.equal(Object.hasOwn(DEFAULT_SETTINGS, 'torrent_limits'), false);

  const dir = await mkdtemp(join(tmpdir(), 'uswarm-compliance-settings-'));
  try {
    const settingsPath = join(dir, 'settings.json');
    const { writeFile } = await import('node:fs/promises');
    await writeFile(settingsPath, JSON.stringify({ nickname: 'test', torrent_limits: { foo: { upload_bps: 1000 } } }));
    const store = await SettingsStore.open(settingsPath);
    assert.equal(store.get('nickname'), 'test');
    assert.equal(store.get('share_model_files'), false);
    assert.equal(store.get('seed_models_dir'), false);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }

  for (const allowed of ['README.md', 'LICENSE', 'LICENSE.txt', 'NOTICE', 'USE_POLICY.md', 'ACCEPTABLE_USE.txt', 'acceptable_use_policy.md', 'model.safetensors', 'config.json']) {
    assert.equal(isSafeBundleFileName(allowed), true, `${allowed} should be allowed`);
  }
  for (const blocked of ['setup.py', 'run.sh', 'weights.bin', 'pytorch_model.pt', '../LICENSE', 'sub/README.md']) {
    assert.equal(isSafeBundleFileName(blocked), false, `${blocked} should be blocked`);
  }
});

test('Split processing profile normalizes legacy tiers to standard 1+1 with zero noise and fails closed on impossible splits', () => {
  for (const tier of ['standard', 'enhanced', 'maximum', undefined]) {
    const prof = privacyShieldProfile(tier);
    assert.equal(prof.mode, 'standard');
    assert.equal(prof.minHeadLayers, 1);
    assert.equal(prof.minTailLayers, 1);
    assert.equal(prof.bucketSize, 0);
    assert.equal(prof.noiseStd, 0);
    assert.equal(prof.forceRelayOnly, false);
  }

  const profiles = [{ vram_mb: 16384 }, { vram_mb: 24576 }];
  const plan = computeShieldedLayerSplits(32, profiles, {
    minHeadLayers: 1,
    minTailLayers: 1,
  });
  assert.ok(plan.head.end_layer - plan.head.start_layer >= 1);
  assert.ok(plan.tail.end_layer - plan.tail.start_layer >= 1);
  assert.equal(plan.middles[0].start_layer, plan.head.end_layer);
  assert.equal(plan.middles[0].end_layer, plan.tail.start_layer);

  // Fail closed when requested local head+tail layers cannot fit alongside the helper(s).
  assert.throws(
    () => computeShieldedLayerSplits(4, profiles, { minHeadLayers: 3, minTailLayers: 2 }),
    /Cannot fit 3 local head \+ 2 local tail layers/,
  );

  const prompt = [10, 20, 30, 40, 50];
  const eos = new Set([2, 151645]);
  const b = bucketPromptWithDecoys(prompt, 32, { eosIds: eos, vocabSize: 1000 });
  assert.equal(b.tokens.length, 32);
  assert.equal(b.padCount, 27);
  assert.equal(b.samplePos, 4);
  assert.deepEqual(b.tokens.slice(0, 5), prompt);
  assert.ok(b.tokens.slice(5).every(t => t >= 1 && t < 1000 && !eos.has(t)));

  // Already a multiple of 32 -> 0 padding.
  const exact = bucketPromptWithDecoys(Array.from({ length: 32 }, (_, i) => i + 1), 32);
  assert.equal(exact.padCount, 0);
  assert.equal(exact.tokens.length, 32);
  assert.equal(exact.samplePos, 31);
});

test('OS Keychain secret-box seals engine_keys on disk and unseals transparently in memory', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'uswarm-secret-box-'));
  try {
    // Mock Electron safeStorage provider (simple reversible XOR transform for deterministic test).
    const mockSafeStorage = {
      isEncryptionAvailable: () => true,
      encryptString: text => Buffer.from(text, 'utf8').map(b => b ^ 0x5a),
      decryptString: buf => Buffer.from(buf.map(b => b ^ 0x5a)).toString('utf8'),
    };
    const box = createSecretBox(mockSafeStorage);
    const settingsPath = join(dir, 'settings.json');
    const store = await SettingsStore.open(settingsPath, { secretBox: box });
    await store.update({
      engines: ['http://127.0.0.1:11434'],
      engine_keys: { 'http://127.0.0.1:11434': 'sk-my-local-engine-secret' },
    });
    // In memory, value is plaintext.
    assert.equal(store.get('engine_keys')['http://127.0.0.1:11434'], 'sk-my-local-engine-secret');
    // On disk, value is encrypted with enc:v1: prefix and does NOT contain plaintext!
    const rawOnDisk = await readFile(settingsPath, 'utf8');
    assert.ok(!rawOnDisk.includes('sk-my-local-engine-secret'));
    const parsed = JSON.parse(rawOnDisk);
    assert.ok(parsed.engine_keys['http://127.0.0.1:11434'].startsWith(ENC_PREFIX));

    // Re-opening decrypts transparently.
    const reopened = await SettingsStore.open(settingsPath, { secretBox: box });
    assert.equal(reopened.get('engine_keys')['http://127.0.0.1:11434'], 'sk-my-local-engine-secret');
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('Ed25519 release manifest signature verification accepts authentic feed and rejects tampering', () => {
  const { publicKey, privateKey } = generateKeyPairSync('ed25519');
  const pubPem = publicKey.export({ type: 'spki', format: 'pem' }).toString('utf8');
  const manifest = 'version: 3.2.0\nfiles:\n  - url: uSwarm-3.2.0-arm64-mac.zip\n    sha512: ' + 'A'.repeat(86) + '==\n';
  const sigBase64 = cryptoSign(null, Buffer.from(manifest, 'utf8'), privateKey).toString('base64');

  assert.equal(verifyReleaseManifestSignature(manifest, sigBase64, pubPem), true);
  assert.equal(verifyReleaseManifestSignature(manifest + '\n# tampered', sigBase64, pubPem), false);
  assert.equal(verifyReleaseManifestSignature(manifest, 'invalid-base64', pubPem), false);
  assert.equal(verifyReleaseManifestSignature(manifest, sigBase64, 'not-a-pem'), false);
});

test('HTTP server serves strict CSP without unsafe-inline scripts and serves /boot.ts and /app.ts', async () => {
  const fakeFacade = { on() {}, off() {}, state: () => ({}) };
  const server = createHttpServer(fakeFacade);
  await new Promise<void>(r => server.listen(0, '127.0.0.1', r));
  try {
    const { port } = server.address() as AddressInfo;
    const res = await fetch(`http://127.0.0.1:${port}/`);
    assert.equal(res.status, 200);
    const csp = res.headers.get('content-security-policy') || '';
    assert.match(csp, /script-src 'self'/);
    assert.ok(!csp.includes("script-src 'self' 'unsafe-inline'"), `CSP still allows unsafe-inline scripts: ${csp}`);
    assert.match(csp, /object-src 'none'/);
    // HTML reaches the DOM only through the page's one Trusted Types policy (components/dom.ts),
    // and styles only from stylesheets and the CSSOM.
    assert.match(csp, /require-trusted-types-for 'script'/);
    assert.match(csp, /trusted-types uswarm(;|$)/);
    assert.match(csp, /style-src 'self'(;|$)/);
    const html = await res.text();
    assert.ok(html.includes('<script src="/boot.ts"></script>'));
    assert.ok(html.includes('<script type="module" src="/app.ts"></script>'));
    assert.ok(!/<script(?:\s+type="module")?>/i.test(html), 'index.html should have no inline <script> blocks');

    const bootRes = await fetch(`http://127.0.0.1:${port}/boot.ts`);
    assert.equal(bootRes.status, 200);
    const appRes = await fetch(`http://127.0.0.1:${port}/app.ts`);
    assert.equal(appRes.status, 200);
  } finally {
    await new Promise(r => server.close(r));
  }
});

test('POST /api/external-link holds a uswarm://model/ link, refuses magnet: and any other with 400, and DELETE clears it by id', async () => {
  let held = null;
  const links = new ExternalLinkService({ state: () => ({ pending_link: links.pending }), changed: () => { held = links.pending; } });
  const fakeFacade = {
    on() {},
    off() {},
    state: () => ({ pending_link: links.pending }),
    receiveExternalLink: url => links.receive(url),
    clearExternalLink: id => links.clear(id),
  };
  const server = createHttpServer(fakeFacade);
  await new Promise<void>(r => server.listen(0, '127.0.0.1', r));
  try {
    const { port } = server.address() as AddressInfo;
    const post = url => fetch(`http://127.0.0.1:${port}/api/external-link`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ url }),
    });

    for (const refused of ['https://example.com/model.gguf', 'uswarm://model/Qwen/Qwen3-8B/extra', 'magnet:?xt=urn:btih:0123456789abcdef0123456789abcdef01234567&dn=Qwen3-8B-GGUF', 42]) {
      assert.equal((await post(refused)).status, 400, `${refused} is refused`);
    }
    assert.equal(held, null, 'a refused link is never held');

    const res = await post('uswarm://model/Qwen/Qwen3-8B');
    assert.equal(res.status, 200);
    const model = await res.json();
    assert.deepEqual([model.kind, model.repo], ['model', 'Qwen/Qwen3-8B']);
    assert.equal(held.id, model.id);

    // Clearing another link's id leaves the held one; its own id clears it.
    assert.equal((await fetch(`http://127.0.0.1:${port}/api/external-link?id=${model.id}-other`, { method: 'DELETE' })).status, 200);
    assert.equal(links.pending.id, model.id);
    const del = await fetch(`http://127.0.0.1:${port}/api/external-link?id=${model.id}`, { method: 'DELETE' });
    assert.equal(del.status, 200);
    assert.deepEqual(await del.json(), { pending_link: null });
  } finally {
    await new Promise(r => server.close(r));
  }
});

test('M1: SettingsStore preserves unreadable sealed engine_keys and hf_token across saves, and secret-box rejects basic_text', async () => {
  const basicBox = createSecretBox({
    isEncryptionAvailable: () => true,
    getSelectedStorageBackend: () => 'basic_text',
    encryptString: s => Buffer.from(s),
    decryptString: b => b.toString('utf8'),
  });
  assert.equal(basicBox.available(), false, 'Linux basic_text fallback is not treated as encrypted storage');

  const dir = await mkdtemp(join(tmpdir(), 'uswarm-m1-'));
  try {
    const file = join(dir, 'settings.json');
    const sealedEngine = `${ENC_PREFIX}locked-engine-secret`;
    const sealedHf = `${ENC_PREFIX}locked-hf-secret`;
    await writeFile(file, JSON.stringify({
      engines: ['http://127.0.0.1:8080/v1'],
      engine_keys: { 'http://127.0.0.1:8080/v1': sealedEngine },
      hf_token: sealedHf,
    }));
    const store = await SettingsStore.open(file, { secretBox: createSecretBox(null) });
    assert.deepEqual(store.get('engine_keys'), {});
    assert.equal(store.get('hf_token'), '');
    // Unrelated update must NOT erase sealed secrets on disk.
    await store.update({ nickname: 'kept-secrets' });
    const saved = JSON.parse(await readFile(file, 'utf8'));
    assert.equal(saved.engine_keys['http://127.0.0.1:8080/v1'], sealedEngine);
    assert.equal(saved.hf_token, sealedHf);
    // Explicitly clearing hf_token drops it.
    await store.update({ hf_token: '' });
    const afterClear = JSON.parse(await readFile(file, 'utf8'));
    assert.equal(afterClear.hf_token, '');
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('M3: proxied loopback requests require control token and HTTPS Origin is accepted behind TLS', async () => {
  const token = 't'.repeat(43);
  const req = (remoteAddress, headers = {}) => ({ socket: { remoteAddress }, headers }) as any;
  assert.equal(admitsControl(req('127.0.0.1'), null), true);
  assert.equal(admitsControl(req('127.0.0.1', { 'x-forwarded-for': '203.0.113.9' }), null), false);
  assert.equal(admitsControl(req('127.0.0.1', { forwarded: 'for=203.0.113.9' }), token), false);
  assert.equal(admitsControl(req('127.0.0.1', { via: '1.1 nginx' }), token), false);
  assert.equal(admitsControl(req('127.0.0.1', { 'x-forwarded-for': '203.0.113.9', authorization: `Bearer ${token}` }), token), true);
  assert.equal(admitsControl(req('127.0.0.1'), token, { requireOnLoopback: true }), false);
  assert.equal(admitsControl(req('127.0.0.1', { authorization: `Bearer ${token}` }), token, { requireOnLoopback: true }), true);

  const server = createHttpServer({ on() {}, off() {}, state: () => ({ ok: true }), readiness: () => ({ ready: true, checks: {} }) });
  await new Promise<void>(r => server.listen(0, '127.0.0.1', r));
  try {
    const { port } = server.address() as AddressInfo;
    const proxied = await fetch(`http://127.0.0.1:${port}/api/state`, { headers: { 'x-forwarded-for': '203.0.113.5' } });
    assert.equal(proxied.status, 401);
    const httpsOrigin = await fetch(`http://127.0.0.1:${port}/api/state`, { headers: { origin: `https://127.0.0.1:${port}` } });
    assert.equal(httpsOrigin.status, 200);
  } finally {
    await new Promise(r => server.close(r));
  }
});

test('H1 + M7: idle unchoke is bounded per peer, excluded from owedOnTrust, and expired trust debt ages out', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'uswarm-h1-m7-'));
  try {
    const makeId = async () => identityFrom(await generateKeyPair());
    const [self, leecher, newcomer, stale] = await Promise.all([makeId(), makeId(), makeId(), makeId()]);
    const settings = await SettingsStore.open(join(dir, 'settings.json'));
    await settings.update({ newcomer_credit: 2000, newcomer_credit_budget: 4000 });
    const ledger = await Ledger.open(join(dir, 'ledger.json'));
    const receipts = await ReceiptStore.open(join(dir, 'receipts.jsonl'), self.peerId);
    const accounting = new Accounting({ identity: self, ledger, receipts, settings });

    assert.equal(accounting.hasVerifiedContribution(leecher.peerId), false);
    const rel = accounting.reserveIdle(leecher.peerId, 5000);
    assert.ok(rel, 'first idle reservation within cap succeeds');
    assert.equal(accounting.reserveIdle(leecher.peerId, 20_000), null, 'cannot exceed per-peer idle cap');
    rel();

    // Unchoked debt stays out of owedOnTrust so other newcomers keep their allowance.
    await ledger.record(leecher.peerId, { served: 9000, unchoked: 9000 });
    assert.equal(accounting.creditLeft(newcomer.peerId), 2000);

    // Stale trust debt older than TRUST_DEBT_TTL_MS ages out of owedOnTrust.
    await ledger.record(stale.peerId, { served: 4000, now: Date.now() - TRUST_DEBT_TTL_MS - 10_000 });
    assert.equal(accounting.creditLeft(newcomer.peerId), 2000);
    await accounting.close();
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('M4, model-dir traversal, Windows reserved names, and WantedList circle isolation', async () => {
  const ch = groupChannel(Buffer.alloc(32, 9).toString('base64url'));
  const t1 = ch.tags(0);
  const t2 = ch.tags(60 * 60 * 1000);
  assert.equal(t1.length, 2);
  assert.notEqual(t1[0], t2[0], 'group discovery tag rotates across hour epochs');
  assert.equal(t2[1], t1[0], 'previous epoch stays subscribed for clock skew');

  const dir = await mkdtemp(join(tmpdir(), 'uswarm-dir-'));
  try {
    await assert.rejects(
      resolveHelperModelDir({ repo: 'a/..', revision: 'main', configuredDir: '', modelsDir: dir, hfCacheDir: dir }),
      /not found on this helper/,
    );
  } finally {
    await rm(dir, { recursive: true, force: true });
  }

  for (const bad of ['CON.json', 'NUL.txt', 'PRN.safetensors', 'COM1.json', 'LPT9.txt']) {
    assert.equal(isSafeBundleFileName(bad), false, `${bad} must be rejected`);
  }
  assert.equal(isSafeGgufPartName('CON.gguf'), false);

  const wanted = new WantedList('self', { mayShare: (asker, target) => asker === 'group-peer' ? target === 'group-peer' : true });
  wanted.asked({ model_id: 'm1', name: 'secret-group-model' }, 'group-peer');
  assert.deepEqual(wanted.summary(Date.now(), 'stranger-peer'), [], 'group demand does not leak to strangers');
  assert.equal(wanted.summary(Date.now(), 'group-peer').length, 1);
});
