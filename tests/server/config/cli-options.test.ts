import { test } from 'node:test';
import assert from 'node:assert/strict';
import { DEFAULT_PORT, readCliOptions, USAGE } from '../../../src/server/config/cli-options.ts';
import { InvalidSettingsError } from '../../../src/server/config/settings-store.ts';

const read = (args, env = {}) => readCliOptions({ args, env });
const settingsOf = (args, env = {}) => (read(args, env) as { settings: Record<string, unknown> }).settings;

test('with nothing given, nothing is saved and the defaults are used', () => {
  const options = read([]);
  assert.equal(options.help, false);
  assert.deepEqual(options, { help: false, dataDir: (options as any).dataDir, port: DEFAULT_PORT, host: '127.0.0.1', settings: {} });
});

test('--help asks for the usage, which names the real entry point', () => {
  assert.deepEqual(read(['--help']), { help: true });
  assert.match(USAGE, /^Usage: node src\/server\/cli\.ts/);
  assert.doesNotMatch(USAGE, /localhost:8000\/v1/, 'no example engine on the node\'s own port');
});

test('every switch can be turned either way, and left out leaves the saved choice', () => {
  assert.deepEqual(settingsOf(['--share-new-models', '--peer-images', '--license-lookup', '--public-network']),
    { share_new_models: true, peer_images: true, license_lookup: true, public_network: true });
  assert.deepEqual(settingsOf(['--no-share-new-models', '--no-peer-images', '--no-license-lookup', '--no-public-network']),
    { share_new_models: false, peer_images: false, license_lookup: false, public_network: false });
});

test('numbers are taken only as plain decimals', () => {
  assert.deepEqual(settingsOf(['--max-tokens', '512', '--price-floor', '0.5', '--spot-check-every', '0']), { max_tokens: 512, price_floor: 0.5, spot_check_every: 0 });
  for (const [flag, text] of [['--max-tokens', '0x10'], ['--max-tokens', '1e3'], ['--max-tokens', ' 5'], ['--max-tokens', ''], ['--max-tokens', '1.5'], ['--max-price', 'abc'], ['--price-ceiling', '-1']]) {
    assert.throws(() => read([`${flag}=${text}`]), InvalidSettingsError, `${flag} ${JSON.stringify(text)}`);
  }
});

test('engine keys come from the environment, and an empty variable names none', () => {
  assert.deepEqual(settingsOf([], { SIDECAR_ENGINE_KEYS: 'http://a/v1=k1  http://b/v1=k=2' }).engine_keys, { 'http://a/v1': 'k1', 'http://b/v1': 'k=2' });
  assert.equal(settingsOf([], { SIDECAR_ENGINE_KEYS: '' }).engine_keys, undefined);
  assert.equal(settingsOf([], { SIDECAR_ENGINE_KEYS: '   ' }).engine_keys, undefined);
  assert.throws(() => read([], { SIDECAR_ENGINE_KEYS: 'secret-without-url' }), (e: Error) => e instanceof InvalidSettingsError && !e.message.includes('secret'));
});

test('a port must be a whole number from 0 to 65535', () => {
  assert.equal((read(['--port', '0']) as any).port, 0);
  for (const port of ['65536', '-1', '80.5', 'http']) assert.throws(() => read([`--port=${port}`]), InvalidSettingsError, port);
});
