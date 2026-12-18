import { test } from 'node:test';
import assert from 'node:assert/strict';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { DEFAULT_PORT, readStartOptions, START_USAGE as USAGE } from '../../../src/server/cli/start-options.ts';
import { InvalidSettingsError } from '../../../src/server/config/settings-store.ts';

const read = (args, env = {}) => readStartOptions({ args, env });
const settingsOf = (args, env = {}) => (read(args, env) as { settings: Record<string, unknown> }).settings;

test('with nothing given, nothing is saved and the defaults are used', () => {
  assert.deepEqual(read([]), { help: false, dataDir: join(homedir(), '.uswarm'), dataDirGiven: false, port: DEFAULT_PORT, host: '127.0.0.1', settings: {} });
});

test('where the node keeps its data and listens are taken as given', () => {
  assert.deepEqual(read(['--data-dir', '/srv/node', '--host', '0.0.0.0', '--port', '9000']), { help: false, dataDir: '/srv/node', dataDirGiven: true, port: 9000, host: '0.0.0.0', settings: {} });
});

test('--help asks for the usage of start', () => {
  assert.deepEqual(read(['--help']), { help: true });
  assert.match(USAGE, /^Usage: uswarm start/);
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
  assert.deepEqual(settingsOf([], { USWARM_ENGINE_KEYS: 'http://a/v1=k1  http://b/v1=k=2' }).engine_keys, { 'http://a/v1': 'k1', 'http://b/v1': 'k=2' });
  assert.equal(settingsOf([], { USWARM_ENGINE_KEYS: '' }).engine_keys, undefined);
  assert.equal(settingsOf([], { USWARM_ENGINE_KEYS: '   ' }).engine_keys, undefined);
  assert.throws(() => read([], { USWARM_ENGINE_KEYS: 'secret-without-url' }), (e: Error) => e instanceof InvalidSettingsError && !e.message.includes('secret'));
  // The deprecated spelling is read for one release where the new one is not set; the new one wins.
  assert.deepEqual(settingsOf([], { SIDECAR_ENGINE_KEYS: 'http://a/v1=old' }).engine_keys, { 'http://a/v1': 'old' });
  assert.deepEqual(settingsOf([], { SIDECAR_ENGINE_KEYS: 'http://a/v1=old', USWARM_ENGINE_KEYS: 'http://a/v1=new' }).engine_keys, { 'http://a/v1': 'new' });
});

test('a port must be a whole number from 0 to 65535', () => {
  assert.equal((read(['--port', '0']) as any).port, 0);
  for (const port of ['65536', '-1', '80.5', 'http']) assert.throws(() => read([`--port=${port}`]), InvalidSettingsError, port);
});

test('the log level and format are taken only when given, and only from their lists', () => {
  assert.deepEqual(Object.keys(read([])).filter(key => key.startsWith('log')), []);
  const asked = read(['--log-level', 'debug', '--log-format', 'json']) as any;
  assert.equal(asked.logLevel, 'debug');
  assert.equal(asked.logFormat, 'json');
  assert.throws(() => read(['--log-level', 'loud']), (e: any) => Object.hasOwn(e.errors, 'log_level'));
  assert.throws(() => read(['--log-format', 'xml']), (e: any) => Object.hasOwn(e.errors, 'log_format'));
});

test('--lend-gpu maps off, own, friends, and public to pipeline helper settings and rejects other values', () => {
  assert.deepEqual(settingsOf(['--lend-gpu', 'off']), { pipeline_own_helper: false, pipeline_helper: false, pipeline_public_helper: false });
  assert.deepEqual(settingsOf(['--lend-gpu', 'own']), { pipeline_own_helper: true, pipeline_helper: false, pipeline_public_helper: false });
  assert.deepEqual(settingsOf(['--lend-gpu', 'friends']), { pipeline_own_helper: true, pipeline_helper: true, pipeline_public_helper: false });
  assert.deepEqual(settingsOf(['--lend-gpu', 'PUBLIC']), { pipeline_own_helper: true, pipeline_helper: true, pipeline_public_helper: true });
  assert.throws(() => read(['--lend-gpu', 'everyone']), (e: any) => e instanceof InvalidSettingsError && Object.hasOwn(e.errors, 'lend_gpu'));
});
