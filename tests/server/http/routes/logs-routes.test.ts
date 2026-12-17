// GET /api/logs (src/server/http/routes/logs-routes.ts): the last lines a real node logged, kept in
// its memory (src/server/core/logger.ts), filtered by level and cut to a limit; never a key or a
// token, and not served on the keyed API's listener at all.
import assert from 'node:assert/strict';
import { writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import test from 'node:test';

import { ALONE, freePort, request, scratchDir, startKeyedEngine, startNode, startUnsteadyEngine } from '../../../support/helpers.ts';

const STORED_UNKNOWN = '[settings] ignored stored settings this version does not have: trackers';

// A node whose settings.json holds a setting this version does not have: a known warning at start.
async function nodeWithAWarning(t, settings = {}) {
  const dir = await scratchDir();
  await writeFile(join(dir, 'settings.json'), JSON.stringify({ trackers: ['udp://tracker.invalid:1'] }));
  return startNode(t, { ...ALONE, ...settings }, dir);
}

test('the newest line at a level or worse is answered, oldest first, as many as asked and no more', async t => {
  const node = await nodeWithAWarning(t);
  const warned = await request(node, 'GET', '/api/logs?level=warn&limit=1');
  assert.equal(warned.status, 200);
  assert.deepEqual(Object.keys(warned.body).sort(), ['capacity', 'lines']);
  assert.equal(warned.body.capacity, 1000);
  assert.equal(warned.body.lines.length, 1);
  const [line] = warned.body.lines;
  assert.deepEqual(Object.keys(line).sort(), ['level', 'text', 'time']);
  assert.deepEqual({ level: line.level, text: line.text }, { level: 'warn', text: STORED_UNKNOWN });
  assert.ok(Number.isInteger(line.time) && line.time <= Date.now(), String(line.time));

  // Every line at every level: the warning first, then what was logged after it, oldest first.
  const all = (await request(node, 'GET', '/api/logs')).body.lines;
  assert.deepEqual(all[0], line);
  assert.ok(all.length > 1, JSON.stringify(all));
  assert.deepEqual(all.map(entry => entry.time), all.map(entry => entry.time).sort((a, b) => a - b));
  assert.deepEqual((await request(node, 'GET', '/api/logs?level=warn')).body.lines, [line]);
  assert.deepEqual((await request(node, 'GET', '/api/logs?level=error')).body.lines, []);
  assert.deepEqual((await request(node, 'GET', '/api/logs?level=debug&limit=1000')).body.lines, all);
  // A limit keeps the newest lines.
  assert.deepEqual((await request(node, 'GET', '/api/logs?level=debug&limit=1')).body.lines, all.slice(-1));
});

test('a limit outside 1 to 1000, or not a whole number, and a level that does not exist are refused with 400', async t => {
  const node = await startNode(t, { ...ALONE });
  for (const limit of ['0', '1001', '2001', '-1', '1.5', 'ten', '']) {
    const refused = await request(node, 'GET', `/api/logs?level=warn&limit=${limit}`);
    assert.equal(refused.status, 400, `limit=${limit}`);
    assert.equal(refused.body.code, 'invalid_request', `limit=${limit}`);
    assert.equal(refused.body.detail, 'limit must be a whole number from 1 to 1000', `limit=${limit}`);
    assert.equal(refused.body.error.message, 'limit must be a whole number from 1 to 1000', `limit=${limit}`);
  }
  const loud = await request(node, 'GET', '/api/logs?level=loud');
  assert.equal(loud.status, 400);
  assert.equal(loud.body.code, 'invalid_request');
  assert.equal(loud.body.detail, 'level must be one of: error, warn, info, debug');
});

test('with an engine key and a Hugging Face token in force, and engines failing, no line holds either', async t => {
  const ENGINE_KEY = 'engine-key-must-not-be-logged-7a3e';
  const UNSTEADY_KEY = 'other-key-must-not-be-logged-0b9c';
  const HF_TOKEN = 'hf_MustNotBeLogged5c1d';
  const HF_TOKEN_LATER = 'hf_AlsoNotLogged8e2f';
  // A keyed engine given the wrong key refuses everything; the unsteady one drops the first question
  // put to its model and answers the second 503, which the node logs as it asks again.
  const keyed = await startKeyedEngine(t, 'the-right-key', 'keyed-model');
  const unsteady = await startUnsteadyEngine(t);
  const node = await nodeWithAWarning(t, {
    engines: [keyed.url, unsteady.url],
    engine_keys: { [keyed.url]: ENGINE_KEY, [unsteady.url]: UNSTEADY_KEY },
    hf_token: HF_TOKEN,
    shared_models: [unsteady.model],
    public_override: [unsteady.model],
  });
  // The keys were sent: the keyed engine was asked with the wrong one and refused.
  assert.deepEqual(await keyed.authorizations(), [`Bearer ${ENGINE_KEY}`]);
  const engines = node.facade.state().engines;
  assert.equal(engines.find(engine => engine.url === keyed.url).error, `${keyed.url} answered 401: {"error":{"message":"Invalid API key","type":"authentication_error"}}`);
  assert.deepEqual(engines.find(engine => engine.url === unsteady.url).models.map(model => [model.name, model.capabilities?.chat]), [[unsteady.model, true]]);
  // A chat for the refused engine's model, and the token changed.
  assert.equal((await request(node, 'POST', '/v1/chat/completions', { model: keyed.model, messages: [{ role: 'user', content: 'Hi' }], max_tokens: 4 })).status, 404);
  assert.equal((await request(node, 'PUT', '/api/settings', { hf_token: HF_TOKEN_LATER })).status, 200);
  assert.equal(node.facade.state().has_hf_token, true);

  const lines = (await request(node, 'GET', '/api/logs?level=debug')).body.lines;
  // What failed was logged: the start's warning, and both questions the unsteady engine did not answer.
  const warnings = lines.filter(line => line.level === 'warn').map(line => line.text);
  assert.equal(warnings[0], STORED_UNKNOWN);
  assert.equal(warnings.filter(text => text.startsWith(`[engine] could not find out what "${unsteady.model}" can do, asking again in `)).length, 2, JSON.stringify(warnings));
  for (const secret of [ENGINE_KEY, UNSTEADY_KEY, HF_TOKEN, HF_TOKEN_LATER]) {
    assert.deepEqual(lines.filter(line => line.text.includes(secret)), [], `a line holds ${secret}`);
  }
});

test('the keyed API listener has no /api/logs, with a key or without', async t => {
  const node = await nodeWithAWarning(t, { api_listen: `127.0.0.1:${await freePort()}` });
  const { url } = node.facade.state().api_keys.listener;
  assert.match(url, /^http:\/\/127\.0\.0\.1:\d+$/);
  const made = await request(node, 'POST', '/api/keys', { name: 'reader' });
  assert.equal(made.status, 200, JSON.stringify(made.body));
  for (const path of ['/api/logs', '/api/logs?level=warn&limit=1']) {
    const keyed = await fetch(`${url}${path}`, { headers: { Authorization: `Bearer ${made.body.key}` } });
    const text = await keyed.text();
    assert.equal(keyed.status, 404, path);
    assert.equal(text.includes(STORED_UNKNOWN), false);
    // Without a key it is refused before anything else.
    assert.equal((await fetch(`${url}${path}`)).status, 401, path);
  }
  // The control listener still answers it.
  assert.equal((await request(node, 'GET', '/api/logs?level=warn&limit=1')).body.lines[0].text, STORED_UNKNOWN);
});
