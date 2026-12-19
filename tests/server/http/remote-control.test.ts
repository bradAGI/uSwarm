// End-to-end test of paired own-device remote control over the encrypted "RC01" iroh QUIC stream:
// state reads, settings writes, live SSE streaming, and security boundaries (unpaired refusal,
// anti-chaining, local-only host path refusal, and allow_own_control opt-out).
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { ALONE, request, startNode, startRelay, stateWhen } from '../../support/helpers.ts';

test('paired own_machines can be controlled over RC01 (state, settings, SSE) with strict security gates', async t => {
  const relay = await startRelay(t);
  const target = await startNode(t, { ...ALONE, nostr_relays: [relay.url], nickname: 'RemoteGPU' });
  const controller = await startNode(t, { ...ALONE, nostr_relays: [relay.url], nickname: 'Laptop' });

  const targetId = target.facade.peerId;
  const controllerId = controller.facade.peerId;
  await stateWhen(controller, s => s.peers.some(p => p.peer_id === targetId));

  // 1) Before pairing, remote control is strictly refused (403).
  const beforePair = await request(controller, 'GET', `/api/remote/${targetId}/api/state`);
  assert.equal(beforePair.status, 403);

  // 2) Pair both machines using µSwarm's HMAC pairing flow.
  await request(target, 'POST', '/api/cluster/pairing', {});
  const code = target.facade.state().cluster.pairing.code;
  assert.equal((await request(controller, 'POST', '/api/cluster/pair', { peer_id: targetId, code })).status, 200);
  await stateWhen(controller, s => s.cluster.machines.some(m => m.peer_id === targetId && m.connected));

  // 3) GET /api/remote/<target>/api/state returns target's live state.
  const remoteState = await request(controller, 'GET', `/api/remote/${targetId}/api/state`);
  assert.equal(remoteState.status, 200, JSON.stringify(remoteState.body));
  assert.equal(remoteState.body.peer_id, targetId);
  assert.equal(remoteState.body.settings.nickname, 'RemoteGPU');

  // 4) PUT /api/remote/<target>/api/settings updates settings on target.
  const updated = await request(controller, 'PUT', `/api/remote/${targetId}/api/settings`, {
    nickname: 'R9700-Box',
    pipeline_gpu_devices: '0',
  });
  assert.equal(updated.status, 200, JSON.stringify(updated.body));
  assert.equal(target.facade.state().settings.nickname, 'R9700-Box');
  assert.equal(target.facade.state().settings.pipeline_gpu_devices, '0');

  // 5) GET /api/remote/<target>/api/events streams live SSE events and tears down cleanly on abort.
  const sseAbort = new AbortController();
  const sseRes = await fetch(`${controller.url}/api/remote/${targetId}/api/events`, { signal: sseAbort.signal });
  assert.equal(sseRes.status, 200);
  assert.match(sseRes.headers.get('content-type') || '', /text\/event-stream/i);
  const reader = sseRes.body!.getReader();
  const decoder = new TextDecoder();
  let buf = '';
  let sawInitial = false;
  let sawLiveUpdate = false;
  while (!sawLiveUpdate) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    for (const part of buf.split('\n\n')) {
      const line = part.trim();
      if (!line.startsWith('data: ')) continue;
      const parsed = JSON.parse(line.slice(6));
      if (!sawInitial && parsed.peer_id === targetId && parsed.settings.nickname === 'R9700-Box') {
        sawInitial = true;
        // Trigger a live change on target while SSE is open!
        await request(target, 'PUT', '/api/settings', { nickname: 'R9700-Live' });
      } else if (sawInitial && parsed.settings.nickname === 'R9700-Live') {
        sawLiveUpdate = true;
      }
    }
    const lastSep = buf.lastIndexOf('\n\n');
    if (lastSep >= 0) buf = buf.slice(lastSep + 2);
  }
  sseAbort.abort();
  assert.ok(sawInitial, 'received initial SSE state from remote peer');
  assert.ok(sawLiveUpdate, 'received live pushed SSE update from remote peer');

  // 6) Security gates: no chaining, no local-only host actions, no non-API paths.
  assert.equal((await request(controller, 'GET', `/api/remote/${targetId}/api/remote/${controllerId}/api/state`)).status, 403);
  assert.equal((await request(controller, 'POST', `/api/remote/${targetId}/api/dialog/pick`, { kind: 'directory' })).status, 403);
  assert.equal((await request(controller, 'POST', `/api/remote/${targetId}/api/models/reveal`, { model_id: 'abc' })).status, 403);
  assert.equal((await request(controller, 'GET', `/api/remote/${targetId}/index.html`)).status, 403);

  // 7) Turning allow_own_control off on target immediately blocks remote control (403).
  assert.equal((await request(target, 'PUT', '/api/settings', { allow_own_control: false })).status, 200);
  const refused = await request(controller, 'GET', `/api/remote/${targetId}/api/state`);
  assert.equal(refused.status, 403);
});
