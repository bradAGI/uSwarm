import assert from 'node:assert/strict';
import test from 'node:test';

import { InferenceService } from '../../../src/server/facade/services/inference-service.ts';
import { PeerAsker } from '../../../src/server/network/peer-asker.ts';
import { PeerExcludedError } from '../../../src/server/network/peer-errors.ts';
import { NO_OBSERVATIONS } from '../../../src/shared/economy/provider-score.ts';
import { InvalidRequestError, routePreferences } from '../../../src/shared/protocol/inference-request.ts';
import { Reply } from '../../../src/shared/protocol/protocol.ts';
import { requestRouting } from '../../../src/shared/ui/conversations.ts';

test('routePreferences validates uswarm.trust_scope and rejects unknown scopes', () => {
  assert.equal(routePreferences({}).trust_scope, null);
  assert.equal(routePreferences({ uswarm: { trust_scope: 'local' } }).trust_scope, 'local');
  assert.equal(routePreferences({ uswarm: { trust_scope: 'own' } }).trust_scope, 'own');
  assert.equal(routePreferences({ uswarm: { trust_scope: 'groups' } }).trust_scope, 'groups');
  assert.equal(routePreferences({ uswarm: { trust_scope: 'public' } }).trust_scope, 'public');
  assert.throws(() => routePreferences({ uswarm: { trust_scope: 'friends' } }), InvalidRequestError);

  assert.deepEqual(
    requestRouting({ route: null, trust_scope: 'local' }, [], { local: true }),
    { mode: 'local', uswarm: { trust_scope: 'local' } },
  );
  assert.deepEqual(
    requestRouting({ route: null, trust_scope: 'public' }, [], { local: false }),
    { mode: 'p2p' },
  );
});

test('InferenceService enforces trust_scope across local engines, pools and peer fallback', async () => {
  const model = { model_id: 'm1', name: 'llama-test', facts: {}, capabilities: { chat: true } };
  const fakeEngine = (url: string) => ({
    url,
    async infer(_model: string, _req: unknown, { onDelta }: { onDelta?: (d: any) => void }) {
      onDelta?.({ text: `from ${url}` });
      return { usage: { prompt_tokens: 4, completion_tokens: 2 }, finish_reason: 'stop' };
    },
  });

  const poolEntry = { engine: fakeEngine('http://127.0.0.1:48001'), model };
  let peerCalls = 0;
  const service = new InferenceService({
    settings: { get: () => [] },
    registry: { entries: () => [poolEntry], find: () => poolEntry },
    network: {
      models: () => [{ model_id: 'm1', name: 'llama-test' }],
      wantedHere: () => {},
      infer: async () => {
        peerCalls++;
        throw new PeerExcludedError('No peer within trust scope');
      },
    },
    moderator: null,
    apiKeys: null,
    engineTrust: () => 'public',
    changed: () => {},
  });

  const req = { kind: 'chat', messages: [{ role: 'user', content: 'hi' }], max_tokens: 16 };

  // Trust scope "local" must refuse a public GPU pool AND must never call remote peers.
  await assert.rejects(
    () => service.infer({ model: 'm1', request: req, mode: 'auto', route: routePreferences({ uswarm: { trust_scope: 'local' } }), onDelta: () => {}, signal: undefined }),
    /outside trust scope "local"/,
  );
  assert.equal(peerCalls, 0);

  // Trust scope "own" refuses the public GPU pool and falls through to network.infer (which also enforces trust_scope).
  await assert.rejects(
    () => service.infer({ model: 'm1', request: req, mode: 'local', route: routePreferences({ uswarm: { trust_scope: 'own' } }), onDelta: () => {}, signal: undefined }),
    /outside trust scope "own"/,
  );

  // Trust scope "public" allows the public GPU pool.
  const ok = await service.infer({ model: 'm1', request: req, mode: 'auto', route: routePreferences({ uswarm: { trust_scope: 'public' } }), onDelta: () => {}, signal: undefined });
  assert.equal(ok.source, 'local');
});

test('PeerAsker filters peers and failover strictly by route.trust_scope', async () => {
  const peerOffer = {
    model_id: 'm1',
    name: 'llama-test',
    capabilities: ['chat'],
    price: { input: 100, output: 100 },
    loaded: true,
    active_bytes: 1e9,
  };
  const makeSession = (peerId: string) => ({
    remotePeerId: peerId,
    nickname: peerId.slice(0, 6),
    models: [peerOffer],
    creditToSpend: 1_000_000,
  });

  const ownId = 'a'.repeat(32);
  const groupId = 'b'.repeat(32);
  const strangerId = 'c'.repeat(32);
  const asked: string[] = [];

  const asker = new PeerAsker({
    settings: {
      get: (key: string) => (key === 'own_machines' ? [ownId] : key === 'max_price' ? 10 : key === 'price_cap_per_million' ? 1e9 : null),
    },
    registry: { models: () => [], entries: () => [] },
    accounting: { standingWith: () => 0, used: async () => {} },
    spotChecks: { failed: () => false, consider: () => {} },
    memory: { observations: () => NO_OBSERVATIONS, observe: () => {} },
    requests: {
      send: async (session) => {
        asked.push(session.remotePeerId);
        const reply = new Reply();
        reply.add({ text: 'ok' });
        return { reply, usage: { prompt_tokens: 1, completion_tokens: 1 }, finishReason: 'stop', failure: null, generationMs: 10, waitMs: 5, jobId: 'j1', nonce: 'n1' };
      },
    },
    peers: () => [makeSession(strangerId), makeSession(groupId), makeSession(ownId)],
    isLive: () => true,
    sharesGroupWith: peerId => peerId === groupId,
    changed: () => {},
    replyInactivityMs: 5000,
  });

  const req = { kind: 'chat', messages: [{ role: 'user', content: 'hi' }], max_tokens: 16 };

  // "local" rejects every remote peer immediately.
  await assert.rejects(
    () => asker.infer(['m1'], req, { route: routePreferences({ uswarm: { trust_scope: 'local' } }) }),
    PeerExcludedError,
  );
  assert.deepEqual(asked, []);

  // "own" asks ONLY ownId, even if provider.only tries to name strangerId.
  await assert.rejects(
    () => asker.infer(['m1'], req, { route: routePreferences({ provider: { only: [strangerId] }, uswarm: { trust_scope: 'own' } }) }),
    PeerExcludedError,
  );
  const ownRes = await asker.infer(['m1'], req, { route: routePreferences({ uswarm: { trust_scope: 'own' } }) });
  assert.equal(ownRes.peer, ownId);

  // "groups" allows groupId and ownId, but rejects strangerId.
  await assert.rejects(
    () => asker.infer(['m1'], req, { route: routePreferences({ provider: { only: [strangerId] }, uswarm: { trust_scope: 'groups' } }) }),
    PeerExcludedError,
  );
  const grpRes = await asker.infer(['m1'], req, { route: routePreferences({ provider: { only: [groupId] }, uswarm: { trust_scope: 'groups' } }) });
  assert.equal(grpRes.peer, groupId);
});
