import { test } from 'node:test';
import assert from 'node:assert/strict';

import { SERVICES, engineHost, needsAttention, shareChoice, shareState } from '../../../src/shared/models/model-status.ts';

const PERMISSIONS = ['allowed', 'unknown', 'forbidden'];
const CAPABILITIES = [
  null,
  { chat: true, completions: true, embeddings: false, tools: false, images: false },
  { chat: false, completions: false, embeddings: true, tools: false, images: false },
  { chat: false, completions: false, embeddings: false, tools: false, images: false },
];

// Every local model the node can describe, as the state carries it: what its owner asked, what
// its license lets it do, what it showed it can do, and whether peers are offered it.
function* everyModel() {
  let index = 0;
  for (const sharing of PERMISSIONS) {
    for (const capabilities of CAPABILITIES) {
      for (const shareRequested of [false, true]) {
        for (const shared of [false, true]) {
          for (const publicOverride of [false, true]) {
            for (const sharedPublicly of [false, true]) {
              const shareable = sharing !== 'forbidden';
              const servesSomething = capabilities !== null && SERVICES.some(service => capabilities[service]);
              // Peers are offered a model only when its license and its abilities allow it, and the
              // public network only one its owner shares whose license allows it or that they override.
              if (shared && !(shareable && servesSomething)) continue;
              if (sharedPublicly && !(shared && shareRequested && (sharing === 'allowed' || (shareable && publicOverride)))) continue;
              yield {
                model_id: `m${index++}`, name: `model ${index}`, share_requested: shareRequested, shared, shared_publicly: sharedPublicly, public_override: publicOverride,
                shareable, capabilities, license: { license: sharing === 'unknown' ? 'unknown' : 'Some-License', sharing },
              };
            }
          }
        }
      }
    }
  }
}

const servesNothing = model => model.capabilities !== null && !SERVICES.some(service => model.capabilities[service]);

test('a model has one share state: a ticked box only beside a model the owner shares, and no box where nothing could be shared', () => {
  for (const model of everyModel()) {
    const state = shareState(model);
    const label = JSON.stringify(model);
    // A ticked box is the owner's choice to share, and an unticked one the choice not to.
    if (state.box !== null) assert.equal(state.box, model.share_requested, label);
    // Where the license forbids sharing, or the model was asked to share and can do nothing a peer asks, there is no box to tick.
    assert.equal(state.box === null, !model.shareable || (model.share_requested && servesNothing(model)), label);
    // A model peers are offered never reads as anything else, and one they are not never reads as shared.
    assert.equal(['ok', 'unverified'].includes(state.tone), model.shared, label);
    assert.ok(state.text && (state.box !== null || state.reason), label);
  }
});

test('a model public only on its owner\'s word reads as such, one kept to groups by its license says why, and the override is offered exactly where the license neither allows nor forbids sharing', () => {
  for (const model of everyModel()) {
    const state = shareState(model);
    const label = JSON.stringify(model);
    assert.equal(state.tone === 'unverified', model.shared_publicly && model.license.sharing !== 'allowed', label);
    assert.equal(state.overridable, model.shareable && model.license.sharing !== 'allowed', label);
    if (model.share_requested && !model.shared_publicly && state.box !== null) assert.ok(state.reason, label);
  }
});

// The exact words for each case, so that the wrong state with a plausible text cannot pass.
const CHATS = { chat: true, completions: true, embeddings: false, tools: false, images: false };
const NOTHING = { chat: false, completions: false, embeddings: false, tools: false, images: false };
const model = (fields = {}) => ({
  share_requested: true, shared: false, shared_publicly: false, public_override: false, shareable: true,
  capabilities: CHATS, license: { license: 'Apache-2.0', sharing: 'allowed' }, ...fields,
});
const UNCLEAR = { license: { license: 'unknown', sharing: 'unknown' } };
const FORBIDDEN = { shareable: false, license: { license: 'Some-License', sharing: 'forbidden' } };

test('each share state says exactly what it is and why', () => {
  const said = m => { const { tone, text, reason, box } = shareState(m); return { box, tone, text, reason }; };
  const cases: Array<[string, object, object]> = [
    ['forbidden by its license', model(FORBIDDEN), { box: null, tone: 'kept', text: 'Can’t share: license forbids', reason: 'Its license does not let you share it with peers' }],
    ['shared but answers nothing', model({ capabilities: NOTHING }), { box: null, tone: 'err', text: 'Can’t share: can’t chat', reason: 'It answered none of a chat, a completion or an embedding' }],
    ['not shared', model({ share_requested: false }), { box: false, tone: '', text: 'Private', reason: null }],
    ['not shared, offered to a group', model({ share_requested: false, shared: true }), { box: false, tone: 'ok', text: 'Groups only', reason: null }],
    ['unclear license, no override', model({ ...UNCLEAR }), { box: true, tone: 'kept', text: 'Public sharing blocked', reason: 'The license is unclear. Public sharing requires permission or your override.' }],
    ['unclear license, no override, in a group', model({ ...UNCLEAR, shared: true }), { box: true, tone: 'ok', text: 'Groups only', reason: 'The license is unclear. Public sharing requires permission or your override.' }],
    ['not asked yet', model({ capabilities: null }), { box: true, tone: 'kept', text: 'Checking', reason: 'Asking it what it can do before peers are offered it' }],
    ['shared publicly', model({ shared: true, shared_publicly: true }), { box: true, tone: 'ok', text: 'Shared', reason: null }],
    ['shared publicly on the owner\'s word', model({ ...UNCLEAR, public_override: true, shared: true, shared_publicly: true }), { box: true, tone: 'unverified', text: 'Public (your override)', reason: null }],
    ['out of the public network, in no group', model(), { box: true, tone: 'kept', text: 'Out of the public network', reason: 'You are out of the public network, and share it with none of your groups' }],
    ['out of the public network, in a group', model({ shared: true }), { box: true, tone: 'ok', text: 'Groups only', reason: 'You are out of the public network, so only your groups are offered it' }],
  ];
  for (const [what, m, expected] of cases) assert.deepEqual(said(m), expected, what);
  // The override is offered only where the license neither allows nor forbids sharing.
  assert.deepEqual([model(UNCLEAR), model(), model(FORBIDDEN)].map(m => shareState(m).overridable), [true, false, false]);
});

test('each model left unticked in the chooser says exactly why', () => {
  assert.deepEqual(shareChoice(model({ share_requested: false })), { selectable: true, preselected: true, reason: null });
  assert.equal(shareChoice(model(FORBIDDEN)).reason, 'Its license does not let you share it with peers');
  assert.equal(shareChoice(model({ capabilities: NOTHING })).reason, 'It answered none of a chat, a completion or an embedding');
  assert.equal(shareChoice(model(UNCLEAR)).reason, 'The license is unclear. Review public sharing for this model individually in Library.');
  assert.equal(shareChoice(model({ share_requested: false, name: 'm' }), [{ shared_models: ['m'] }]).reason, 'Private group access only. Choose Public on this model in Library to change it.');
});

test('the models offered ticked for sharing are those whose license is known to allow it and that did not show they can do nothing', () => {
  for (const model of everyModel()) {
    const choice = shareChoice(model);
    const label = JSON.stringify(model);
    assert.equal(choice.preselected, model.license.sharing === 'allowed' && !servesNothing(model), label);
    // The chooser can revoke any existing request but only add eligible public models.
    assert.equal(choice.selectable, model.share_requested || choice.preselected, label);
    // Every model left unticked says why.
    assert.equal(choice.reason === null, choice.preselected, label);
  }
});

test('what needs attention is a model shared with no known license, one its owner shares that cannot be, and an engine in error', () => {
  const models = [...everyModel()];
  const engines = [{ url: 'http://a/v1', error: null, models }, { url: 'http://b/v1', error: 'connect ECONNREFUSED', models: [] }];
  const attention = needsAttention(engines);
  for (const model of models) {
    const flagged = model.share_requested && (!model.shareable || servesNothing(model) || model.license.sharing === 'unknown');
    assert.equal(attention.models.has(model.model_id), flagged, JSON.stringify(model));
    if (flagged) assert.ok(attention.models.get(model.model_id).length > 0, JSON.stringify(model));
  }
  assert.deepEqual(attention.engines, [{ url: 'http://b/v1', error: 'connect ECONNREFUSED' }]);
  assert.equal(attention.count, attention.models.size + 1);
  // A node whose models are all private and whose engines answer has nothing to look at.
  assert.equal(needsAttention([{ url: 'http://a/v1', error: null, models: models.filter(model => !model.share_requested) }]).count, 0);
});

test('an engine on this machine has no host to name, and one on another machine is named by its host', () => {
  for (const url of ['http://localhost:8080/v1', 'http://127.0.0.1:11434/v1', 'http://127.1.2.3:8000/v1', 'http://[::1]:8080/v1', 'http://LOCALHOST:8080/v1']) {
    assert.equal(engineHost(url), null, url);
  }
  assert.equal(engineHost('http://192.168.0.198:8900/v1'), '192.168.0.198');
  assert.equal(engineHost('https://ai-server.local/v1'), 'ai-server.local');
  assert.equal(engineHost('http://[fd00::5]:8000/v1'), '[fd00::5]');
  // An address that is not a URL names nothing rather than throwing while the list is drawn.
  assert.equal(engineHost('not a url'), null);
});

test('an unclear license still needs attention when shared only with a private group', () => {
  const models = [...everyModel()].filter(model => !model.share_requested && model.shareable && model.license.sharing === 'unknown');
  const names = models.filter((_, i) => i % 2 === 0).map(model => model.name);
  const attention = needsAttention([{ models }], [{ shared_models: names }]);
  for (const model of models) assert.equal(attention.models.has(model.model_id), names.includes(model.name));
});

test('a group-only model is never preselected for public sharing, even with a permissive license', () => {
  for (const model of everyModel()) {
    if (model.share_requested) continue;
    const choice = shareChoice(model, [{ shared_models: [model.name] }]);
    assert.equal(choice.preselected, false, JSON.stringify(model));
    assert.equal(choice.selectable, false, JSON.stringify(model));
    assert.ok(choice.reason);
  }
});
