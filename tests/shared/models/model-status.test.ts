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
