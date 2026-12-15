import { test } from 'node:test';
import assert from 'node:assert/strict';

import { FULL_WEIGHT_STANDING, MIN_SUPPORT, betterSupportedCopy } from '../../../src/shared/models/standard-copy.ts';
import { generator } from '../../support/receipt-fixtures.ts';

const RUNS = 400;
const LABEL = 'Qwen3 0.6B';
const fileOf = value => ({ kind: 'sha256', value: value.repeat(32) });

const supporters = (count, standing = 0, prefix = 'p') => Array.from({ length: count }, (_, i) => ({ peer_id: `${prefix}${i}`, standing }));
const copyOf = (model_id, backers, overrides = {}) => ({ model_id, label: LABEL, name: `${model_id}:latest`, fingerprint: fileOf(model_id), supporters: backers, ...overrides });
const OWN = copyOf('aa', []);

test('another copy of the same name is pointed out once enough peers serve it, and more than serve the owner\'s', () => {
  assert.equal(betterSupportedCopy(OWN, []), null);
  assert.equal(betterSupportedCopy(OWN, [copyOf('bb', supporters(MIN_SUPPORT - 1))]), null);

  const popular = copyOf('bb', supporters(MIN_SUPPORT));
  assert.deepEqual(betterSupportedCopy(OWN, [popular]), {
    model_id: 'bb', name: 'bb:latest', fingerprint: fileOf('bb'), peers: MIN_SUPPORT, basis: 'count', fetch: null,
  });
  // The owner's copy is as well served: there is nothing to tell.
  assert.equal(betterSupportedCopy(copyOf('aa', supporters(MIN_SUPPORT, 0, 'q')), [popular]), null);
  // Among several, the one the most peers serve.
  assert.equal(betterSupportedCopy(OWN, [popular, copyOf('cc', supporters(MIN_SUPPORT + 2, 0, 'r'))]).model_id, 'cc');
});

test('only a fingerprinted copy of other weights under the same name is ever pointed out', () => {
  const crowd = supporters(MIN_SUPPORT + 3);
  for (const other of [
    copyOf('aa', crowd),
    copyOf('bb', crowd, { label: 'Qwen3 1.7B' }),
    copyOf('bb', crowd, { label: LABEL.toLowerCase() }),
    copyOf('bb', crowd, { fingerprint: null }),
  ]) assert.equal(betterSupportedCopy(OWN, [other]), null, JSON.stringify(other));
});

test('a copy fetched from a repository comes with the repository and the revision, a file with neither', () => {
  const revision = 'c'.repeat(40);
  const fromHub = copyOf('bb', supporters(MIN_SUPPORT), { fingerprint: { kind: 'hf-revision', value: `mlx-community/qwen3-0.6b-4bit@${revision}` } });
  assert.deepEqual(betterSupportedCopy(OWN, [fromHub]).fetch, { repo: 'mlx-community/qwen3-0.6b-4bit', revision });
  assert.equal(betterSupportedCopy(OWN, [copyOf('bb', supporters(MIN_SUPPORT), { fingerprint: { kind: 'sha256-parts', value: 'b'.repeat(64) } })]).fetch, null);
});

test('where anyone has standing, peers with none count for nothing however many they are', () => {
  const ring = copyOf('bb', supporters(50, 0, 'ring'));
  const trusted = copyOf('cc', supporters(MIN_SUPPORT, FULL_WEIGHT_STANDING, 'known'));
  assert.equal(betterSupportedCopy(OWN, [ring]).basis, 'count');
  const verdict = betterSupportedCopy(OWN, [ring, trusted]);
  assert.deepEqual([verdict.model_id, verdict.basis, verdict.peers], ['cc', 'standing', MIN_SUPPORT]);

  // One peer of standing behind the owner's copy is enough for the ring to stop counting at all.
  assert.equal(betterSupportedCopy(copyOf('aa', supporters(1, 1, 'mine')), [ring]), null);
  // A peer counts as one supporter at most, and for its share below that.
  assert.equal(betterSupportedCopy(OWN, [copyOf('bb', supporters(MIN_SUPPORT - 1, 100 * FULL_WEIGHT_STANDING))]), null);
  assert.equal(betterSupportedCopy(OWN, [copyOf('bb', supporters(2 * MIN_SUPPORT - 1, FULL_WEIGHT_STANDING / 2))]), null);
  assert.equal(betterSupportedCopy(OWN, [copyOf('bb', supporters(2 * MIN_SUPPORT, FULL_WEIGHT_STANDING / 2))]).model_id, 'bb');
  // Owing a node does not count against the copy a peer serves, nor for it.
  assert.equal(betterSupportedCopy(OWN, [copyOf('bb', [...supporters(MIN_SUPPORT, FULL_WEIGHT_STANDING), ...supporters(4, -5000, 'debtor')])]).model_id, 'bb');
});

test('whatever peers claim, the verdict does not depend on the order they came in, and made-up peers never move it once standing exists', () => {
  const rng = generator(11);
  const pick = list => list[Math.floor(rng() * list.length)];
  const shuffled = list => list.map(item => [rng(), item]).sort(([a], [b]) => a - b).map(([, item]) => item);
  for (let run = 0; run < RUNS; run++) {
    const weighted = run % 2 === 0;
    const backers = prefix => Array.from({ length: Math.floor(rng() * 8) }, (_, i) => ({
      peer_id: `${prefix}${i}`, standing: weighted && rng() < 0.7 ? Math.floor(rng() * 3 * FULL_WEIGHT_STANDING) : 0,
    }));
    const own = copyOf('aa', backers('own'));
    const others = ['bb', 'cc', 'dd'].map(id => copyOf(id, backers(id), { label: pick([LABEL, LABEL, 'another']), fingerprint: rng() < 0.2 ? null : fileOf(id) }));
    const verdict = betterSupportedCopy(own, others);

    assert.deepEqual(betterSupportedCopy(own, shuffled(others).map(copy => ({ ...copy, supporters: shuffled(copy.supporters) }))), verdict);
    if (verdict) {
      const chosen = others.find(copy => copy.model_id === verdict.model_id);
      assert.ok(chosen.fingerprint && chosen.label === own.label && verdict.peers === chosen.supporters.length && verdict.peers >= MIN_SUPPORT, `run ${run}`);
    }
    if (verdict?.basis !== 'standing' && !own.supporters.some(peer => peer.standing > 0)) continue;
    // A ring of identities with no standing, serving a copy of its own or joining any other, changes nothing.
    const ring = supporters(40, 0, 'ring');
    assert.deepEqual(betterSupportedCopy(own, [...others, copyOf('ee', ring)]), verdict);
    assert.deepEqual(betterSupportedCopy(own, others.map(copy => (copy.model_id === verdict?.model_id ? copy : { ...copy, supporters: [...copy.supporters, ...ring] }))), verdict);
  }
});
