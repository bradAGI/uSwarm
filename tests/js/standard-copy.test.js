import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
  FINGERPRINT_KINDS, FULL_WEIGHT_STANDING, MIN_SUPPORT, SWITCH_MARGIN,
  huggingFaceFingerprint, isStandard, sameFingerprint, standardCopy, standardFirst, switchSuggestion,
} from '../../lib/standard-copy.js';
import { generator } from './receipt-fixtures.js';

const GROUPS = 400;
const KINDS = Object.values(FINGERPRINT_KINDS);
// Few values, so the same value turns up under several kinds and copies gather real support.
const VALUES = ['aa', 'bb', 'cc'];

const pick = (rng, list) => list[Math.floor(rng() * list.length)];
const keyOf = fingerprint => JSON.stringify([fingerprint.kind, fingerprint.value]);
const supportOf = (verdict, fingerprint) => verdict.copies.find(copy => sameFingerprint(copy.fingerprint, fingerprint))?.support ?? 0;

function shuffled(rng, list) {
  const copy = [...list];
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

const randomFingerprint = rng => ({ kind: pick(rng, KINDS), value: pick(rng, VALUES) });

// One group as a node sees it: each peer has one standing and offers one or two copies, some unidentified.
function randomGroup(rng, { weighted }) {
  const peers = Array.from({ length: 1 + Math.floor(rng() * 14) }, (_, i) => ({
    peer_id: `peer${i}`,
    weight: weighted && rng() < 0.7 ? Math.floor(rng() * 3 * FULL_WEIGHT_STANDING) : 0,
  }));
  if (weighted) peers[0].weight = 1 + Math.floor(rng() * FULL_WEIGHT_STANDING);
  return peers.flatMap(peer => Array.from({ length: 1 + Math.floor(rng() * 2) }, () => ({
    ...peer,
    name: pick(rng, ['model:q4', 'model:latest', 'org/model']),
    fingerprint: rng() < 0.15 ? null : randomFingerprint(rng),
  })));
}

const randomGroups = seed => {
  const rng = generator(seed);
  return Array.from({ length: GROUPS }, (_, i) => ({ rng, copies: randomGroup(rng, { weighted: i % 2 === 0 }) }));
};

const copyOf = (peer_id, fingerprint, weight = 0, name = 'model') => ({ peer_id, fingerprint, weight, name });
const FILE_A = { kind: FINGERPRINT_KINDS.FILE, value: 'aa' };
const FILE_B = { kind: FINGERPRINT_KINDS.FILE, value: 'bb' };

test('the copy most peers serve becomes the standard once enough of them serve it', () => {
  const few = [copyOf('p1', FILE_A), copyOf('p2', FILE_A), copyOf('p3', FILE_B)];
  assert.equal(standardCopy(few).standard, null);

  const verdict = standardCopy([...few, copyOf('p4', FILE_A), copyOf('p5', null)]);
  assert.deepEqual(verdict.standard, FILE_A);
  assert.equal(verdict.basis, 'count');
  assert.equal(verdict.peers, 5);
  assert.deepEqual(verdict.copies.map(copy => [copy.fingerprint, copy.peers, copy.support]), [[FILE_A, 3, 3], [FILE_B, 1, 1]]);
  assert.equal(isStandard(verdict, FILE_A), true);
  assert.equal(isStandard(verdict, FILE_B), false);
  assert.equal(isStandard(verdict, null), false);
  // A peer that lists the same copy twice is still one supporter.
  assert.equal(standardCopy([copyOf('p1', FILE_A), copyOf('p1', FILE_A), copyOf('p2', FILE_A)]).standard, null);
});

test('standing decides once any peer has it, and no peer counts for more than one', () => {
  const trusted = [1, 2, 3].map(i => copyOf(`trusted${i}`, FILE_A, FULL_WEIGHT_STANDING));
  const ring = Array.from({ length: 50 }, (_, i) => copyOf(`fake${i}`, FILE_B));
  const verdict = standardCopy([...trusted, ...ring]);
  assert.equal(verdict.basis, 'standing');
  assert.deepEqual(verdict.standard, FILE_A);
  assert.equal(supportOf(verdict, FILE_B), 0);

  const whale = standardCopy([copyOf('whale', FILE_B, 1e12), ...trusted.slice(0, 2)]);
  assert.equal(supportOf(whale, FILE_B), 1);
  assert.equal(whale.standard, null);

  const half = standardCopy([copyOf('p1', FILE_A, FULL_WEIGHT_STANDING / 2)], { minSupport: 0.5 });
  assert.equal(supportOf(half, FILE_A), 0.5);
  assert.deepEqual(half.standard, FILE_A);
});

test('a verdict does not depend on the order the copies are given in', () => {
  for (const { rng, copies } of randomGroups(11)) {
    const incumbent = rng() < 0.5 ? randomFingerprint(rng) : null;
    assert.deepEqual(standardCopy(shuffled(rng, copies), { incumbent }), standardCopy(copies, { incumbent }));
  }
  // A peer whose standing came with only one of its copies has that standing behind all of them.
  const uneven = [copyOf('p1', FILE_A, FULL_WEIGHT_STANDING), copyOf('p1', FILE_B)];
  assert.deepEqual(standardCopy(uneven).copies.map(copy => copy.support), [1, 1]);
  assert.deepEqual(standardCopy([...uneven].reverse()), standardCopy(uneven));
});

test('peers without standing change nothing where standing decides', () => {
  for (const { rng, copies } of randomGroups(12)) {
    const before = standardCopy(copies);
    if (before.basis !== 'standing') continue;
    const fakes = Array.from({ length: 1 + Math.floor(rng() * 200) }, (_, i) => copyOf(`fake${i}`, randomFingerprint(rng)));
    const after = standardCopy(shuffled(rng, [...copies, ...fakes]));
    assert.deepEqual(after.standard, before.standard);
    for (const copy of before.copies) assert.equal(supportOf(after, copy.fingerprint), copy.support);
    for (const copy of after.copies) assert.equal(copy.support, supportOf(before, copy.fingerprint));
  }
});

test('one more supporter, or more standing for one, never lowers a copy\'s support', () => {
  for (const { rng, copies } of randomGroups(13)) {
    const before = standardCopy(copies);
    const fingerprint = randomFingerprint(rng);
    // Standing given to a newcomer where none existed would change what is being counted, so the basis is kept.
    const weight = before.basis === 'standing' ? Math.floor(rng() * 2 * FULL_WEIGHT_STANDING) : 0;
    const joined = standardCopy([...copies, copyOf('newcomer', fingerprint, weight)]);
    assert.ok(supportOf(joined, fingerprint) >= supportOf(before, fingerprint));
    assert.equal(joined.copies.find(copy => sameFingerprint(copy.fingerprint, fingerprint)).peers,
      (before.copies.find(copy => sameFingerprint(copy.fingerprint, fingerprint))?.peers ?? 0) + 1);

    if (before.basis !== 'standing') continue;
    const raised = pick(rng, copies);
    const richer = standardCopy(copies.map(copy => (copy.peer_id === raised.peer_id ? { ...copy, weight: copy.weight + 1 + rng() * FULL_WEIGHT_STANDING } : copy)));
    for (const copy of before.copies) assert.ok(supportOf(richer, copy.fingerprint) >= copy.support);
  }
});

test('nothing is called standard below the minimum support', () => {
  for (const { rng, copies } of randomGroups(14)) {
    const minSupport = 1 + Math.floor(rng() * 5);
    const incumbent = rng() < 0.5 ? randomFingerprint(rng) : null;
    const verdict = standardCopy(copies, { minSupport, incumbent });
    const most = Math.max(0, ...verdict.copies.map(copy => copy.support));
    if (verdict.standard) assert.ok(supportOf(verdict, verdict.standard) >= minSupport);
    // Without an incumbent to hold on, the best-supported copy is the standard as soon as it qualifies.
    if (!incumbent) assert.equal(verdict.standard !== null, most >= minSupport);
    if (most < minSupport) assert.equal(verdict.standard, null);
  }
  assert.equal(standardCopy([copyOf('p1', FILE_A), copyOf('p2', FILE_A)], { incumbent: FILE_A }).standard, null);
  assert.equal(MIN_SUPPORT > 1, true);
});

test('a challenger replaces the standard only by exceeding it by the margin', () => {
  let switched = 0;
  let held = 0;
  for (const { rng, copies } of randomGroups(15)) {
    // One of the copies on offer, so the incumbent usually has support to defend.
    const incumbent = pick(rng, copies).fingerprint ?? randomFingerprint(rng);
    const minSupport = 0.5 + rng();
    const switchMargin = rng();
    const verdict = standardCopy(copies, { incumbent, minSupport, switchMargin });
    const incumbentSupport = supportOf(verdict, incumbent);
    if (incumbentSupport < minSupport) continue;
    const bar = incumbentSupport * (1 + switchMargin);
    const most = Math.max(...verdict.copies.map(copy => copy.support));
    if (sameFingerprint(verdict.standard, incumbent)) {
      assert.ok(most <= bar);
      held += most > incumbentSupport;
    } else {
      assert.ok(supportOf(verdict, verdict.standard) > bar);
      assert.equal(supportOf(verdict, verdict.standard), most);
      switched++;
    }
  }
  // Both outcomes must have come up, or the property was never put to the test.
  assert.ok(switched > 10 && held > 10, `${switched} switched, ${held} held`);

  // Two copies trading a one-peer lead: whichever was the standard stays the standard.
  const peers = (prefix, count, fingerprint) => Array.from({ length: count }, (_, i) => copyOf(`${prefix}${i}`, fingerprint));
  const close = [...peers('a', 8, FILE_A), ...peers('b', 9, FILE_B)];
  assert.deepEqual(standardCopy(close, { incumbent: FILE_A }).standard, FILE_A);
  assert.deepEqual(standardCopy(close, { incumbent: FILE_B }).standard, FILE_B);
  assert.deepEqual(standardCopy(close).standard, FILE_B);
  // Reaching the margin exactly is not exceeding it.
  const atTheBar = [...peers('a', 4, FILE_A), ...peers('b', 5, FILE_B)];
  assert.deepEqual(standardCopy(atTheBar, { incumbent: FILE_A, switchMargin: 0.25 }).standard, FILE_A);
  assert.deepEqual(standardCopy([...atTheBar, copyOf('b5', FILE_B)], { incumbent: FILE_A, switchMargin: 0.25 }).standard, FILE_B);
});

test('fingerprints of different kinds are never counted together', () => {
  for (const { copies } of randomGroups(16)) {
    const verdict = standardCopy(copies);
    const identified = copies.filter(copy => copy.fingerprint);
    assert.equal(verdict.copies.length, new Set(identified.map(copy => keyOf(copy.fingerprint))).size);
    for (const { fingerprint, peers } of verdict.copies) {
      const supporters = identified.filter(copy => copy.fingerprint.kind === fingerprint.kind && copy.fingerprint.value === fingerprint.value);
      assert.equal(peers, new Set(supporters.map(copy => copy.peer_id)).size);
    }
    assert.equal(verdict.peers, new Set(copies.map(copy => copy.peer_id)).size);
  }
  // The same digits under three kinds: together they would reach the minimum, apart none does.
  const sameValue = KINDS.slice(0, 3).map((kind, i) => copyOf(`p${i}`, { kind, value: 'aa' }));
  assert.equal(standardCopy(sameValue).standard, null);
  assert.equal(sameFingerprint({ kind: KINDS[0], value: 'aa' }, { kind: KINDS[1], value: 'aa' }), false);
  // A separator inside a kind or value must not make two fingerprints meet.
  assert.equal(standardCopy([copyOf('p1', { kind: 'a', value: 'b:c' }), copyOf('p2', { kind: 'a:b', value: 'c' })]).copies.length, 2);
});

test('ties are broken the same way every time', () => {
  const tied = [...[1, 2, 3].map(i => copyOf(`a${i}`, FILE_A)), ...[1, 2, 3].map(i => copyOf(`b${i}`, FILE_B))];
  const first = standardCopy(tied).standard;
  assert.deepEqual(standardCopy([...tied].reverse()).standard, first);
  // Equal standing behind each: the copy more peers serve is ahead.
  const broad = [...[1, 2, 3, 4].map(i => copyOf(`a${i}`, FILE_A, FULL_WEIGHT_STANDING / 2)), ...[1, 2].map(i => copyOf(`b${i}`, FILE_B, FULL_WEIGHT_STANDING))];
  assert.deepEqual(standardCopy(broad, { minSupport: 2 }).standard, FILE_A);
});

test('providers of the standard copy are asked first among otherwise equal ones', () => {
  const candidates = [
    { id: 1, fingerprint: FILE_B }, { id: 2, fingerprint: null }, { id: 3, fingerprint: FILE_A },
    { id: 4, fingerprint: { kind: FINGERPRINT_KINDS.SPLIT_FILE, value: FILE_A.value } }, { id: 5, fingerprint: FILE_A },
  ];
  assert.deepEqual([...candidates].sort(standardFirst(FILE_A)).map(c => c.id), [3, 5, 1, 2, 4]);
  assert.deepEqual([...candidates].sort(standardFirst(null)).map(c => c.id), [1, 2, 3, 4, 5]);
});

test('an owner whose copy differs is told how many peers serve the standard and how to fetch it', () => {
  const ollama = { kind: FINGERPRINT_KINDS.OLLAMA, value: 'd'.repeat(64) };
  const pulled = [copyOf('p1', ollama, 0, 'smollm:135m'), copyOf('p2', ollama, 0, 'smollm:135m'), copyOf('p3', ollama, 0, 'smollm:latest'), copyOf('p4', FILE_B, 0, 'smollm.gguf')];
  const verdict = standardCopy(pulled);
  assert.equal(switchSuggestion(verdict, ollama), null);
  assert.deepEqual(switchSuggestion(verdict, { kind: FINGERPRINT_KINDS.OLLAMA, value: 'e'.repeat(64) }), {
    fingerprint: ollama, name: 'smollm:135m', peers: 3, of: 4, comparable: true, fetch: { model: 'smollm:135m', digest: ollama.value },
  });
  // A copy identified another way may hold the same weights; the suggestion says the two cannot be compared.
  assert.equal(switchSuggestion(verdict, FILE_B).comparable, false);
  assert.equal(switchSuggestion(verdict, null).comparable, false);

  const revision = huggingFaceFingerprint('org/model-4bit', 'c'.repeat(40));
  assert.equal(revision.kind, FINGERPRINT_KINDS.HUGGING_FACE);
  const cached = standardCopy([1, 2, 3].map(i => copyOf(`p${i}`, revision, 0, 'org/model-4bit')));
  assert.deepEqual(switchSuggestion(cached, null).fetch, { repo: 'org/model-4bit', revision: 'c'.repeat(40) });

  // A file hash names no place to fetch from.
  const files = standardCopy([1, 2, 3].map(i => copyOf(`p${i}`, FILE_A)));
  assert.equal(switchSuggestion(files, FILE_B).fetch, null);
  assert.equal(switchSuggestion(standardCopy([copyOf('p1', FILE_A)]), FILE_B), null);
});
