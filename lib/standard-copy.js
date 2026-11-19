// Which exact copy of a model the network has settled on. Peers that serve the
// identical file give answers that can be compared word for word, so the more of
// them hold one copy, the more a wrong answer stands out. No list names that
// copy: it is whichever one the peers a node has reason to believe mostly serve.
//
// A fingerprint is { kind, value }. Each kind is its own space: a file hash, an
// Ollama digest and a Hugging Face revision of the very same weights differ, and
// equal values under different kinds mean nothing. Every comparison here is on
// kind and value together. A fingerprint a peer advertises is that peer's claim.
//
// Identities are free, so counting peers lets a ring of made-up nodes crown a
// copy. The rule therefore counts standing, which a ring cannot make up:
//  - Where any peer offering the model has standing with this node, a peer
//    counts for its standing as a share of `fullWeightStanding`, at most 1.
//    Peers with no standing count for nothing, however many there are, and a
//    peer with a great deal counts as one supporter, not as the whole network.
//  - Where none has standing (a node that has dealt with nobody yet), every
//    peer counts 1. That view can be staged by whoever the node is connected
//    to; `basis` says which of the two a verdict rests on so it can be shown
//    as provisional.
//  - A copy is the standard only with at least `minSupport` behind it.
//  - Once a copy is the standard it stays until another exceeds its support by
//    `switchMargin`, so two copies of nearly equal support do not take turns.
// A verdict built on standing differs from node to node, as standing does.

export const FINGERPRINT_KINDS = Object.freeze({
  FILE: 'file-sha256',
  SPLIT_FILE: 'split-sha256',
  OLLAMA: 'ollama-manifest',
  HUGGING_FACE: 'hf-revision',
});

// Supporters, in peers of full standing, a copy needs before it is called the standard.
export const MIN_SUPPORT = 3;
// The standing at which a peer counts as one whole supporter: about what serving one short reply from a small model earns.
export const FULL_WEIGHT_STANDING = 1000;
// How far past the standard's support a challenger has to be to replace it.
export const SWITCH_MARGIN = 0.25;

// A repo id cannot contain "@", so the two parts always come apart again.
const REVISION_SEPARATOR = '@';

export const huggingFaceFingerprint = (repo, revision) =>
  ({ kind: FINGERPRINT_KINDS.HUGGING_FACE, value: `${repo}${REVISION_SEPARATOR}${revision}` });

export const sameFingerprint = (a, b) => Boolean(a && b) && a.kind === b.kind && a.value === b.value;

// Kind and value as one map key that no choice of either can make collide with another pair.
const keyOf = ({ kind, value }) => JSON.stringify([kind, value]);

const byText = (a, b) => (a < b ? -1 : a > b ? 1 : 0);

// The name most of a copy's supporters give it; among equals the first in order.
function commonName(names) {
  const uses = new Map();
  for (const name of names) uses.set(name, (uses.get(name) ?? 0) + 1);
  return [...uses].sort(([a, usesA], [b, usesB]) => usesB - usesA || byText(a, b))[0][0];
}

// Judges one group of copies of a model. `copies` holds { peer_id, name, fingerprint, weight }
// per copy a peer offers: `fingerprint` is null when the peer gave none, and `weight` is this
// node's standing with the peer (absent or 0 for none). `incumbent` is the fingerprint the
// last verdict for the group called standard.
//
// Returns { standard, basis, peers, copies }: the standard fingerprint or null, 'standing' or
// 'count', how many peers offer the model at all, and per identified copy { fingerprint,
// name, peers, support }, best supported first.
export function standardCopy(copies, {
  incumbent = null, minSupport = MIN_SUPPORT, fullWeightStanding = FULL_WEIGHT_STANDING, switchMargin = SWITCH_MARGIN,
} = {}) {
  const standings = new Map(); // peer id -> its standing
  const offered = new Map(); // fingerprint key -> { fingerprint, names, supporters }
  for (const { peer_id, name, fingerprint, weight = 0 } of copies) {
    standings.set(peer_id, Math.max(weight, standings.get(peer_id) ?? 0));
    if (!fingerprint) continue;
    const key = keyOf(fingerprint);
    const copy = offered.get(key) ?? { fingerprint: { kind: fingerprint.kind, value: fingerprint.value }, names: [], supporters: new Set() };
    copy.names.push(name);
    copy.supporters.add(peer_id);
    offered.set(key, copy);
  }

  const basis = [...standings.values()].some(standing => standing > 0) ? 'standing' : 'count';
  const share = peerId => (basis === 'standing' ? Math.min(standings.get(peerId), fullWeightStanding) / fullWeightStanding : 1);
  const tallied = [...offered].map(([key, { fingerprint, names, supporters }]) => ({
    key,
    fingerprint,
    name: commonName(names),
    peers: supporters.size,
    // Added smallest first: a sum of fractions must not depend on the order the copies came in.
    support: [...supporters].map(share).sort((a, b) => a - b).reduce((sum, value) => sum + value, 0),
  })).sort((a, b) => b.support - a.support || b.peers - a.peers || byText(a.key, b.key));

  const [leader] = tallied;
  const holder = tallied.find(copy => sameFingerprint(copy.fingerprint, incumbent));
  let standard = null;
  if (holder && holder.support >= minSupport) standard = leader.support > holder.support * (1 + switchMargin) ? leader : holder;
  else if (leader && leader.support >= minSupport) standard = leader;

  return {
    standard: standard && standard.fingerprint,
    basis,
    peers: standings.size,
    copies: tallied.map(({ fingerprint, name, peers, support }) => ({ fingerprint, name, peers, support })),
  };
}

export const isStandard = (verdict, fingerprint) => sameFingerprint(verdict.standard, fingerprint);

// A comparator that puts whatever carries the standard `fingerprint` first and leaves the rest
// as they were. Sorting is stable, so sorting providers with this and then ranking them makes
// the standard copy the tie-break between providers the ranking scores alike.
export const standardFirst = standard => (a, b) => sameFingerprint(b.fingerprint, standard) - sameFingerprint(a.fingerprint, standard);

// What fetching a copy takes, for the kinds that name a place to fetch from; null for the rest.
function fetchOf({ kind, value }, name) {
  if (kind === FINGERPRINT_KINDS.OLLAMA) return { model: name, digest: value };
  if (kind === FINGERPRINT_KINDS.HUGGING_FACE) {
    const at = value.lastIndexOf(REVISION_SEPARATOR);
    return { repo: value.slice(0, at), revision: value.slice(at + 1) };
  }
  return null;
}

// What to tell an owner whose copy is not the standard: `peers` of the `of` peers offering the
// model serve the standard copy, under `name`, fetched with `fetch`. Null when there is no
// standard or the owner already has it. `comparable` is false when the owner's copy is
// identified another way (or not at all), in which case it may yet hold the same weights.
export function switchSuggestion(verdict, localFingerprint) {
  const { standard } = verdict;
  if (!standard || sameFingerprint(standard, localFingerprint)) return null;
  const { name, peers } = verdict.copies.find(copy => sameFingerprint(copy.fingerprint, standard));
  return {
    fingerprint: standard,
    name,
    peers,
    of: verdict.peers,
    comparable: localFingerprint?.kind === standard.kind,
    fetch: fetchOf(standard, name),
  };
}
