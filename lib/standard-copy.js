// Which copy of a model most of the network serves. A model is its exact weights, so
// the same model in another file is another entry, and an owner whose file few peers
// hold may want to know that many hold a different one under the same name: peers that
// serve the identical file give answers that can be compared word for word.
//
// Nothing here ranks, hides or replaces a copy. It only finds what to tell the owner.
//
// Identities are free, so counting peers lets a ring of made-up nodes make a copy look
// popular. Support is therefore counted in standing, which a ring cannot make up:
//  - Where any peer serving one of the copies has standing with this node, a peer
//    counts for its standing as a share of `fullWeightStanding`, at most 1. Peers with
//    no standing count for nothing, however many there are.
//  - Where none has standing (a node that has dealt with nobody yet), every peer
//    counts 1. That view can be staged by whoever the node is connected to; `basis`
//    says which of the two a suggestion rests on so it can be shown as provisional.

// Supporters, in peers of full standing, another copy needs before it is suggested.
export const MIN_SUPPORT = 3;
// The standing at which a peer counts as one whole supporter: about what serving one short reply from a small model earns.
export const FULL_WEIGHT_STANDING = 1000;

const HF_REVISION = 'hf-revision';
// A repository id cannot contain "@", so the two parts always come apart again.
const REVISION_SEPARATOR = '@';

// What fetching a copy takes, for the one kind of fingerprint that names a place to fetch
// from. A file's hash says what the file must be and not where it is.
export function fetchOf({ kind, value }) {
  if (kind !== HF_REVISION) return null;
  const at = value.lastIndexOf(REVISION_SEPARATOR);
  return { repo: value.slice(0, at), revision: value.slice(at + 1) };
}

// Finds the copy to point out to the owner of `own`, or null. `own` and each of `others`
// are { model_id, label, name, fingerprint, supporters }: `label` is what the copy calls
// itself, `fingerprint` is null for a copy nobody fingerprinted, and `supporters` holds
// { peer_id, standing } per peer that serves it, with that peer's standing here. A copy in
// `others` is a peer's claim from end to end.
//
// The copy returned has the same label as `own`, other weights, a fingerprint, at least
// `minSupport` behind it and more than `own` has. It comes as { model_id, name,
// fingerprint, peers, basis, fetch }: `basis` is 'standing' or 'count', and `fetch` is
// { repo, revision } where the fingerprint names one, else null.
export function betterSupportedCopy(own, others, { minSupport = MIN_SUPPORT, fullWeightStanding = FULL_WEIGHT_STANDING } = {}) {
  const rivals = others.filter(copy => copy.label === own.label && copy.model_id !== own.model_id && copy.fingerprint);
  const basis = [own, ...rivals].some(copy => copy.supporters.some(({ standing }) => standing > 0)) ? 'standing' : 'count';
  const share = ({ standing }) => (basis === 'standing' ? Math.min(Math.max(standing, 0), fullWeightStanding) / fullWeightStanding : 1);
  // Added smallest first: a sum of fractions must not depend on the order the peers came in.
  const supportOf = copy => copy.supporters.map(share).sort((a, b) => a - b).reduce((sum, value) => sum + value, 0);
  const [best] = rivals
    .map(copy => ({ copy, support: supportOf(copy) }))
    .sort((a, b) => b.support - a.support || b.copy.supporters.length - a.copy.supporters.length || (a.copy.model_id < b.copy.model_id ? -1 : 1));
  if (!best || best.support < minSupport || best.support <= supportOf(own)) return null;
  const { model_id, name, fingerprint, supporters } = best.copy;
  return { model_id, name, fingerprint, peers: supporters.length, basis, fetch: fetchOf(fingerprint) };
}
