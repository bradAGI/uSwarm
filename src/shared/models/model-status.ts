// What the owner is told about the models of their node: whether each is shared and why not,
// how it is offered when they choose what to share, and what needs their attention. Pure, so
// the page and the tests read a model the same way. A model is a local model as the node's
// state carries it: `share_requested` (the owner's choice), `shareable` (its license does not
// forbid sharing), `capabilities` (null until it was asked), `license`, `public_override` (the
// owner's choice to offer it publicly in spite of its license), and `shared` and `shared_publicly`
// (whether peers, and strangers on the public network, are offered it, by the node's own rule).

// What peers can ask a model for. A model that can do none of them is never offered.
export const SERVICES = ['chat', 'completions', 'embeddings'];

// A model that was asked what it can do and can do nothing a peer might ask of it.
export const servesNothing = model => model.capabilities !== null && !SERVICES.some(service => model.capabilities[service]);

const unknownTerms = model => model.license.sharing === 'unknown';

const SERVES_NOTHING = 'It answered none of a chat, a completion or an embedding';
const LICENSE_FORBIDS = 'Its license does not let you share it with peers';
const LICENSE_UNKNOWN = 'The license is unclear. Review public sharing for this model individually in Library.';
const LICENSE_UNCLEAR = 'The license is unclear. Public sharing requires permission or your override.';
const OVERRIDE_WARNING = 'You offer it publicly although its license doesn’t clearly allow that: you are responsible for having the right to';

// A model's one share state: `box` is whether the owner's choice shows as a ticked (true) or an
// unticked (false) box, or null where there is nothing to choose; `tone` and `text` what the
// list shows, a tone of `ok` or `unverified` exactly when peers are offered it, `unverified`
// when strangers are offered it on the owner's word alone; `reason` why it is not shared as
// asked, where it is not; `overridable` whether the owner can offer it publicly in spite of a
// license that neither allows nor forbids that (`public_override`). Whether peers are offered
// it, publicly (`shared_publicly`) or at all (`shared`), is the node's own rule, never decided here.
export function shareState(model) {
  const offered = model.shared;
  const overridable = model.shareable && unknownTerms(model);
  const state = fields => ({ ...fields, overridable });
  if (!model.shareable) return state({ box: null, tone: 'kept', text: 'Can’t share: license forbids', reason: LICENSE_FORBIDS });
  if (model.share_requested && servesNothing(model)) return state({ box: null, tone: 'err', text: 'Can’t share: can’t chat', reason: SERVES_NOTHING });
  if (!model.share_requested) return state({ box: false, tone: offered ? 'ok' : '', text: offered ? 'Groups only' : 'Private', reason: null });
  // Before the check below: a model kept from the public network and shared with no group is never asked what it can do.
  if (overridable && !model.public_override) return state({ box: true, tone: offered ? 'ok' : 'kept', text: offered ? 'Groups only' : 'Public sharing blocked', reason: LICENSE_UNCLEAR });
  if (model.capabilities === null) return state({ box: true, tone: 'kept', text: 'Checking', reason: 'Asking it what it can do before peers are offered it' });
  if (model.shared_publicly) {
    return unknownTerms(model)
      ? state({ box: true, tone: 'unverified', text: 'Public (your override)', reason: null })
      : state({ box: true, tone: 'ok', text: 'Shared', reason: null });
  }
  if (!offered) return state({ box: true, tone: 'kept', text: 'Out of the public network', reason: 'You are out of the public network, and share it with none of your groups' });
  return state({ box: true, tone: 'ok', text: 'Groups only', reason: 'You are out of the public network, so only your groups are offered it' });
}

// Bulk actions only add usable models with known permission and no private-only grant.
// The chooser still lets the owner withdraw an existing request if permission changes.
export function shareChoice(model, groups: { shared_models: string[] }[] = []) {
  const blocked = (reason: string) => ({ selectable: model.share_requested, preselected: false, reason });
  if (!model.shareable) return blocked(LICENSE_FORBIDS);
  if (!model.share_requested && groups.some(group => group.shared_models.includes(model.name))) {
    return blocked('Private group access only. Choose Public on this model in Library to change it.');
  }
  if (servesNothing(model)) return blocked(SERVES_NOTHING);
  if (model.license.sharing !== 'allowed') return blocked(LICENSE_UNKNOWN);
  return { selectable: true, preselected: true, reason: null };
}

// What needs the owner's attention, from the engines in the node's state: each model they share
// that cannot be shared or has no known license, by model id with the reasons, and each engine
// in error. `count` is how many things that is. A model kept private needs nothing, whatever its license.
export function needsAttention(engines, groups: { shared_models: string[] }[] = []) {
  const privateShares = new Set(groups.flatMap(group => group.shared_models));
  const models = new Map();
  for (const model of engines.flatMap(engine => engine.models)) {
    if (!model.share_requested && !privateShares.has(model.name)) continue;
    const reasons = [
      !model.shareable && LICENSE_FORBIDS,
      model.shareable && servesNothing(model) && SERVES_NOTHING,
      model.shareable && unknownTerms(model) && (model.share_requested && model.public_override ? OVERRIDE_WARNING : LICENSE_UNCLEAR),
    ].filter(Boolean);
    if (reasons.length) models.set(model.model_id, reasons);
  }
  const broken = engines.filter(engine => engine.error).map(({ url, error }) => ({ url, error }));
  return { models, engines: broken, count: models.size + broken.length };
}

// Which machine an engine runs on, as the owner should see it: null for this machine (a loopback
// address), otherwise the host in its address. The engine's address is the only place this shows:
// a model served over the LAN or a tunnel runs elsewhere even though this node shares it.
export function engineHost(url) {
  let host;
  try {
    host = new URL(url).hostname;
  } catch (e) {
    // An address that is not a URL names no machine; the Engines settings say what is wrong with it.
    if (e instanceof TypeError) return null;
    throw e;
  }
  return host === 'localhost' || host === '[::1]' || /^127\./.test(host) ? null : host;
}
