// What the owner is told about the models of their node: whether each is shared and why not,
// how it is offered when they choose what to share, and what needs their attention. Pure, so
// the page and the tests read a model the same way. A model is a local model as the node's
// state carries it: `share_requested` (the owner's choice), `shareable` (its license does not
// forbid sharing), `capabilities` (null until it was asked), `license` and `shared` (whether
// peers are offered it, by the node's own rule).

// What peers can ask a model for. A model that can do none of them is never offered.
export const SERVICES = ['chat', 'completions', 'embeddings'];

// A model that was asked what it can do and can do nothing a peer might ask of it.
export const servesNothing = model => model.capabilities !== null && !SERVICES.some(service => model.capabilities[service]);

const unknownTerms = model => model.license.sharing === 'unknown';

const SERVES_NOTHING = 'It answered none of a chat, a completion or an embedding';
const LICENSE_FORBIDS = 'Its license does not let you share it with peers';
const LICENSE_UNKNOWN = 'Its license is not known: make sure it lets you share it';

// A model's one share state: `box` is whether the owner's choice shows as a ticked (true) or an
// unticked (false) box, or null where there is nothing to choose; `tone` and `text` what the
// list shows, a tone of `ok` or `unverified` exactly when peers are offered it; `reason` why it
// is not shared, where it is not.
export function shareState(model) {
  const offered = model.shared;
  if (!model.shareable) return { box: null, tone: 'kept', text: 'Can’t share: license forbids', reason: LICENSE_FORBIDS };
  if (model.share_requested && servesNothing(model)) return { box: null, tone: 'err', text: 'Can’t share: can’t chat', reason: SERVES_NOTHING };
  if (!model.share_requested) return { box: false, tone: offered ? 'ok' : '', text: offered ? 'Groups only' : 'Private', reason: null };
  if (model.capabilities === null) return { box: true, tone: 'kept', text: 'Checking', reason: 'Asking it what it can do before peers are offered it' };
  if (!offered) return { box: true, tone: 'kept', text: 'Out of the public network', reason: 'You are out of the public network, and share it with none of your groups' };
  return unknownTerms(model)
    ? { box: true, tone: 'unverified', text: 'Shared, no license', reason: null }
    : { box: true, tone: 'ok', text: 'Shared', reason: null };
}

// How a model is offered where the owner chooses what to share: ticked to begin with only when
// its license is known to allow sharing and it did not show it can do nothing; `selectable`
// unless its license forbids it; `reason` why it is not ticked.
export function shareChoice(model) {
  if (!model.shareable) return { selectable: false, preselected: false, reason: LICENSE_FORBIDS };
  if (servesNothing(model)) return { selectable: true, preselected: false, reason: SERVES_NOTHING };
  if (model.license.sharing !== 'allowed') return { selectable: true, preselected: false, reason: LICENSE_UNKNOWN };
  return { selectable: true, preselected: true, reason: null };
}

// What needs the owner's attention, from the engines in the node's state: each model they share
// that cannot be shared or has no known license, by model id with the reasons, and each engine
// in error. `count` is how many things that is. A model kept private needs nothing, whatever its license.
export function needsAttention(engines) {
  const models = new Map();
  for (const model of engines.flatMap(engine => engine.models)) {
    if (!model.share_requested) continue;
    const reasons = [
      !model.shareable && LICENSE_FORBIDS,
      model.shareable && servesNothing(model) && SERVES_NOTHING,
      model.shareable && unknownTerms(model) && LICENSE_UNKNOWN,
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
