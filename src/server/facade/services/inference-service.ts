// Answering inference requests, from a local engine or a peer, for the owner's page and API and
// for keyed API clients, and turning what went wrong into the errors the API answers with.
import { asCopy, isListingId, listingIdOf, listingOf, meetsPrecision } from '../../../shared/models/listings.ts';
import { billedRequest, worstCaseTokens } from '../../../shared/economy/credits.ts';
import { Reply } from '../../../shared/protocol/protocol.ts';
import { DEFAULT_ROUTE, imageCount, trustAllows } from '../../../shared/protocol/inference-request.ts';
import type { TrustScope } from '../../../shared/protocol/inference-request.ts';
import { replySpeed } from '../../../shared/economy/provider-score.ts';
import { EngineError } from '../../engines/engine.ts';
import { modelIdOf } from '../../engines/engine-registry.ts';
import {
  PeerDeclinedContentError, PeerError, PeerExcludedError, PeerIncapableError, PeerShortOfCreditError, PeerUnavailableError,
} from '../../network/peer-errors.ts';
import { ChatError } from '../chat-error.ts';
import { MODEL_ID_PATTERN } from '../model-id-pattern.ts';
import { log } from '../../core/logger.ts';
import type { RequestServedEvent } from '../node-events.ts';

export const CHAT_MODES = ['auto', 'local', 'p2p'];

// Answers a chat that every peer serving the model declined after its content check: the
// request was well formed, and these peers will not process what it says.
const CONTENT_REFUSED_STATUS = 422;
// Answers a request that needs what no peer serving the model does with it (tools, images,
// embeddings...): the client asked for something this model cannot give it here.
const INCAPABLE_STATUS = 400;
// Says that every peer serving the model refused for lack of credit; `retry_max_tokens` beside
// it is the longest reply the credit they told of would hold, or null when it holds none.
export const INSUFFICIENT_CREDIT = 'insufficient_credit';

// Answers a request whose own choice of peers, price limit or least bits per weight leaves no
// provider of the model: as OpenRouter answers when no endpoint matches what was asked.
const EXCLUDED_STATUS = 404;
// Answers a request through an API key whose content this node declined to process.
const CONTENT_DECLINED = 'This node declined the request after checking its content';
// Answers a request through an API key that carries images while this node takes none from peers.
const IMAGES_DECLINED = 'This node takes no images through an API key: its content check cannot read them';

// A request's route held to a key's price limit as well, part by part (`max_price_per_million`, or null for none).
function cappedRoute(route, cap) {
  if (cap === null) return route;
  const within = part => Math.min(route.max_price?.[part] ?? cap, cap);
  return { ...route, max_price: { input: within('input'), output: within('output') } };
}

// Answers requests: the owner's (`infer`) and those through an API key (`inferForKey`), from an
// engine on this device when one serves the model, else from peers through the network.
// `changed` is called when a key's request is declined, which the moderator has counted, and
// `served` with each request answered (a `request.served` event, src/server/facade/node-events.ts).
export class InferenceService {
  #settings;
  #registry;
  #network;
  #moderator;
  #apiKeys;
  #engineTrust: (url: string) => TrustScope;
  #changed;
  #served;

  constructor({ settings, registry, network, moderator, apiKeys, engineTrust = (_url: string): TrustScope => 'local', changed, served = (_event: RequestServedEvent) => {} }) {
    this.#served = served;
    this.#settings = settings;
    this.#registry = registry;
    this.#network = network;
    this.#moderator = moderator;
    this.#apiKeys = apiKeys;
    this.#engineTrust = engineTrust;
    this.#changed = changed;
  }

  // Answers a request (src/shared/protocol/inference-request.ts) from an engine on this device when one serves the
  // model, else from a peer. `model` is a model id or name; without one, the first local model
  // answers. A name that several exact models go by means the one here, else the one the most
  // peers serve. `route` is what the client asked of its providers (src/shared/protocol/inference-request.ts
  // `routePreferences`): when the model finds nobody to answer, each of its `models` is tried in
  // turn, and the rest of it chooses among peers. `onDelta(delta, modelName)` is called with each
  // piece of the reply as it is generated, and aborting `signal` stops the generation. Resolves
  // to { reply, usage, finish_reason, truncated, model, model_id, source, peer, nickname, price,
  // credits, first_token_ms, tokens_per_second }, where `reply` is the Reply and `model` the
  // model that answered. A reply that failed after some of it had been handed over resolves
  // with `truncated` set and no `usage`; one that failed before rejects, with the failure of the
  // last model tried.
  async infer({ model, request, mode, route = DEFAULT_ROUTE, onDelta, signal }) {
    // A client that names fallbacks and no model starts with the first of them, as OpenRouter does.
    const asked = model === undefined && route.models.length ? route.models : [model, ...route.models.filter(name => name !== model)];
    let failure = null;
    for (const name of asked) {
      try {
        const result = await this.#inferModel({ model: name, request, mode, route, onDelta, signal });
        const billed = billedRequest(request, result.reply, result.usage ? { usage: result.usage } : { error: 'cut short' });
        this.#served({
          role: result.source === 'local' ? 'local' : 'asked', model_id: result.model_id, peer_id: result.peer ?? null,
          prompt_tokens: billed.prompt, completion_tokens: billed.reply, credits: Number(result.credits ?? 0),
        });
        return result;
      } catch (e) {
        // A model gives way to the next only when nothing of a reply reached the client, which is
        // the only way #inferModel fails; a client that has left is waiting for none.
        if (!(e instanceof ChatError) || signal?.aborted) throw e;
        failure = e;
      }
    }
    throw failure;
  }

  async #inferModel({ model, request, mode, route, onDelta, signal }) {
    const onNetwork = this.#network.models();
    const { locals, remotes } = this.#copiesOf(model, onNetwork);
    if (model === undefined && !locals.length) throw new ChatError(400, 'Name a model: no engine on this device serves one');
    // A copy here that is less precise than the request asks for, or backed by remote helpers/hosts
    // outside `route.trust_scope`, is passed over and never silently widened.
    const allowedLocals = locals.filter(({ engine }) => trustAllows(route.trust_scope, this.#engineTrust(engine.url)));
    const local = allowedLocals.find(({ model: own }) => meetsPrecision(own.facts, route));
    const streamAs = name => ({ signal, onDelta: delta => onDelta?.(delta, name) });
    try {
      if (local && mode !== 'p2p') {
        const result = await this.#inferLocally(local, request, streamAs(local.model.name));
        return { ...result, model: local.model.name, model_id: local.model.model_id, source: 'local', peer: null, nickname: null, price: null, credits: 0 };
      }
      if (route.trust_scope === 'local') {
        if (mode === 'p2p') throw new ChatError(EXCLUDED_STATUS, 'Trust scope "local" does not allow remote peers');
        throw new ChatError(EXCLUDED_STATUS, locals.length
          ? `"${model}" is served through an engine or pool outside trust scope "local"`
          : `No on-device engine serves "${model}"`);
      }
      if (mode === 'local') {
        throw new ChatError(404, locals.length && !allowedLocals.length
          ? `"${model}" is served through an engine or pool outside trust scope "${route.trust_scope}"`
          : `No engine on this device serves "${model}"`);
      }
      if (!remotes.length) {
        // A listing is not a model anyone could serve as such, so nobody is told it was wanted.
        if (MODEL_ID_PATTERN.test(model)) this.#network.wantedHere(model);
        else if (!isListingId(model)) this.#network.wantedHere(modelIdOf(null, model), model);
        throw new ChatError(404, `No engine or peer serves "${model}"`);
      }
      try {
        const result = await this.#network.infer(remotes.map(remote => remote.model_id), request, { route, ...streamAs(remotes.length > 1 ? model : remotes[0].name) });
        return { ...result, model: remotes.find(remote => remote.model_id === result.model_id).name, source: 'p2p' };
      } catch (e) {
        // Nobody served it: that is demand, unless the content was declined, no peer could do what
        // was asked, the request's own rules left no peer to ask, the asker left, the model is held
        // here, or what was asked for is a listing and not a model.
        const demand = e instanceof PeerError && !(e instanceof PeerDeclinedContentError) && !(e instanceof PeerIncapableError) && !(e instanceof PeerExcludedError);
        if (demand && !signal?.aborted && !locals.length && remotes.length === 1) this.#network.wantedHere(remotes[0].model_id);
        throw e;
      }
    } catch (e) {
      if (e instanceof PeerDeclinedContentError) throw new ChatError(CONTENT_REFUSED_STATUS, e.message);
      if (e instanceof PeerIncapableError) throw new ChatError(INCAPABLE_STATUS, e.message);
      if (e instanceof PeerExcludedError) throw new ChatError(EXCLUDED_STATUS, e.message);
      if (e instanceof PeerUnavailableError) throw new ChatError(503, e.message);
      if (e instanceof PeerShortOfCreditError) throw new ChatError(502, e.message, { code: INSUFFICIENT_CREDIT, retry_max_tokens: e.retryMaxTokens });
      if (e instanceof EngineError || e instanceof PeerError) throw new ChatError(502, e.message);
      throw e;
    }
  }

  // What a request's `model` names: the engines here that serve it (`locals`, registry entries)
  // and the models to ask peers for (`remotes`, each { model_id, name }). Without a model it is
  // the first model here; a listing (src/shared/models/listings.ts) is every copy here and on the network; an
  // id or a name is the one exact model it names, here first, else the one the most peers serve
  // under that name.
  #copiesOf(model, onNetwork) {
    if (model === undefined) {
      const first = this.#registry.entries().slice(0, 1);
      return { locals: first, remotes: first.map(entry => entry.model) };
    }
    if (isListingId(model)) {
      const inListing = copy => listingOf(copy).listing_id === listingIdOf(model);
      const locals = this.#registry.entries().filter(({ model: own }) => inListing(asCopy(own)));
      const held = new Set(locals.map(entry => entry.model.model_id));
      return { locals, remotes: [...locals.map(entry => entry.model), ...onNetwork.filter(other => inListing(other) && !held.has(other.model_id))] };
    }
    const local = this.#registry.find(model);
    const remote = local?.model ?? onNetwork.find(other => other.model_id === model) ?? onNetwork.find(other => other.name === model);
    return { locals: local ? [local] : [], remotes: remote ? [remote] : [] };
  }

  // An engine that fails midway leaves a reply that is cut short, not one to throw away. It is
  // timed as a peer's is (src/server/network/peer-network.ts): the wait for its first piece, then the speed of the
  // rest by the tokens the engine counts.
  async #inferLocally({ engine, model }, request, { onDelta, signal }) {
    const reply = new Reply();
    const askedAt = performance.now();
    let firstAt = null;
    const timing = (tokens = 0) => ({
      first_token_ms: firstAt === null ? null : Math.round(firstAt - askedAt),
      tokens_per_second: replySpeed(tokens, performance.now() - (firstAt ?? performance.now())),
    });
    try {
      const { usage, finish_reason } = await engine.infer(model.name, request, {
        signal,
        onDelta: delta => {
          firstAt ??= performance.now();
          reply.add(delta);
          onDelta(delta);
        },
      });
      return { reply, usage, finish_reason, truncated: false, ...timing(usage?.completion_tokens) };
    } catch (e) {
      if (!(e instanceof EngineError) || reply.empty) throw e;
      log.warn('[engine] reply cut short:', e.message);
      return { reply, usage: null, finish_reason: null, truncated: true, ...timing() };
    }
  }

  // Answers a request through an API key as `infer` answers the owner's, local engines first and
  // then peers, within the key's limits: only the models it names, no reply past the tokens its
  // day has left, no peer above its price. A key holder is a stranger, so what it sends is checked
  // as a peer's is before any engine reads it, and images are refused unless `peer_images` takes them. What it used is counted against the key, as both sides of a peer request bill it.
  async inferForKey(key, { model, request, mode, route, onDelta, signal }) {
    this.#apiKeys.assertModels(key, [model, ...route.models]);
    if (imageCount(request) && !this.#settings.get('peer_images')) throw new ChatError(INCAPABLE_STATUS, IMAGES_DECLINED);
    // Reserve prompt + worst-case reply tokens before moderation so concurrent calls cannot bypass
    // `tokens_per_day` or flood a local moderation model.
    const worst = worstCaseTokens(request);
    const { left, release } = this.#apiKeys.reserveTokens(key, { prompt: worst.prompt, reply: request.max_tokens ?? 0 });
    const asked = left !== null && request.max_tokens && request.max_tokens > left ? { ...request, max_tokens: left } : request;
    try {
      if (!(await this.#moderator.check(asked, { signal })).allowed) {
        // The moderator has counted the refusal by category; nothing of the request is logged or kept.
        this.#changed();
        throw new ChatError(CONTENT_REFUSED_STATUS, CONTENT_DECLINED);
      }
      const result = await this.infer({ model, request: asked, mode: mode === 'p2p' ? 'auto' : mode, route: cappedRoute(route, key.limits.max_price_per_million), onDelta, signal });
      const billed = billedRequest(asked, result.reply, result.usage ? { usage: result.usage } : { error: 'cut short' });
      this.#apiKeys.used(key.id, { prompt_tokens: billed.prompt, completion_tokens: billed.reply, credits: result.credits });
      return result;
    } finally {
      release();
    }
  }
}
