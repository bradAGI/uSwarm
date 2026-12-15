// The asking side of the network: which peers to ask for a model and in what order, asking them
// in turn, and booking and checking the reply.
import { billedRequest, longestReplyWithin, worstCaseTokens } from '../../shared/economy/credits.ts';
import { meetsPrecision } from '../../shared/models/listings.ts';
import { cost, withinPriceLimit } from '../../shared/economy/pricing.ts';
import { Reply } from '../../shared/protocol/protocol.ts';
import { DEFAULT_ROUTE, capabilitiesNeeded } from '../../shared/protocol/inference-request.ts';
import type { Route } from '../../shared/protocol/inference-request.ts';
import { afterFailure, afterSuccess, replySpeed, routeProviders } from '../../shared/economy/provider-score.ts';
import { PaymentError } from '../payments/payment-error.ts';
import {
  CANCELED, PeerDeclinedContentError, PeerError, PeerExcludedError, PeerIncapableError, PeerRepricedError, PeerShortOfCreditError, PeerUnavailableError,
  PeerWantsPaymentError,
} from './peer-errors.ts';
import { partyOf } from './party-of.ts';
import { log } from '../core/logger.ts';

// A spot check compares the first words two copies write (src/shared/economy/spot-check.ts), which holds only
// at temperature 0, and only for an answer: a thinking model's first words would be reasoning.
const probeRequest = (messages, maxTokens) => ({ kind: 'chat', messages, max_tokens: maxTokens, temperature: 0, thinking: false });

// Whether an offer is one a request's route allows: within its price limit, part by part, and of
// a copy as precise as it asks for (src/shared/models/listings.ts), by what the offer claims of its weights.
const withinRoute = (offer, route) =>
  ['input', 'output'].every(part => !route.max_price?.[part] || offer.price[part] <= route.max_price[part]) && meetsPrecision(offer, route);
const able = (offer, needed) => needed.every(capability => offer.capabilities.includes(capability));

// The asking side of the network: which peers to ask for a model and in what order, asking
// them in turn (paying one that sells credit when the owner allows it), booking the reply that
// came, what this node learns of each peer from how it answered, and the spot checks that follow
// a chat. `peers()` gives one session per connected peer and `isLive(session)` whether a
// session's peer is still connected; `requests` (src/server/network/peer-requests.ts) carries each
// request to a peer and `payments` (src/server/network/peer-payments.ts) buys credit.
export class PeerAsker {
  #settings;
  #registry;
  #accounting;
  #cashier;
  #spotChecks;
  #memory;
  #requests;
  #payments;
  #peers;
  #isLive;
  #changed;
  #replyInactivityMs;

  constructor({ settings, registry, accounting, cashier, spotChecks, memory, requests, payments, peers, isLive, changed, replyInactivityMs }) {
    this.#settings = settings;
    this.#registry = registry;
    this.#accounting = accounting;
    this.#cashier = cashier;
    this.#spotChecks = spotChecks;
    this.#memory = memory;
    this.#requests = requests;
    this.#payments = payments;
    this.#peers = peers;
    this.#isLive = isLive;
    this.#changed = changed;
    this.#replyInactivityMs = replyInactivityMs;
  }

  // Asks the peers that serve any of `modelIds` (one exact model, or the copies of one listing),
  // and can do what `request` (src/shared/protocol/inference-request.ts) needs, until one answers: in the order `route`
  // (src/shared/protocol/inference-request.ts `routePreferences`) asks for, balanced when it asks for none, and only those
  // it allows. `onDelta` gets each piece of the reply as it arrives, and aborting `signal` cancels
  // the request at the peer. Once a peer has sent part of a reply the reply is that peer's alone:
  // if it then stops, what arrived is returned as `truncated` instead of being continued with
  // another peer's. A chat may be followed by a spot check of a provider of the model that
  // answered, or of the first asked for (src/server/economy/spot-checks.ts), which probes by chatting.
  // `mayPay` false keeps the request from buying credit, whatever the owner allows: only the
  // owner's own requests may spend the wallet.
  async infer(modelIds, request, { route = DEFAULT_ROUTE, mayPay = true, onDelta, signal }: { route?: Readonly<Route>; mayPay?: boolean; onDelta?: (delta: any) => void; signal?: AbortSignal } = {}) {
    let answered = null;
    try {
      const result = await this.#infer(modelIds, request, route, { mayPay, onDelta, signal });
      answered = result.model_id;
      return result;
    } finally {
      if (request.kind === 'chat') this.#spotCheck(answered ?? modelIds[0]);
    }
  }

  async #infer(modelIds, request, route, { mayPay, onDelta, signal }) {
    const needed = capabilitiesNeeded(request);
    const serving = this.#offersOf(modelIds);
    if (!serving.length) throw new PeerError('No peer serves this model right now');
    const capable = serving.filter(({ offer }) => able(offer, needed));
    if (!capable.length) throw new PeerIncapableError(`No peer that serves this model says it can do what the request needs (${needed.join(', ')})`);
    // A price counts in the ranking by what it could make this request cost.
    const worstCase = worstCaseTokens(request);
    const affordable = capable.flatMap(({ session, modelId }) => {
      const offer = this.#affordable(session, modelId);
      const peerId = session.remotePeerId;
      return offer ? [{
        session, peerId, modelId, offer, cost: cost(worstCase, offer.price), warm: offer.loaded,
        standing: this.#accounting.standingWith(peerId), observations: this.#memory.observations(peerId, modelId), failedChecks: this.#spotChecks.failed(peerId, modelId),
      }] : [];
    });
    if (!affordable.length) throw new PeerError('Every peer that serves this model asks more than your price limit');
    const checked = affordable.filter(candidate => !candidate.failedChecks);
    if (!checked.length) throw new PeerError('Every peer that serves this model within your price limit failed spot checks: its answers are not those of this model');
    const queue = routeProviders(checked.filter(({ offer }) => withinRoute(offer, route)), performance.now(), route);
    if (!queue.length) throw new PeerExcludedError('No peer that serves this model is one the request allows: its peers, price limit, quantizations or least bits per weight rule out every one');

    const failures = [];
    // What each peer that refused for lack of credit asked, and the credit it says this node has there.
    const shortOf = [];
    const repriced = new Set();
    // What peers that refused for lack of credit offered to sell, the candidates to pay before
    // asking again, and the peers a payment was tried with. Credit is bought only once every peer
    // has been asked without it, and once per peer.
    const quotes = new Map();
    const payFirst = new Set();
    const paid = new Set();
    // The queue can grow while it is walked: a peer whose price moved, or that sells credit, is asked once more, after the others.
    for (const candidate of queue) {
      if (signal?.aborted) throw new PeerError(CANCELED);
      const { session, peerId, modelId } = candidate;
      const offer = this.#affordable(session, modelId);
      if (!offer || !withinRoute(offer, route)) {
        failures.push(new PeerError('A peer no longer offers this model within your price limit'));
        continue;
      }
      let reply;
      let boughtAmount = 0n;
      try {
        if (payFirst.has(candidate) && !paid.has(session)) {
          paid.add(session);
          boughtAmount = await this.#payments.buyCredit(session, quotes.get(session));
          if (signal?.aborted) throw new PeerError('Request canceled');
        }
        reply = await this.#requests.send(session, modelId, request, offer.price, { onDelta, signal });
      } catch (e) {
        if (e instanceof PaymentError) {
          if (['settlement_failed', 'not_on_chain', 'no_answer'].includes(e.reason)) {
            this.#cashier.notServedBy(peerId);
          }
          failures.push(new PeerError(`No credit was bought from a peer (${e.reason}): ${e.message}`));
          continue;
        }
        // A caller that has left is not waiting for another peer, and its leaving says nothing about this one.
        if (!(e instanceof PeerError) || signal?.aborted) throw e;
        failures.push(e);
        if (e instanceof PeerShortOfCreditError) shortOf.push({ credit: session.creditToSpend ?? 0, price: offer.price });
        // A peer that sells credit is not held to have failed: it is paid, after the others, and asked again.
        if (e instanceof PeerWantsPaymentError && mayPay && this.#cashier.paying && !quotes.has(session)) {
          quotes.set(session, e.quote);
          payFirst.add(candidate);
          queue.push(candidate);
          continue;
        }
        const expectedAmount = BigInt(quotes.get(session)?.required?.accepts?.[0]?.amount ?? '0');
        const paidEnough = paid.has(session) && boughtAmount >= expectedAmount;
        if (paidEnough && (e instanceof PeerShortOfCreditError || e instanceof PeerDeclinedContentError || e instanceof PeerRepricedError)) {
          log.warn(`[p2p] ${peerId} was paid and did not serve the request; it is not paid again until this node restarts`);
          this.#cashier.notServedBy(peerId);
        }
        // A peer that declined the content did what it is there to do, and the next one may judge
        // otherwise; one that cannot do what was asked had said so before its catalog was read.
        if (e instanceof PeerDeclinedContentError || e instanceof PeerIncapableError) continue;
        // A stale price is this node's outdated view, so it does not count against the peer.
        if (!(e instanceof PeerRepricedError)) {
          this.observe(peerId, modelId, seen => afterFailure(seen, performance.now()));
        } else if (!repriced.has(candidate)) {
          repriced.add(candidate);
          queue.push(candidate);
        }
        continue;
      }
      const { credits, tokens } = await this.#book(session, modelId, request, offer.price, reply, signal);
      return {
        reply: reply.reply, usage: reply.usage, finish_reason: reply.finishReason, truncated: Boolean(reply.failure),
        model_id: modelId, peer: peerId, nickname: session.nickname, price: offer.price, credits,
        tokens_per_second: replySpeed(tokens, reply.generationMs), first_token_ms: reply.waitMs,
      };
    }
    if (failures.every(e => e instanceof PeerDeclinedContentError)) {
      throw new PeerDeclinedContentError('Every peer that serves this model declined the request after checking its content');
    }
    if (failures.every(e => e instanceof PeerIncapableError)) {
      throw new PeerIncapableError(`No peer that serves this model would do what the request needs (${needed.join(', ')}): ${failures.map(e => e.message).join('; ')}`);
    }
    const reasons = failures.map(e => e.message).join('; ');
    if (failures.every(e => e instanceof PeerShortOfCreditError)) {
      const longest = Math.max(0, ...shortOf.map(({ credit, price }) => longestReplyWithin(request, credit, price) ?? 0));
      throw new PeerShortOfCreditError(`No peer answered: ${reasons}`, longest || null);
    }
    // Peers that were only busy or repricing free up by themselves, so the caller is told when nothing else stood in the way.
    const Failure = failures.every(e => e instanceof PeerUnavailableError) ? PeerUnavailableError : PeerError;
    throw new Failure(`No peer answered: ${reasons}`);
  }

  // The sessions of the peers that offer a model, one per peer.
  #providersOf(modelId) {
    return [...this.#peers()].filter(session => session.models.some(model => model.model_id === modelId));
  }

  // Every offer of any of `modelIds`, as { session, modelId, offer }: one per peer and model.
  #offersOf(modelIds) {
    return [...this.#peers()].flatMap(session =>
      session.models.filter(model => modelIds.includes(model.model_id)).map(offer => ({ session, modelId: offer.model_id, offer })));
  }

  // Books a reply a peer gave this node at `price`, and notes how the peer did. Resolves to
  // what it cost, and to the tokens written that it was billed for.
  async #book(session, modelId, request, price, reply, signal?: AbortSignal) {
    const { usage, failure, jobId, nonce } = reply;
    const peerId = session.remotePeerId;
    const billed = billedRequest(request, reply.reply, failure ? { error: failure.message } : { usage });
    const credits = cost(billed, price);
    if (!failure) {
      // Speed is measured in the tokens the reply is billed for, not in the count the peer reports,
      // and from the first fragment on: the wait before it grows with the prompt this node sent,
      // so it would make a peer look slow for the questions it was asked. Embeddings are all
      // reading, and say nothing of how fast a peer writes.
      this.observe(peerId, modelId, seen => afterSuccess(seen, billed.reply, billed.reply ? reply.generationMs : 0, reply.waitMs));
    } else if (!signal?.aborted) {
      // A reply that stopped midway is a failure however much of it arrived.
      this.observe(peerId, modelId, seen => afterFailure(seen, performance.now()));
      log.warn('[p2p] reply cut short:', failure.message);
    }
    // A reply that cost nothing leaves no trace: nothing is booked and no receipt is expected.
    if (credits > 0) await this.#accounting.used({ peer: partyOf(session), jobId, modelId, price, nonce }, billed);
    return { credits, tokens: billed.reply };
  }

  // Lets the spot checks probe a provider of a model now and then, against this node's own copy when it holds one.
  #spotCheck(modelId) {
    const providers = this.#providersOf(modelId).map(session => ({ peerId: session.remotePeerId, ask: (messages, maxTokens) => this.#probe(session, modelId, messages, maxTokens) }));
    const own = this.#registry.entries().find(({ model }) => model.model_id === modelId && model.capabilities?.chat !== false);
    this.#spotChecks.consider(modelId, providers, own && (async (messages, maxTokens) => {
      const reply = new Reply();
      await own.engine.infer(own.model.name, probeRequest(messages, maxTokens), {
        onDelta: delta => reply.add(delta),
        signal: AbortSignal.timeout(this.#replyInactivityMs),
      });
      return reply.text;
    }));
  }

  // Asks one provider a probe as it would ask any request, and bills it the same way. Resolves to
  // { text, credits }, or to null when the provider did not answer it whole. A probe that fails
  // is not held against the provider: the requests it serves for the owner are what count.
  async #probe(session, modelId, messages, maxTokens) {
    const offer = this.#affordable(session, modelId);
    if (!offer || !this.#isLive(session)) return null;
    let reply;
    try {
      reply = await this.#requests.send(session, modelId, probeRequest(messages, maxTokens), offer.price, {});
    } catch (e) {
      if (!(e instanceof PeerError)) throw e;
      return null;
    }
    const { credits } = await this.#book(session, modelId, probeRequest(messages, maxTokens), offer.price, reply);
    return reply.failure ? null : { text: reply.reply.text, credits };
  }

  // The peer's current offer for a model, unless it asks more than this node's owner will pay.
  // The active size of this node's own copy, when it holds one, is believed over the size the peer claims.
  #affordable(session, modelId) {
    const offer = session.models.find(model => model.model_id === modelId);
    if (!offer) return null;
    const others = [...this.#peers()]
      .filter(other => other.remotePeerId !== session.remotePeerId)
      .flatMap(other => other.models.filter(model => model.model_id === modelId).map(model => model.price));
    const own = this.#registry.models().find(model => model.model_id === modelId);
    const within = withinPriceLimit(offer.price, {
      others,
      activeBytes: own ? own.facts.active_bytes : offer.active_bytes,
      multiple: this.#settings.get('max_price'),
      ceiling: this.#settings.get('price_cap_per_million'),
    });
    return within ? offer : null;
  }

  // Notes how a peer did with a model (src/shared/economy/provider-score.ts), kept across restarts in the network memory.
  observe(peerId, modelId, update) {
    this.#memory.observe(peerId, modelId, update(this.#memory.observations(peerId, modelId)));
    this.#changed();
  }
}
