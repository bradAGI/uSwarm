// The serving side of the network: admits a peer's request step by step, runs the content check,
// serves it from a local engine, then books and receipts it.
import { billedRequest, worstCaseTokens } from '../../shared/economy/credits.ts';
import { cost, samePrice } from '../../shared/economy/pricing.ts';
import { BUSY_REFUSAL, CAPABILITY_REFUSAL, CONTENT_REFUSAL, COUNTERSIGN_REFUSAL, CREDIT_REFUSAL, IMAGES_REFUSAL, PRICE_REFUSAL, Reply, UNMETERED_REFUSAL, wireDeltas } from '../../shared/protocol/protocol.ts';
import { capabilitiesNeeded } from '../../shared/protocol/inference-request.ts';
import { CANCELED } from './peer-errors.ts';
import { partyOf } from './party-of.ts';
import type { PeerSession } from './peer-session.ts';
import { log } from '../core/logger.ts';

const HEX_MODEL_ID = /^[0-9a-f]{64}$/;
const GENERIC_ENGINE_FAILURE = 'The inference server could not complete the request';
const UNKNOWN_MODEL_WINDOW_MS = 10_000;
const UNKNOWN_MODEL_MAX_PER_WINDOW = 10;

// A peer request an engine here is working on.
interface ServingJob {
  session: any;
  jobId: string;
  modelId: string;
  controller: AbortController;
  sent: any;
  startedAt: number;
  firstTextAt: number | null;
}

// The serving side of the network: answers a peer's `request` from a local engine, within what
// this node allows. A request is admitted step by step (receipts countersigned, model offered,
// capabilities, sharing rules, posted price, slots, credit), judged by the content check, served
// fragment by fragment, then booked and receipted. `offers` (src/server/network/model-offers.ts) says
// what the peer is offered and at what price; `admits()` whether peers are served right now;
// `isLive(session)` whether a session's peer is still connected; `tellCredit(session)` tells a
// peer what it may spend here; `noteDemand(model, busy)` moves a model's price; `knownAs(modelId)`
// is what peers say of a model; `changed` is called when the requests being served change, and
// `syncTransferTimer` after their count does. An engine silent for `replyInactivityMs` is stopped.
export class PeerServer {
  #settings;
  #accounting;
  #moderator;
  #offers;
  #wanted;
  #knownAs;
  #admits;
  #sharesGroupWith;
  #isLive;
  #tellCredit;
  #noteDemand;
  #changed;
  #syncTransferTimer;
  #replyInactivityMs;
  #served;
  #serving = new Set<ServingJob>(); // { session, jobId, modelId, controller } per peer request an engine is working on
  #unknownModelRate = new Map<string, { resetAt: number; count: number }>();

  constructor({
    settings, accounting, moderator, offers, wanted, knownAs, admits, sharesGroupWith, isLive, tellCredit, noteDemand, changed,
    syncTransferTimer, replyInactivityMs, served = (_event: Record<string, unknown>) => {},
  }) {
    this.#served = served;
    this.#settings = settings;
    this.#accounting = accounting;
    this.#moderator = moderator;
    this.#offers = offers;
    this.#wanted = wanted;
    this.#knownAs = knownAs;
    this.#admits = admits;
    this.#sharesGroupWith = sharesGroupWith;
    this.#isLive = isLive;
    this.#tellCredit = tellCredit;
    this.#noteDemand = noteDemand;
    this.#changed = changed;
    this.#syncTransferTimer = syncTransferTimer;
    this.#replyInactivityMs = replyInactivityMs;
  }

  // How many peer requests engines here are working on now.
  get size() {
    return this.#serving.size;
  }

  // The peer requests being served, as the page lists them; `rateOf(chars, since)` is how fast text went.
  transfers(rateOf) {
    return [...this.#serving].map(job => ({
      id: job.jobId,
      direction: 'serving',
      peer_id: job.session.remotePeerId,
      nickname: job.session.nickname,
      model_id: job.modelId,
      started_at: job.startedAt,
      tokens_per_second: rateOf(job.sent.writtenChars, job.firstTextAt),
    }));
  }

  // Stops generating every reply `stops({ session, jobId, modelId })` says nobody is to read any more.
  abortWhere(stops) {
    for (const job of this.#serving) if (stops(job)) job.controller.abort();
  }

  // Answers a peer from a local engine, within what this node allows.
  async serve(session: PeerSession, { job_id, model_id, price, nonce, request }) {
    const peerId = session.remotePeerId;
    const refuse = (reason, quiet = false) => {
      if (!quiet) log.warn('[p2p] request not served:', reason);
      session.send({ type: 'response', job_id, error: reason });
    };
    for (const active of this.#serving) {
      if (active.session.remotePeerId === peerId && active.jobId === job_id) {
        return refuse('Duplicate job id');
      }
    }
    if (this.#accounting.withholdsReceipts(peerId)) return refuse(COUNTERSIGN_REFUSAL);
    const local = this.#offers.findOffered(model_id, session);
    if (!local) {
      const now = Date.now();
      let bucket = this.#unknownModelRate.get(peerId);
      if (!bucket || now >= bucket.resetAt) {
        bucket = { resetAt: now + UNKNOWN_MODEL_WINDOW_MS, count: 0 };
        this.#unknownModelRate.set(peerId, bucket);
        if (this.#unknownModelRate.size > 512) {
          const oldest = this.#unknownModelRate.keys().next().value;
          if (oldest) this.#unknownModelRate.delete(oldest);
        }
      }
      bucket.count++;
      const withinLimit = bucket.count <= UNKNOWN_MODEL_MAX_PER_WINDOW;
      if (withinLimit && HEX_MODEL_ID.test(model_id)) this.#wanted.asked(this.#knownAs(model_id), peerId);
      return refuse('Model not served here', !withinLimit);
    }
    // A request this node does not take for the model is no demand for it, and moves no price.
    const offered = this.#offers.capabilitiesOffered(local.model);
    const missing = capabilitiesNeeded(request).filter(capability => !offered.includes(capability));
    if (missing.length) return refuse(missing.includes('images') && local.model.capabilities.images ? IMAGES_REFUSAL : CAPABILITY_REFUSAL);
    // Refused as busy, so the asker moves on to another peer; demand is not counted against a node that is not serving.
    if (!this.#admits()) return refuse(BUSY_REFUSAL);
    // Both sides bill at the price in the request, so it is served only while that is the posted price.
    if (!samePrice(price, this.#offers.price(local.model))) return refuse(PRICE_REFUSAL);
    // The engine is asked for no more than this node allows; embeddings generate nothing to limit.
    const asked = request.max_tokens ? { ...request, max_tokens: Math.min(request.max_tokens, this.#settings.get('max_tokens')) } : request;
    // The prompt's cost is known before anything is generated, so it is set aside with the reply's worst case.
    const worstCase = cost(worstCaseTokens(asked), price);
    // Paired machines and Private Group members share freely with zero credit limits;
    // with BitTorrent-style idle seeding on (default), public seeders also serve
    // a peer up to a bounded idle allowance while idle (0 active requests), or while busy
    // if the peer has verified contribution (served us or holds backed receipts reaching us).
    const trustedCoop = this.#settings.get('own_machines').includes(peerId) || this.#sharesGroupWith(peerId);
    const peerIsContributing = this.#accounting.hasVerifiedContribution(peerId);
    const idleUnchoke = this.#settings.get('idle_seeding')
      && (this.#serving.size === 0 || peerIsContributing);
    if (this.#serving.size >= this.#settings.get('max_concurrent')) {
      // Only creditworthy demand at the posted price moves the price.
      if (trustedCoop || this.#accounting.creditLeft(peerId) >= worstCase) this.#noteDemand(local.model, true);
      return refuse(BUSY_REFUSAL);
    }
    let unchoked = false;
    let release = trustedCoop ? () => {} : this.#accounting.reserve(peerId, worstCase);
    if (!release && idleUnchoke) {
      release = this.#accounting.reserveIdle(peerId, worstCase);
      unchoked = Boolean(release);
    }
    if (!release) {
      this.#tellCredit(session);
      return refuse(CREDIT_REFUSAL);
    }

    const sent = new Reply();
    const job: ServingJob = { session, jobId: job_id, modelId: local.model.model_id, controller: new AbortController(), sent, startedAt: Date.now(), firstTextAt: null };
    this.#serving.add(job);
    this.#syncTransferTimer();
    this.#changed();
    let usage;
    let finishReason;
    let failure = null;
    let publicFailure = null;
    let declined = false;
    let engineTimer = null;
    const resetEngineTimer = () => {
      clearTimeout(engineTimer);
      engineTimer = setTimeout(() => job.controller.abort(), this.#replyInactivityMs);
      engineTimer.unref();
    };
    try {
      // The slot and the credit are held while the request is judged, so a safety model is
      // asked no more often than the engines are. No engine sees a request that is declined.
      declined = !(await this.#moderator.check(request, { signal: job.controller.signal })).allowed;
      if (!declined) {
        resetEngineTimer();
        ({ usage, finish_reason: finishReason } = await local.engine.infer(local.model.name, asked, {
          signal: job.controller.signal,
          // Forwarded at once and never batched: what this node holds back is what the peer
          // would not have if the connection dropped, though this node generated it. A piece the
          // wire would not take is never sent, and so is billed by neither side.
          onDelta: delta => {
            resetEngineTimer();
            job.firstTextAt ??= performance.now();
            for (const piece of wireDeltas(delta)) {
              session.send({ type: 'fragment', job_id, ...piece });
              sent.add(piece);
            }
          },
        }));
      }
    } catch (e) {
      failure = job.controller.signal.aborted ? CANCELED : e.message;
      // Only send protocol sentinels verbatim; never leak internal engine URLs or backend stack details to peers.
      publicFailure = failure === CANCELED || failure === UNMETERED_REFUSAL ? failure : GENERIC_ENGINE_FAILURE;
    } finally {
      clearTimeout(engineTimer);
      this.#serving.delete(job);
      this.#syncTransferTimer();
      release();
      this.#changed();
    }
    if (declined) {
      // The moderator has counted the refusal by category for the owner; nothing of the conversation is logged or kept.
      return refuse(CONTENT_REFUSAL);
    }
    // Billed against the request's own `max_tokens`, the one number both sides hold. When this
    // node's limit is lower, a reply that stopped early can cost a little more than was set
    // aside for it, because its text is billed at its bound and not at the engine's count.
    const billed = billedRequest(request, sent, failure ? { error: failure } : { usage });
    if (failure) log.warn('[p2p] reply not finished:', failure);
    const credits = cost(billed, price);
    const hasCost = credits > 0;
    // Served is what was billed, or a whole reply that came to nothing; a reply that failed first was not.
    if (hasCost || !failure) {
      this.#served({ role: 'served', model_id, peer_id: session.remotePeerId, prompt_tokens: billed.prompt, completion_tokens: billed.reply, credits: Number(credits) });
    }
    // Book and prepare the receipt offer BEFORE sending `response` so `response` and `receipt_offer`
    // go out back-to-back, and a peer cannot dodge receipt accountability by disconnecting in the gap.
    const offer = hasCost
      ? await this.#accounting.served({ peer: partyOf(session), jobId: job_id, modelId: model_id, price, nonce }, billed, { unchoked })
      : null;
    // A peer that has gone cannot be told how its reply ended; it books what it received.
    if (this.#isLive(session)) {
      session.send(failure ? { type: 'response', job_id, error: publicFailure } : { type: 'response', job_id, usage, finish_reason: finishReason });
    }
    if (!hasCost) {
      // A whole reply that came to nothing was still served; one that failed first was not. Neither has a receipt.
      if (!failure) this.#noteDemand(local.model, false);
      return;
    }
    if (offer && this.#isLive(session)) {
      session.send({ type: 'receipt_offer', job_id, offer });
      this.#tellCredit(session);
    } else if (offer && failure) {
      // The link dropped mid-reply before an offer could even be delivered; the consumer received
      // at most a partial prefix, so don't penalize it for an undeliverable offer.
      this.#accounting.cancelAwaited(peerId, job_id);
    }
    this.#noteDemand(local.model, false);
  }
}
