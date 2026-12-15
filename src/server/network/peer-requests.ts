// The requests of ours that peers are answering, from the `request` sent to the closing
// `response`: their fragments, the silence allowed and any credit offered for sale.
import { randomUUID } from 'node:crypto';

import { newNonce } from '../../shared/protocol/identity.ts';
import { CREDIT_REFUSAL, Reply, deltaFits } from '../../shared/protocol/protocol.ts';
import { PeerError, PeerWantsPaymentError, REFUSALS } from './peer-errors.ts';
import type { PeerSession } from './peer-session.ts';

// No tokenizer averages this many characters per token, so a reply past it is not what was asked for.
// Every fragment renews the timeout, and without this a peer could keep a reply going forever.
const MAX_REPLY_CHARS_PER_TOKEN = 64;
const MAX_FRAGMENTS_SLACK = 64;

// The requests of ours that peers are answering, from the `request` this node sends to the
// provider's closing `response`: the fragments as they arrive, the silence allowed between them,
// and any credit the provider offers to sell before it refuses. `changed` is called when one
// starts or ends, and `syncTransferTimer` after the count of requests in flight changes. A peer
// that sends nothing for `replyInactivityMs` while it owes a reply is given up on.
export class PeerRequests {
  #changed;
  #syncTransferTimer;
  #replyInactivityMs;
  #pending = new Map(); // job id -> a request of ours a peer is answering, see send

  constructor({ changed, syncTransferTimer, replyInactivityMs }) {
    this.#changed = changed;
    this.#syncTransferTimer = syncTransferTimer;
    this.#replyInactivityMs = replyInactivityMs;
  }

  // How many requests of ours peers are answering now.
  get size() {
    return this.#pending.size;
  }

  // The requests in flight, as the page lists them; `rateOf(chars, since)` is how fast text came.
  transfers(rateOf) {
    return [...this.#pending.entries()].map(([jobId, job]) => ({
      id: jobId,
      direction: 'asking',
      peer_id: job.session.remotePeerId,
      nickname: job.session.nickname,
      model_id: job.modelId,
      started_at: job.sentWallAt,
      tokens_per_second: rateOf(job.reply.writtenChars, job.firstTextAt),
    }));
  }

  // Asks one peer. Rejects when it failed before sending any of its reply; otherwise resolves
  // to { reply, usage, finishReason, failure, generationMs, waitMs, jobId, nonce }, where `reply` is the
  // Reply as received and a reply that stopped midway has a `failure` and no `usage`. `waitMs`
  // runs from the request to its first fragment, null when none came. The job
  // id and the nonce are what its receipt will be known by.
  send(session: PeerSession, modelId, request, price, { onDelta, signal }) {
    if (signal?.aborted) return Promise.reject(new PeerError('Request canceled'));
    return new Promise((resolve, reject) => {
      const jobId = randomUUID();
      const nonce = newNonce();
      const cancel = () => session.send({ type: 'cancel', job_id: jobId });
      const maxFragments = request.kind === 'embedding'
        ? request.input.length
        : (request.max_tokens ?? 0) * MAX_REPLY_CHARS_PER_TOKEN + MAX_FRAGMENTS_SLACK;
      this.#pending.set(jobId, {
        session, modelId, resolve, reject, cancel, onDelta, signal, nonce, request,
        reply: new Reply(), fragments: 0, maxFragments,
        sentAt: performance.now(), sentWallAt: Date.now(), firstTextAt: null, timeout: null, maxLength: (request.max_tokens ?? 0) * MAX_REPLY_CHARS_PER_TOKEN,
        // The credit the peer offers to sell, if it says so before it refuses.
        quote: null,
      });
      this.#changed();
      this.#syncTransferTimer();
      this.#awaitMore(jobId);
      // The job stays open after a cancel: the peer's closing message is what tells this node
      // that it has every fragment the peer sent, so both book the same text.
      signal?.addEventListener('abort', cancel, { once: true });
      session.send({ type: 'request', job_id: jobId, model_id: modelId, price, nonce, request });
    });
  }

  // Starts the wait for the peer's next message over again.
  #awaitMore(jobId) {
    const job = this.#pending.get(jobId);
    clearTimeout(job.timeout);
    job.timeout = setTimeout(() => this.#abandon(jobId, `Nothing arrived for ${this.#replyInactivityMs / 1000}s`), this.#replyInactivityMs);
  }

  // Gives up on a peer that is still connected, and tells it so that it stops generating.
  #abandon(jobId, reason) {
    this.#pending.get(jobId).cancel();
    this.#finish(jobId, null, new PeerError(reason));
  }

  // Ends a request of ours: with the peer's `usage` when the reply is whole, else with the `failure`.
  #finish(jobId, usage, failure, finishReason = null) {
    const job = this.#pending.get(jobId);
    this.#pending.delete(jobId);
    clearTimeout(job.timeout);
    job.signal?.removeEventListener('abort', job.cancel);
    this.#syncTransferTimer();
    this.#changed();
    if (failure && job.reply.empty) return job.reject(failure);
    const now = performance.now();
    job.resolve({
      reply: job.reply, usage, finishReason, failure, generationMs: now - (job.firstTextAt ?? now),
      waitMs: job.firstTextAt === null ? null : Math.round(job.firstTextAt - job.sentAt), jobId, nonce: job.nonce,
    });
  }

  // A peer's `fragment` of a reply to a request of ours.
  received(session, { type, job_id, ...delta }) {
    const job = this.#pending.get(job_id);
    if (job?.session !== session) return;
    if (!deltaFits(job.request, delta)) return this.#abandon(job_id, 'The peer sent a reply that does not fit the request');
    if (delta.embedding && job.reply.embeddings[delta.embedding.index] !== undefined) {
      return this.#abandon(job_id, 'The peer sent a duplicate embedding');
    }
    if (delta.tool_call) {
      const { index, name, arguments: args } = delta.tool_call;
      if (!name && !args && job.reply.toolCalls[index]?.id) {
        return this.#abandon(job_id, 'The peer sent an empty tool call fragment');
      }
    }
    if (++job.fragments > job.maxFragments) {
      return this.#abandon(job_id, 'The peer sent too many fragments');
    }
    job.firstTextAt ??= performance.now();
    job.reply.add(delta);
    if (!job.signal?.aborted) job.onDelta?.(delta);
    if (job.reply.writtenChars > job.maxLength) this.#abandon(job_id, 'The reply ran longer than the tokens asked for can hold');
    else this.#awaitMore(job_id);
  }

  // A peer's closing `response` to a request of ours.
  settled(session, { job_id, usage = null, finish_reason: finishReason = null, error }) {
    const job = this.#pending.get(job_id);
    if (job?.session !== session) return;
    const failure = error === undefined ? null
      : error === CREDIT_REFUSAL && job.quote ? new PeerWantsPaymentError(error, job.quote)
        : new (REFUSALS.get(error) ?? PeerError)(error);
    this.#finish(job_id, usage, failure, finishReason);
  }

  // A peer's `payment_required`: the credit it offers to sell before it refuses a request of ours.
  quoted(session, { job_id, required, binding }) {
    const job = this.#pending.get(job_id);
    if (job?.session === session) job.quote = { required, binding };
  }

  // A closed connection can never answer, so its requests end now instead of waiting out the timeout.
  disconnected(session) {
    for (const [jobId, job] of this.#pending) {
      if (job.session === session) this.#finish(jobId, null, new PeerError('Peer disconnected'));
    }
  }
}
