import { UNMETERED_REFUSAL } from './protocol.js';

// A peer with nothing behind it is refused once its balance (served to us minus received
// from us) would fall below this.
export const DEFAULT_REFUSE_THRESHOLD = -2048;
// The most credit a peer gets on the strength of receipts this node took no part in: as
// much again as a newcomer gets on trust.
export const DEFAULT_UNCONFIRMED_CREDIT_CAP = -DEFAULT_REFUSE_THRESHOLD;
// The most all peers together may owe on trust: room for a handful of newcomers, not for a crowd.
export const DEFAULT_NEWCOMER_BUDGET = 8 * -DEFAULT_REFUSE_THRESHOLD;

// Tokenizers differ between engines, so neither side can recount the other's
// tokens. Both can count characters: ordinary text runs to about four visible
// characters per token, while whitespace mostly rides along inside word tokens
// and is the cheapest thing to pad a reply with, so it counts for far less.
const VISIBLE_CHARS_PER_TOKEN = 4;
const WHITESPACE_CHARS_PER_TOKEN = 16;
// Short replies tokenize worse than the average, and engines count tokens that leave no text.
const TEXT_SLACK_TOKENS = 4;

// The most tokens a text is taken to hold, whatever its provider reports.
export function textTokenBound(text) {
  const whitespace = text.length - text.replace(/\s/g, '').length;
  return Math.ceil((text.length - whitespace) / VISIBLE_CHARS_PER_TOKEN)
    + Math.ceil(whitespace / WHITESPACE_CHARS_PER_TOKEN)
    + TEXT_SLACK_TOKENS;
}

// What a chat template adds around each message: its role and the marks that open and close it.
const MESSAGE_OVERHEAD_TOKENS = 4;
// Reading is cheaper than writing: an engine takes in a whole prompt in one batched pass
// and generates a reply one token at a time, several times slower per token. Hosted APIs
// price input at about a quarter of output for the same reason, and so does this.
export const PROMPT_TOKENS_PER_REPLY_TOKEN = 4;

// The most tokens a conversation is taken to hold: the bound of each message's text, plus its wrapping.
export const promptTokenBound = messages =>
  messages.reduce((sum, { content }) => sum + textTokenBound(content) + MESSAGE_OVERHEAD_TOKENS, 0);

// Prompt tokens to bill for a request. Both sides hold the conversation, so both reach the
// same bound; an engine that counted fewer is believed, and one that counted more, or
// never reported (the reply stopped early), is not.
export function billedPromptTokens(messages, reported) {
  const bound = promptTokenBound(messages);
  return Number.isInteger(reported) && reported >= 0 ? Math.min(reported, bound) : bound;
}

const promptCharge = promptTokens => Math.ceil(promptTokens / PROMPT_TOKENS_PER_REPLY_TOKEN);

// The most a request can be billed, in reply tokens. It is known before any engine is asked.
export const worstCaseTokens = (messages, maxTokens) => maxTokens + promptCharge(promptTokenBound(messages));

// The most tokens a delivered text is billed for. A reply without text costs nothing.
const deliveredBound = (text, maxTokens) => (text ? Math.min(maxTokens, textTokenBound(text)) : 0);

// Tokens to bill for a reply that was delivered whole. Provider and consumer both
// call this with the same text and the `max_tokens` of the request, so what one
// books as served the other books as used, and a provider gains nothing by
// reporting more than it was asked for or delivered.
export const billedTokens = (text, reported, maxTokens) =>
  (Number.isInteger(reported) && reported > 0 ? Math.min(reported, deliveredBound(text, maxTokens)) : 0);

// Tokens to bill for a reply that stopped at `text` for the reason `error`, before
// its provider could report a count. The text is all the two sides have in common,
// so it is billed at its bound. The provider bills what it sent and the consumer
// what it received: the same text whenever the connection outlives the reply. When
// the connection itself drops, the fragments still in flight were sent but never
// received, and the provider books that much more than the consumer.
export const interruptedTokens = (text, error, maxTokens) =>
  (error === UNMETERED_REFUSAL ? 0 : deliveredBound(text, maxTokens));

// What a request is billed, in reply tokens: `reply` for the reply alone, `total` with the
// prompt added at its lower rate. `usage` is the engine's count for a reply delivered
// whole; a reply that stopped early has the reason as `error` instead. Provider and
// consumer both call this, so they book the same credits. The prompt is billed only
// together with a reply: a consumer that received no text has nothing to show that its
// prompt was ever read, so a request that produced none costs nothing at all.
export function billedRequest(messages, text, maxTokens, { usage, error }) {
  const reply = usage ? billedTokens(text, usage.completion_tokens, maxTokens) : interruptedTokens(text, error, maxTokens);
  return { reply, total: reply ? reply + promptCharge(billedPromptTokens(messages, usage?.prompt_tokens)) : 0 };
}
