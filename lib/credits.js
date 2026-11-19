import { UNMETERED_REFUSAL } from './protocol.js';

// A peer whose balance (served to us minus received from us) falls below this is refused.
export const DEFAULT_REFUSE_THRESHOLD = -2048;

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
