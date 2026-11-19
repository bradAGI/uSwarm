const BASELINE_SIZE_BYTES = 1e9;

// A peer whose balance (served to us minus received from us) falls below this is refused.
export const DEFAULT_REFUSE_THRESHOLD = -2048;

export const creditsPerToken = sizeBytes =>
  Math.max(1, Math.round((sizeBytes || 0) / BASELINE_SIZE_BYTES));

export const weightTokens = (tokens, sizeBytes) => tokens * creditsPerToken(sizeBytes);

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

// Tokens to bill for a delivered reply. Provider and consumer both call this with
// the same reply, so what one books as served the other books as used, and a
// provider gains nothing by reporting more than it was asked for or delivered.
export const billedTokens = (text, reported, maxTokens) =>
  Number.isInteger(reported) && reported > 0 ? Math.min(reported, maxTokens, textTokenBound(text)) : 0;
