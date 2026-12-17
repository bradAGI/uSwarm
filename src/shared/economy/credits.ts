// How a request is billed, the same on the provider's side and the asker's: the tokens of a reply
// (`billedRequest`), the worst case reserved before it (`worstCaseTokens`), the longest reply a
// peer's credit still pays for (`longestReplyWithin`) and the default allowances for newcomers.
// Tokens become credits only through `cost` in pricing.ts.
import { cost } from './pricing.ts';
import { UNMETERED_REFUSAL } from '../protocol/protocol.ts';
import { contentText, imageCount } from '../protocol/inference-request.ts';

// How far a peer with nothing behind it may draw on this node, in base units of credit. At the price
// suggested for its size (src/shared/economy/pricing.ts) that is one full reply of 2,048 tokens from a 70B
// model, or eight from an 8B one: enough to try the network, and little to lose to an
// identity that never comes back.
export const DEFAULT_NEWCOMER_CREDIT = 2000;
// The most credit a peer gets on the strength of receipts this node took no part in: 5x a newcomer's
// initial allowance so sharing with any peer on the swarm quickly builds network-wide standing.
export const DEFAULT_RECEIPT_CREDIT_CAP = 5 * DEFAULT_NEWCOMER_CREDIT;
// The most all peers together may owe on trust: room for a crowd of newcomers to try the network.
export const DEFAULT_NEWCOMER_CREDIT_BUDGET = 25 * DEFAULT_NEWCOMER_CREDIT;
// The most unbacked debt one peer may run up under idle seeding before it must earn standing.
export const DEFAULT_IDLE_UNCHOKE_CAP = 5 * DEFAULT_NEWCOMER_CREDIT;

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
// What an image in a prompt is billed as, in prompt tokens, whatever its size. Engines turn an
// image into anywhere from a few dozen to a few thousand tokens, and neither side can check the
// count the other's engine gives, so it is one flat figure both know: about a 512-pixel image.
export const IMAGE_PROMPT_TOKENS = 512;

// The text a message puts in a prompt: what it says, the tool calls it made and the call it answers.
const messageText = ({ content, tool_calls: calls = [], tool_call_id: answers = '' }) =>
  contentText(content) + calls.map(call => (call.id ?? '') + call.function.name + call.function.arguments).join('') + answers;

const textsBound = texts => texts.reduce((sum, text) => sum + textTokenBound(text), 0);

// The most tokens the text of a request is taken to hold: each message's text plus its
// wrapping, the tools offered, any structured response format, a completion's prompt, or every input to embed.
export function promptTokenBound(request) {
  if (request.kind === 'completion') return textTokenBound(request.prompt);
  if (request.kind === 'embedding') return textsBound(request.input);
  const tools = request.tools ? textTokenBound(JSON.stringify(request.tools)) : 0;
  const format = request.response_format ? textTokenBound(JSON.stringify(request.response_format)) : 0;
  return request.messages.reduce((sum, message) => sum + textTokenBound(messageText(message)) + MESSAGE_OVERHEAD_TOKENS, tools + format);
}

const believed = (reported, bound) => (Number.isInteger(reported) && reported >= 0 ? Math.min(reported, bound) : bound);

// Prompt tokens to bill for a request. Both sides hold the request, so both reach the same
// bound for its text; an engine that counted fewer is believed, and one that counted more, or
// never reported (the reply stopped early), is not. Images are added at their flat figure.
export const billedPromptTokens = (request, reported) =>
  believed(reported, promptTokenBound(request)) + imageCount(request) * IMAGE_PROMPT_TOKENS;

// The most a request can be billed for, as `{ prompt, reply }` tokens. It is known before any engine is asked.
export const worstCaseTokens = request => ({ prompt: billedPromptTokens(request, null), reply: request.max_tokens ?? 0 });

// The longest reply, shorter than the one `request` asks for, whose worst case costs no more
// than `credit` at `price`: what to ask for instead when a provider refuses the request for
// lack of credit. Null when not even a reply of one token fits, or the request writes none.
export function longestReplyWithin(request, credit, price) {
  const fits = maxTokens => cost(worstCaseTokens({ ...request, max_tokens: maxTokens }), price) <= credit;
  if (!request.max_tokens || request.max_tokens === 1 || !fits(1)) return null;
  // The cost never falls as the reply grows, so the longest that fits is found by halving.
  let [fitting, tooLong] = [1, request.max_tokens];
  while (tooLong - fitting > 1) {
    const middle = Math.floor((fitting + tooLong) / 2);
    if (fits(middle)) fitting = middle;
    else tooLong = middle;
  }
  return fitting;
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

// The tokens a request is billed for, as `{ prompt, reply }`: those read and those written,
// each paid at its own price (`cost` in src/shared/economy/pricing.ts). `reply` is the Reply (src/shared/protocol/protocol.ts)
// as delivered: what the model wrote counts as reply text, tool calls included. `usage` is the
// engine's count for a reply delivered whole; a reply that stopped early has the reason as
// `error` instead. Provider and consumer both call this, so they book the same credits. The
// prompt is billed only together with a reply: a consumer that received nothing has nothing to
// show that its prompt was ever read, so a request that produced nothing costs nothing at all.
//
// Embeddings have no reply text. Their inputs are billed as prompt tokens, each only once its
// embedding was delivered, so here too both sides bill what crossed the wire.
export function billedRequest(request, reply, { usage, error }: { usage?: any; error?: string }) {
  if (request.kind === 'embedding') {
    const delivered = request.input.filter((_, index) => reply.embeddings[index] !== undefined);
    return { prompt: delivered.length ? believed(usage?.prompt_tokens, textsBound(delivered)) : 0, reply: 0 };
  }
  const text = reply.written;
  const replyTokens = usage ? billedTokens(text, usage.completion_tokens, request.max_tokens) : interruptedTokens(text, error, request.max_tokens);
  return { prompt: replyTokens ? billedPromptTokens(request, usage?.prompt_tokens) : 0, reply: replyTokens };
}
