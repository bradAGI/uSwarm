// What a model costs. Credit here is counted in base units (src/shared/economy/money.ts), and "credits" means
// those. A price is `{ input, output }`: whole base units per million tokens read (the prompt) and
// per million tokens written (the reply), which is also millionths of a base unit per token. A provider posts it in its catalog and a request repeats it,
// so both sides bill the same numbers.
//
// The suggested price is worked out from the size of the weights an engine reads to make a
// token: what it spends on a token is the weights it has to hold in memory and read through.
// For most models that is the whole file; a mixture-of-experts model reads only the experts
// chosen for the token, so its active size is smaller than its file (src/server/models/gguf-header.ts).
// Nothing is read from a model's name. The owner may set either price instead, for a model
// whose size the suggestion cannot see (one behind a remote engine) or that costs them more
// to run than its size says.

// The number of tokens a price is quoted for.
export const TOKENS_PER_PRICE = 1_000_000;
// The suggestion moves in steps of this many bytes of active weights, each worth this many
// base units per million tokens written: 20,000 per million for every gigabyte, in steps fine
// enough that a model of a few hundred megabytes is not priced as a whole gigabyte.
//
// The figure is calibrated from public API weight-to-cost ratios, expressed in base units of Swarm
// Points (non-monetary accounting units). OpenRouter's
// model list (https://openrouter.ai/api/v1/models, read on 2026-12-02) asks, per million tokens
// written, the equivalent of 80,000 for Llama 3.1 8B, 100,000 for Gemma 3 4B, 150,000 for
// Gemma 3 12B, 450,000 for Gemma 3 27B, 240,000 for Qwen3 14B, 280,000 for Qwen3 32B, 140,000
// for Phi-4, 30,000 for Mistral Nemo, 330,000 for Llama 3.2 3B and 790,000 for Llama 3.3 70B.
// Divided by the size of each model's Q4_K_M GGUF, the quantization a home engine most often
// runs (bartowski's conversions on Hugging Face, read the same day: from 2.02 GB for Llama 3.2
// 3B to 42.5 GB for Llama 3.3 70B), that is 4,000 to 160,000 per gigabyte, 19,600 in the
// middle. At 20,000 a gigabyte an 8B model is suggested at 98,000 per million written and a
// 70B one at 850,000.
const BYTES_PER_PRICE_STEP = 1e6;
const CREDITS_PER_PRICE_STEP = 20;
// A model whose size is not known is suggested at what a gigabyte of weights would cost.
const UNSIZED_BYTES = 1e9;
// Reading is cheaper than writing: an engine takes in a whole prompt in one batched pass
// and generates a reply one token at a time, several times slower per token. The same ten
// models are priced to read at 0.15 to 0.97 of what they cost to write, half in the middle,
// with no rule a size explains; large hosted models ask about a quarter. The suggestion
// keeps a quarter, which is what batched reading costs an engine.
export const OUTPUT_PRICE_PER_INPUT_PRICE = 4;
// The least either price can be: a base unit per million tokens, since nothing is offered for free.
export const MIN_PRICE = 1;

// How far one request moves a model's demand multiplier: up when it met full slots,
// back down when it was served. Rising faster than falling keeps a price up while
// one request in three is still being turned away.
export const DEMAND_RISE = 0.5;
export const DEMAND_DECAY = 0.25;

// A price more than this many times the typical one is pointed out to the owner.
const FAR_ABOVE_TYPICAL = 2;

const PARTS = ['input', 'output'];
const eachPart = priceOfPart => ({ input: priceOfPart('input'), output: priceOfPart('output') });

// What a model's size says it should cost. `activeBytes` is the size of the weights read for
// a token, or null when that is not known.
export function suggestedPrice(activeBytes) {
  const output = Math.ceil((activeBytes || UNSIZED_BYTES) / BYTES_PER_PRICE_STEP) * CREDITS_PER_PRICE_STEP;
  return { input: Math.ceil(output / OUTPUT_PRICE_PER_INPUT_PRICE), output };
}

// What a model of unknown size is suggested to cost per million tokens written.
export const UNSIZED_OUTPUT_PRICE = suggestedPrice(null).output;

// The price of a model nobody is queuing for, before demand moves it: each part is the
// owner's own (`ownerPrice`, `{ input, output }` with either part left out, or undefined for
// none), else the suggestion for its size.
export function basePrice(activeBytes, ownerPrice) {
  const suggested = suggestedPrice(activeBytes);
  return eachPart(part => ownerPrice?.[part] ?? suggested[part]);
}

// The owner's bounds can move between requests, so a multiplier is brought inside them whenever it is read.
export const boundedMultiplier = (multiplier, floor, ceiling) => Math.min(ceiling, Math.max(floor, multiplier));

// A model's demand multiplier after one more request.
export const steppedMultiplier = (multiplier, busy, floor, ceiling) =>
  boundedMultiplier(multiplier + (busy ? DEMAND_RISE : -DEMAND_DECAY), floor, ceiling);

// What a model is offered at: each part of its base price times its demand multiplier, in whole credits.
export const postedPrice = (base, multiplier) => eachPart(part => {
  const scaled = Math.round(base[part] * multiplier);
  return Math.max(MIN_PRICE, Math.min(Number.MAX_SAFE_INTEGER, Number.isFinite(scaled) ? scaled : Number.MAX_SAFE_INTEGER));
});

export const samePrice = (a, b) => PARTS.every(part => a[part] === b[part]);

// Orders prices by what they ask for writing, then for reading: writing is most of what a reply costs.
export const cheaperFirst = (a, b) => a.output - b.output || a.input - b.input;

// What `tokens` (`{ prompt, reply }`, the tokens read and written) cost at `price`, in whole
// base units of credit. This is the one place a price becomes credits: provider and consumer both call it
// with the same numbers, the ledger and every receipt hold its result, and a receipt is
// checked against it. A part of a base unit counts as a whole one, so anything billed costs at
// least one and more tokens never cost less. The sum is exact at any size.
export function cost({ prompt, reply }, { input, output }) {
  const priced = BigInt(prompt) * BigInt(input) + BigInt(reply) * BigInt(output);
  const perPrice = BigInt(TOKENS_PER_PRICE);
  const credits = (priced + perPrice - 1n) / perPrice;
  if (credits > BigInt(Number.MAX_SAFE_INTEGER)) return Number.MAX_SAFE_INTEGER;
  return Number(credits);
}

// The middle of `values`, which must not be empty.
export function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = sorted.length / 2;
  return sorted.length % 2 ? sorted[Math.floor(middle)] : (sorted[middle - 1] + sorted[middle]) / 2;
}

// The typical price among those posted for a model: the median of each part, which one peer
// asking a great deal cannot move. Null when nobody posts one.
export const typicalPrice = prices => (prices.length ? eachPart(part => median(prices.map(price => price[part]))) : null);

// Whether either part of a price is well above the typical one.
export const farAboveTypical = (price, typical) => typical !== null && PARTS.some(part => price[part] > FAR_ABOVE_TYPICAL * typical[part]);

// Whether a buyer pays what a provider asks for a model. Each part of the price is held to
// the limit by itself, so a provider cannot hide a high price for reading behind a low one
// for writing, or the other way round. A part is measured against what the other peers
// serving that exact model typically ask for it (`others`, their prices), so a provider
// cannot move its own yardstick. With no other provider there is no market, and the
// yardstick is the suggested price for `activeBytes`: the active size of the buyer's own
// copy when it has one, else the size the provider advertises, which is only its claim.
// `ceiling` is in base units per million tokens and holds whatever the yardstick says, because
// a lone provider, or a crowd of made-up ones, can claim any size.
export function withinPriceLimit(price, { others, activeBytes, multiple, ceiling }) {
  const yardstick = typicalPrice(others) ?? suggestedPrice(activeBytes);
  return PARTS.every(part => price[part] <= ceiling && price[part] <= multiple * yardstick[part]);
}
