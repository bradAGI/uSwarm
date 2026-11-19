// What a model costs, in credits per token. A provider posts the price in its
// catalog and a request repeats it, so both sides bill the same number.
//
// The default price is worked out from the model's name alone. The name is the one
// thing about a model that both sides hold and that a provider cannot dress up: the
// model's id is derived from it. A size or parameter count a provider advertises is
// never used.
import { KNOWN_MODELS } from './model-sizes.js';

// One credit per token for every started billion parameters at full precision.
const PARAMETERS_PER_CREDIT = 1e9;
// Weights as their makers publish them: 16 bits each. What an engine spends on a token
// is the weights it has to hold and read through, which is their count times their
// width, so a model compressed to 4 bits costs a quarter of the same model at 16.
// Wider weights (fp32) hold nothing more and are priced as 16.
const FULL_PRECISION_BITS = 16;
// A name in Ollama's `model:tag` form that states no quantization is taken as 4-bit:
// that is what Ollama's library ships under its plain tags (Q4_K_M, Q4_0).
const OLLAMA_DEFAULT_BITS = 4;
// AWQ and GPTQ builds are 4-bit unless their name states another width.
const FOUR_BIT_FORMATS = /(?<![a-z0-9])(?:awq|gptq)(?![a-z0-9])/i;
// A width the name states, most explicit first: 4bit, 8-bit, 4.25bpw; Q4_K_M, q8_0, IQ3_XS; fp16, BF16, F32; MXFP4, Int8.
const STATED_BITS = [
  /(?<![a-z0-9.])(\d+(?:\.\d+)?)[-_]?(?:bits?|bpw)(?![a-z0-9])/i,
  /(?<![a-z0-9])i?q(\d)(?:_[a-z0-9_]+)?(?![a-z0-9])/i,
  /(?<![a-z0-9])(?:bf|fp|f)(8|16|32|64)(?![a-z0-9])/i,
  /(?<![a-z0-9])(?:mxfp|int)(4|8)(?![a-z0-9])/i,
];
// Words in a name that do not change which model it is.
const DECORATIONS = /[:\-_.](?:latest|instruct|it|chat|gguf|mlx)(?![a-z0-9])/g;

// How far one request moves a model's demand multiplier: up when it met full slots,
// back down when it was served. Rising faster than falling keeps a price up while
// one request in three is still being turned away.
export const DEMAND_RISE = 0.5;
export const DEMAND_DECAY = 0.25;

// A price more than this many times the typical one is pointed out to the owner.
const FAR_ABOVE_TYPICAL = 2;

const UNIT_PARAMETERS = { m: 1e6, b: 1e9 };
// A count such as 7b, 0.5B, 135M or 8x7B standing on its own in the name; "4bit", "4k" and "v1.5" are not counts.
const NAMED_PARAMETERS = /(?<![a-z0-9.])(?:(\d+)x)?(\d+(?:\.\d+)?)([bm])(?![a-z0-9])/i;

// The model's own name: without the publisher or directory in front, without a .gguf ending.
const baseName = name => name.toLowerCase().split(/[\\/]/).at(-1).replace(/\.gguf$/, '');

// The parameter count a model's name states, or 0 when it states none.
export function parametersInName(name) {
  const [, experts = '1', amount, unit] = NAMED_PARAMETERS.exec(name) ?? [];
  return amount ? Number(experts) * Number(amount) * UNIT_PARAMETERS[unit.toLowerCase()] : 0;
}

const KNOWN_FAMILIES = KNOWN_MODELS.map(({ family, parameters }) => ({ pattern: new RegExp(`^(?:${family})$`), parameters }));

function knownParameters(name) {
  const plain = [...STATED_BITS, FOUR_BIT_FORMATS]
    .reduce((rest, stated) => rest.replace(new RegExp(`[:\\-_.]?${stated.source}`, 'gi'), ''), baseName(name))
    .replace(DECORATIONS, '')
    .replace(/[:\-_.]+$/, '');
  return KNOWN_FAMILIES.find(({ pattern }) => pattern.test(plain))?.parameters ?? 0;
}

// A model's parameter count as far as its name tells: the count it states, else that
// of the well-known model it names (lib/model-sizes.js), else 0 for unknown.
export const parametersOf = name => parametersInName(name) || knownParameters(name);

// Bits per weight as far as the name tells, never more than full precision.
export function bitsPerWeight(name) {
  const stated = STATED_BITS.map(pattern => pattern.exec(name)).find(Boolean);
  if (stated) return Math.min(FULL_PRECISION_BITS, Number(stated[1]));
  if (FOUR_BIT_FORMATS.test(name)) return 4;
  return baseName(name).includes(':') ? OLLAMA_DEFAULT_BITS : FULL_PRECISION_BITS;
}

// The price of a model nobody is queuing for: one credit per token for each started
// billion parameters, scaled by how far its weights are compressed, and never less
// than 1. A model whose name gives no size costs 1, however large it is.
export function defaultPrice(name) {
  return Math.max(1, Math.ceil(parametersOf(name) * bitsPerWeight(name) / (PARAMETERS_PER_CREDIT * FULL_PRECISION_BITS)));
}

// The owner's bounds can move between requests, so a multiplier is brought inside them whenever it is read.
export const boundedMultiplier = (multiplier, floor, ceiling) => Math.min(ceiling, Math.max(floor, multiplier));

// A model's demand multiplier after one more request.
export const steppedMultiplier = (multiplier, busy, floor, ceiling) =>
  boundedMultiplier(multiplier + (busy ? DEMAND_RISE : -DEMAND_DECAY), floor, ceiling);

// Prices are whole credits, so a reply's cost is never a fraction.
export const postedPrice = (name, multiplier) => Math.max(1, Math.round(defaultPrice(name) * multiplier));

// The typical price among those posted for a model: the median, which one peer asking a
// great deal cannot move. Null when nobody posts one.
export function typicalPrice(prices) {
  if (!prices.length) return null;
  const sorted = [...prices].sort((a, b) => a - b);
  const middle = sorted.length / 2;
  return sorted.length % 2 ? sorted[Math.floor(middle)] : (sorted[middle - 1] + sorted[middle]) / 2;
}

export const farAboveTypical = (price, typical) => typical !== null && price > FAR_ABOVE_TYPICAL * typical;
