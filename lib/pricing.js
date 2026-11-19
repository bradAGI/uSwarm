// What a model costs, in credits per token. A provider posts the price in its
// catalog and a request repeats it, so both sides bill the same number.

// One credit per token for every started billion parameters.
const PARAMETERS_PER_CREDIT = 1e9;
// A model file of unknown make is taken as 8-bit weights: one byte per parameter.
const BYTES_PER_PARAMETER = 1;

// How far one request moves a model's demand multiplier: up when it met full slots,
// back down when it was served. Rising faster than falling keeps a price up while
// one request in three is still being turned away.
export const DEMAND_RISE = 0.5;
export const DEMAND_DECAY = 0.25;

const UNIT_PARAMETERS = { m: 1e6, b: 1e9 };
// A count such as 7b, 0.5B, 135M or 8x7B standing on its own in the name; "4bit", "4k" and "v1.5" are not counts.
const NAMED_PARAMETERS = /(?<![a-z0-9.])(?:(\d+)x)?(\d+(?:\.\d+)?)([bm])(?![a-z0-9])/i;

// The parameter count a model's name states, or 0 when it states none.
export function parametersInName(name) {
  const [, experts = '1', amount, unit] = NAMED_PARAMETERS.exec(name) ?? [];
  return amount ? Number(experts) * Number(amount) * UNIT_PARAMETERS[unit.toLowerCase()] : 0;
}

// The price of a model nobody is queuing for. Its parameter count comes from the
// engine when it reports one, else from the name, else from the file size.
export function defaultPrice({ name, parameters, size_bytes }) {
  const count = parameters || parametersInName(name) || size_bytes / BYTES_PER_PARAMETER;
  return Math.max(1, Math.ceil(count / PARAMETERS_PER_CREDIT));
}

// The owner's bounds can move between requests, so a multiplier is brought inside them whenever it is read.
export const boundedMultiplier = (multiplier, floor, ceiling) => Math.min(ceiling, Math.max(floor, multiplier));

// A model's demand multiplier after one more request.
export const steppedMultiplier = (multiplier, busy, floor, ceiling) =>
  boundedMultiplier(multiplier + (busy ? DEMAND_RISE : -DEMAND_DECAY), floor, ceiling);

// Prices are whole credits, so a reply's cost is never a fraction.
export const postedPrice = (model, multiplier) => Math.max(1, Math.round(defaultPrice(model) * multiplier));
