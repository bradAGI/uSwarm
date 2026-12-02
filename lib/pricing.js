// What a model costs, in credits per token. A provider posts the price in its
// catalog and a request repeats it, so both sides bill the same number.
//
// The default price is worked out from the size of the model's weights on disk: what
// an engine spends on a token is the weights it has to hold in memory and read
// through. Nothing is read from a model's name. Its owner may set a price of their own
// instead, for a model whose size the default cannot see (one behind a remote engine)
// or that costs them more to run than its size says.

// One credit per token for every started gigabyte of weights.
const BYTES_PER_CREDIT = 1e9;
// What a model costs when its size is not known, and the least any model costs.
export const BASE_PRICE = 1;

// How far one request moves a model's demand multiplier: up when it met full slots,
// back down when it was served. Rising faster than falling keeps a price up while
// one request in three is still being turned away.
export const DEMAND_RISE = 0.5;
export const DEMAND_DECAY = 0.25;

// A price more than this many times the typical one is pointed out to the owner.
const FAR_ABOVE_TYPICAL = 2;

// What a model's size says it should cost. `fileBytes` is the size of its weights, or null
// when that is not known.
export const defaultPrice = fileBytes => (fileBytes ? Math.max(BASE_PRICE, Math.ceil(fileBytes / BYTES_PER_CREDIT)) : BASE_PRICE);

// The price of a model nobody is queuing for, before demand moves it: the owner's own price
// (`ownerPrice`, undefined or null for none), else the default for its size.
export const basePrice = (fileBytes, ownerPrice) => ownerPrice ?? defaultPrice(fileBytes);

// The owner's bounds can move between requests, so a multiplier is brought inside them whenever it is read.
export const boundedMultiplier = (multiplier, floor, ceiling) => Math.min(ceiling, Math.max(floor, multiplier));

// A model's demand multiplier after one more request.
export const steppedMultiplier = (multiplier, busy, floor, ceiling) =>
  boundedMultiplier(multiplier + (busy ? DEMAND_RISE : -DEMAND_DECAY), floor, ceiling);

// What a model is offered at: its base price times its demand multiplier. Prices are whole
// credits, so a reply's cost is never a fraction.
export const postedPrice = (base, multiplier) => Math.max(BASE_PRICE, Math.round(base * multiplier));

// The typical price among those posted for a model: the median, which one peer asking a
// great deal cannot move. Null when nobody posts one.
export function typicalPrice(prices) {
  if (!prices.length) return null;
  const sorted = [...prices].sort((a, b) => a - b);
  const middle = sorted.length / 2;
  return sorted.length % 2 ? sorted[Math.floor(middle)] : (sorted[middle - 1] + sorted[middle]) / 2;
}

export const farAboveTypical = (price, typical) => typical !== null && price > FAR_ABOVE_TYPICAL * typical;

// Whether a buyer pays what a provider asks for a model. The price is measured against
// what the other peers serving that exact model typically ask (`others`, their prices),
// so a provider cannot move its own yardstick. With no other provider there is no market,
// and the yardstick is the default price for `fileBytes`: the size of the buyer's own
// copy when it has one, else the size the provider advertises, which is only its claim.
// `ceiling` is in credits per token and holds whatever the yardstick says, because a
// lone provider, or a crowd of made-up ones, can claim any size.
export const withinPriceLimit = (price, { others, fileBytes, multiple, ceiling }) =>
  price <= ceiling && price <= multiple * (typicalPrice(others) ?? defaultPrice(fileBytes));
