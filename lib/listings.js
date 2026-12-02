// Copies of one model under one listing. A model is its exact weights, and every file of them
// is its own model to the network: billed, receipted and spot-checked by itself. A listing only
// gathers the files that say they are the same weights, so a buyer can ask for the model and
// be answered by whichever copy serves it best.
//
// Copies are grouped only by what each declares of itself (`converted_from` in its facts, or a
// peer's catalog entry: the Hugging Face repository its weights were converted or quantized
// from), and a model served straight from a repository (an `hf-revision` fingerprint) is a copy
// of that repository: so a base model and its conversions share a listing. Nothing is read from
// a name, and a model that declares nothing stays a listing of its own. All of a network
// model's declaration is its providers' claim, like everything else in a catalog.
import { fetchOf } from './standard-copy.js';

// A listing asked for by the repository its copies declare, as a request's `model` names it.
export const LISTING_PREFIX = 'hf:';

// The listing a model belongs to: `{ listing_id, base }`, where `base` is the repository its
// weights are a copy of, or null for a model that declares none and is its own listing.
export function listingOf({ model_id, fingerprint, converted_from }) {
  const base = converted_from ?? (fingerprint ? fetchOf(fingerprint)?.repo ?? null : null);
  return base ? { listing_id: `${LISTING_PREFIX}${base}`, base } : { listing_id: model_id, base: null };
}

// Whether a model reference names a listing rather than one exact model or a name.
export const isListingId = reference => typeof reference === 'string' && reference.startsWith(LISTING_PREFIX);

// `models` gathered into listings, in the order each listing's first copy comes:
// [{ listing_id, base, name, copies }], named by the base, or by the one model of a listing that has none.
export function groupedByListing(models) {
  const listings = new Map();
  for (const model of models) {
    const { listing_id, base } = listingOf(model);
    if (!listings.has(listing_id)) listings.set(listing_id, { listing_id, base, name: base ?? model.name, copies: [] });
    listings.get(listing_id).copies.push(model);
  }
  return [...listings.values()];
}

// The lowest and highest of each part of `prices` ({ input, output } each), or null for none.
export function priceRange(prices) {
  if (!prices.length) return null;
  const of = part => ({ min: Math.min(...prices.map(price => price[part])), max: Math.max(...prices.map(price => price[part])) });
  return { input: of('input'), output: of('output') };
}

const copyFacts = ({ model_id, name, verified, format, bits_per_weight, file_bytes }) => ({ model_id, name, verified, format, bits_per_weight, file_bytes });

// The network's listings, from the models peers serve as the state lists them (`network_models`):
// each copy with its facts, providers and prices, and per listing the peers that serve any copy,
// the range of their prices per part, and the best speed this node measured of any of them.
export function networkListings(networkModels) {
  return groupedByListing(networkModels).map(({ copies, ...listing }) => {
    const offers = copies.flatMap(copy => copy.offers);
    const speeds = offers.map(offer => offer.tokens_per_second).filter(speed => speed !== null);
    return {
      ...listing,
      copies: copies.map(copy => ({ ...copyFacts(copy), providers: copy.peers, price_range: priceRange(copy.offers.map(offer => offer.price)), typical_price: copy.typical_price })),
      providers: new Set(offers.map(offer => offer.peer_id)).size,
      price_range: priceRange(offers.map(offer => offer.price)),
      best_tokens_per_second: speeds.length ? Math.max(...speeds) : null,
    };
  });
}

// This device's listings, from its models as the state lists them: each copy with its facts, its
// own price, whether it is shared and how many peers serve the same file, and per listing the
// range of the copies' prices per part.
export function localListings(localModels) {
  const declared = model => ({ ...model, format: model.facts.format, bits_per_weight: model.facts.bits_per_weight, file_bytes: model.facts.file_bytes, converted_from: model.facts.converted_from });
  return groupedByListing(localModels.map(declared)).map(({ copies, ...listing }) => ({
    ...listing,
    copies: copies.map(copy => ({ ...copyFacts(copy), price: copy.price, shared: copy.shared, share_requested: copy.share_requested, peers: copy.peers })),
    price_range: priceRange(copies.map(copy => copy.price)),
  }));
}

// Whether a copy meets a request's least bits per weight (null for none); one that states none does not.
export const meetsBits = (bitsPerWeight, least) => least === null || (bitsPerWeight !== null && bitsPerWeight >= least);
