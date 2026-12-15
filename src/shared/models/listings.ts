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
//
// The hub takes a repository's name in any case, so a listing is keyed by it in lowercase, and
// shown by it as its copies write it.
import { meetsQuantizations } from './quantization.ts';
import { fetchOf } from './standard-copy.ts';

// A listing asked for by the repository its copies declare, as a request's `model` names it.
const LISTING_PREFIX = 'hf:';

const listingKey = repo => `${LISTING_PREFIX}${repo.toLowerCase()}`;

// The listing a model belongs to: `{ listing_id, base }`, where `base` is the repository its
// weights are a copy of, as the model writes it, or null for a model that declares none and is
// its own listing. A repository's own model is written as its engine serves it (`repository`),
// since its fingerprint holds the name in lowercase.
export function listingOf({ model_id, fingerprint, converted_from, repository }) {
  const base = converted_from ?? repository ?? (fingerprint ? fetchOf(fingerprint)?.repo ?? null : null);
  return base ? { listing_id: listingKey(base), base } : { listing_id: model_id, base: null };
}

// Whether a model reference names a listing rather than one exact model or a name.
export const isListingId = reference => typeof reference === 'string' && reference.startsWith(LISTING_PREFIX);

// The id of the listing a model reference names, in whatever case it writes the repository, or null for none.
export const listingIdOf = reference => (isListingId(reference) ? listingKey(reference.slice(LISTING_PREFIX.length)) : null);

// A model of this device as a copy in a listing: what its facts declare, beside the model.
export const asCopy = model => ({
  ...model,
  ...Object.fromEntries(['format', 'bits_per_weight', 'quantization', 'file_bytes', 'converted_from', 'repository'].map(fact => [fact, model.facts[fact]])),
});

// The form a listing is shown by, of the `forms` its copies write the repository in (a Map from
// each to how many providers declare it): the one the most declare, then the first in code-point
// order, so that every node names a listing alike whatever order its copies came in.
const shownForm = forms => [...forms].sort(([a, countA], [b, countB]) => countB - countA || (a < b ? -1 : 1))[0][0];

// `models` gathered into listings, in the order each listing's first copy comes:
// [{ listing_id, base, name, copies }], named by the base, or by the one model of a listing that
// has none. `providersOf(model)` is how many providers declare a copy's form of the base.
export function groupedByListing(models, providersOf: (model: any) => number = () => 1) {
  const listings = new Map();
  for (const model of models) {
    const { listing_id, base } = listingOf(model);
    if (!listings.has(listing_id)) listings.set(listing_id, { listing_id, name: model.name, forms: new Map(), copies: [] });
    const listing = listings.get(listing_id);
    if (base) listing.forms.set(base, (listing.forms.get(base) ?? 0) + providersOf(model));
    listing.copies.push(model);
  }
  return [...listings.values()].map(({ listing_id, name, forms, copies }) => {
    const base = forms.size ? shownForm(forms) : null;
    return { listing_id, base, name: base ?? name, copies };
  });
}

// The lowest and highest of each part of `prices` ({ input, output } each), or null for none.
export function priceRange(prices) {
  if (!prices.length) return null;
  const of = part => ({ min: Math.min(...prices.map(price => price[part])), max: Math.max(...prices.map(price => price[part])) });
  return { input: of('input'), output: of('output') };
}

const copyFacts = ({ model_id, name, verified, format, bits_per_weight, quantization, file_bytes }) => ({ model_id, name, verified, format, bits_per_weight, quantization, file_bytes });

// The network's listings, from the models peers serve as the state lists them (`network_models`):
// each copy with its facts, providers and prices, and per listing the peers that serve any copy,
// the range of their prices per part, and the best speed this node measured of any of them.
export function networkListings(networkModels) {
  return groupedByListing(networkModels, copy => copy.peers).map(({ copies, ...listing }) => {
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
  return groupedByListing(localModels.map(asCopy)).map(({ copies, ...listing }) => ({
    ...listing,
    copies: copies.map(copy => ({ ...copyFacts(copy), price: copy.price, shared: copy.shared, share_requested: copy.share_requested, peers: copy.peers })),
    price_range: priceRange(copies.map(copy => copy.price)),
  }));
}

// Whether a copy meets a request's least bits per weight (null for none); one that states none does not.
export const meetsBits = (bitsPerWeight, least) => least === null || (bitsPerWeight !== null && bitsPerWeight >= least);

// Whether a copy, by what is said of its weights, is one a request's route (src/shared/protocol/inference-request.ts) takes:
// of at least its least bits per weight, and in one of the quantization levels it names.
export const meetsPrecision = ({ bits_per_weight: bits, quantization }, route) => meetsBits(bits, route.min_bits_per_weight) && meetsQuantizations(quantization, route.quantizations);
