// The Explore view's catalog: the network's listings (src/shared/models/listings.ts) as entries to search,
// filter and sort, each with what the node knows of it from the models its peers serve
// (`network_models` in the state). Every figure is either what this node measured of a
// provider or what providers claim, and a figure nobody has measured is null, never zero.
import { modelName, titleOf } from '../models/model-name.ts';
import { QUANTIZATION_LEVELS, UNKNOWN_LEVEL, quantizationLevel } from '../models/quantization.ts';

// Size buckets in bytes of weights, each from its `min` up to but not including its `max`,
// meeting end to end so that every known size is in exactly one.
export const SIZE_BUCKETS = Object.freeze([
  { key: 'small', max: 4e9 },
  { key: 'medium', min: 4e9, max: 20e9 },
  { key: 'large', min: 20e9 },
]);

// How many providers "several" means: a listing more than one peer could answer.
const SEVERAL_PROVIDERS = 2;

// What the catalog shows before the viewer narrows it: everything, unknown licenses included.
export const DEFAULT_FILTERS = Object.freeze({
  query: '',
  capabilities: [],
  maxOutputPrice: null,
  sizes: [],
  sharing: false,
  paidServing: false,
  unknownLicense: true,
  severalProviders: false,
  verifiedOnly: false,
  quantizations: [],
});

// The level of a copy whose quantization is known and in none of OpenRouter's levels (src/shared/models/quantization.ts).
export const OTHER_LEVEL = 'other';
// The levels in the order they are offered: OpenRouter's, then other, then unknown.
const LEVEL_ORDER = [...QUANTIZATION_LEVELS.filter(level => level !== UNKNOWN_LEVEL), OTHER_LEVEL, UNKNOWN_LEVEL];
const levelOf = copy => quantizationLevel(copy.quantization) ?? OTHER_LEVEL;
const inLevelOrder = levels => LEVEL_ORDER.filter(level => levels.includes(level));

const UNKNOWN_LICENSE = 'unknown';
const unique = values => [...new Set(values)];
const known = values => values.filter(value => value !== null && value !== undefined);
const best = (values, pick) => (values.length ? pick(...values) : null);

// One entry per listing, with its copies as `networkModels` lists them and every provider's
// offer of every copy (`model_id` naming the copy). `target` is what a chat or the API asks for:
// the listing where it has several copies, else its one model. A listing of several copies is
// named by the repository they declare; a model alone as src/shared/models/model-name.ts names it, with the
// id its engine serves it as (`served_as`) where that differs.
export function catalogEntries(listings, networkModels) {
  const byId = new Map(networkModels.map(model => [model.model_id, model]));
  return listings.map(listing => {
    const copies = listing.copies.map(copy => byId.get(copy.model_id));
    const offers = copies.flatMap(copy => copy.offers.map(offer => ({ ...offer, model_id: copy.model_id })));
    const figures = field => known(offers.map(offer => offer[field]));
    const licenses = new Map(copies.map(copy => [copy.license_terms.license, copy.license_terms]));
    const { title, publisher, stated, served_as } = copies.length > 1 ? { ...titleOf(listing.name), stated: false, served_as: null } : modelName(copies[0]);
    return {
      id: listing.listing_id,
      target: copies.length > 1 ? listing.listing_id : copies[0].model_id,
      name: listing.name,
      base: listing.base,
      title,
      publisher,
      stated,
      served_as,
      copies,
      offers,
      providers: listing.providers,
      price_range: listing.price_range,
      price: { input: listing.price_range.input.min, output: listing.price_range.output.min },
      tokens_per_second: listing.best_tokens_per_second,
      first_token_ms: best(figures('first_token_ms'), Math.min),
      success_rate: best(figures('success_rate'), Math.max),
      capabilities: unique(copies.flatMap(copy => copy.capabilities)),
      // The levels its copies are in, as a request names them, and the labels they claim.
      quantizations: inLevelOrder(copies.map(levelOf)),
      quantization_labels: unique(known(copies.map(copy => copy.quantization?.label))),
      // The least context its copies claim, which every copy that claims one takes.
      context_length: best(known(copies.map(copy => copy.context_length)), Math.min),
      licenses: [...licenses.values()],
      verified: copies.filter(copy => copy.verified).length,
      answered: copies.reduce((sum, copy) => sum + copy.answered, 0),
      nicknames: unique(known(offers.map(offer => offer.nickname)).filter(Boolean)),
    };
  });
}

// Every capability some listing has, each once, in the order the catalog first names it.
export const catalogCapabilities = entries => unique(entries.flatMap(entry => entry.capabilities));

// Every quantization level some listing has a copy in, in the order they are offered.
export const catalogQuantizations = entries => inLevelOrder(entries.flatMap(entry => entry.quantizations));

// The dearest of the listings' lowest output prices: where a price filter lets everything through.
export const highestOutputPrice = entries => Math.max(0, ...entries.map(entry => entry.price.output));

const searchText = entry => [entry.name, entry.base, entry.title, entry.publisher, ...entry.copies.map(copy => copy.name), ...entry.nicknames]
  .filter(Boolean).join('\n').toLowerCase();

const inBucket = (bytes, bucket) => (bucket.min ?? 0) <= bytes && bytes < (bucket.max ?? Infinity);

// A license meets the filters when it allows what they ask for; one nobody has read, only when they take unknown licenses.
const licenseMeets = (terms, filters) => (terms.license === UNKNOWN_LICENSE
  ? filters.unknownLicense
  : (!filters.sharing || terms.sharing === 'allowed') && (!filters.paidServing || terms.paid_serving === 'allowed'));

// Whether a listing meets every filter. Where its copies differ, one copy that meets a filter is enough.
function meets(entry, filters) {
  const words = filters.query.toLowerCase().split(/\s+/).filter(Boolean);
  const text = words.length ? searchText(entry) : '';
  const buckets = SIZE_BUCKETS.filter(bucket => filters.sizes.includes(bucket.key));
  return words.every(word => text.includes(word))
    && filters.capabilities.every(capability => entry.capabilities.includes(capability))
    && (filters.maxOutputPrice === null || entry.price.output <= filters.maxOutputPrice)
    && (!buckets.length || entry.copies.some(copy => copy.file_bytes && buckets.some(bucket => inBucket(copy.file_bytes, bucket))))
    && entry.licenses.some(terms => licenseMeets(terms, filters))
    && (!filters.severalProviders || entry.providers >= SEVERAL_PROVIDERS)
    && (!filters.verifiedOnly || entry.verified > 0)
    && (!filters.quantizations.length || entry.quantizations.some(level => filters.quantizations.includes(level)));
}

// The listings that meet `filters`, in the order given.
export const filteredCatalog = (entries, filters) => entries.filter(entry => meets(entry, filters));

// A figure to sort on: smaller first, a missing one after every known one.
const ascending = value => value ?? Infinity;
const descending = value => (value === null ? Infinity : -value);

// What each sort orders by, compared in turn: Popular by the answers on the receipts held here,
// then by providers; Cheapest by the lowest output price, then input; Fastest by the best speed
// this node measured, then the quickest first token.
const SORT_KEYS = {
  popular: entry => [-entry.answered, -entry.providers],
  cheapest: entry => [entry.price.output, entry.price.input],
  fastest: entry => [descending(entry.tokens_per_second), ascending(entry.first_token_ms)],
};
export const EXPLORE_SORTS = Object.keys(SORT_KEYS);

function compareKeys(a, b) {
  for (const [i, value] of a.entries()) if (value !== b[i]) return value < b[i] ? -1 : 1;
  return 0;
}

// The listings in the order `sort` names, ties broken by name and then id, so the order never depends on the order given.
export function sortedCatalog(entries, sort) {
  const key = SORT_KEYS[sort];
  const tie = (a, b) => a.name.localeCompare(b.name) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0);
  return [...entries].sort((a, b) => compareKeys(key(a), key(b)) || tie(a, b));
}

// What a listing is asked for through the API, by what it can do: a chat, a completion or embeddings.
const API_KINDS = ['chat', 'completions', 'embeddings'];
export const apiKindOf = capabilities => API_KINDS.find(kind => capabilities.includes(kind)) ?? API_KINDS[0];

// Each kind's call, given the model and the routing line, and how its answer is read.
const API_CALLS = {
  chat: ['chat.completions', '    messages=[{"role": "user", "content": "Hello!"}],', 'reply.choices[0].message.content'],
  completions: ['completions', '    prompt="Once upon a time",', 'reply.choices[0].text'],
  embeddings: ['embeddings', '    input=["Hello!"],', 'len(reply.data[0].embedding)'],
};

// A Python program for the OpenAI SDK that asks this node (`baseUrl`, its origin) for `model`,
// routed by `sort` (a `provider.sort` value, or null for the balanced order). Every value is
// written as a JSON literal, which Python reads as the same string whatever it holds.
export function apiSnippet({ baseUrl, model, kind, sort }) {
  const [call, input, answer] = API_CALLS[kind];
  return [
    'from openai import OpenAI',
    '',
    `client = OpenAI(base_url=${JSON.stringify(`${baseUrl}/v1`)}, api_key="unused")`,
    `reply = client.${call}.create(`,
    `    model=${JSON.stringify(model)},`,
    input,
    ...(sort === null ? [] : [`    extra_body=${JSON.stringify({ provider: { sort } })},`]),
    ')',
    `print(${answer})`,
  ].join('\n');
}
