import { median } from './pricing.ts';

// Which peer to ask first. The score comes from what this node saw happen to its own
// requests; nothing a peer says about itself is scored, and its word that it has the model
// loaded only settles a tie. What was seen is kept per peer and exact model, since one peer
// can write a small model fast and a large one slowly, or have one engine failing while the
// others answer: a candidate's observations are those of the model it would be asked for.

// Requests remembered per peer and model; older ones no longer say much about it.
export const RECENT_REQUESTS = 20;
// A peer that failed or was busy for a model waits this long, for that model, before it is preferred again, doubling with each failure in a row.
const COOLDOWN_BASE_MS = 2_000;
const COOLDOWN_MAX_MS = 300_000;
// A peer never measured for the model is ranked as if it were this fast.
const TYPICAL_TOKENS_PER_SECOND = 20;
// A peer whose first token was never timed for the model is ranked, by a route that asks for the quickest
// start, as if it took this long: about what a small model on a home machine takes.
const TYPICAL_FIRST_TOKEN_MS = 1000;
// The standing at which it weighs about as much as a clean record against none.
const STANDING_SCALE = 2048;

// `recent` holds { ok, tokens, ms, wait } per request, oldest first; `strikes` counts failures in a row.
// `ms` runs from a reply's first fragment to its end, so it measures how fast the peer
// generates and not how long the asker's own prompt took to read. `wait` runs from the
// request to that first fragment: what the asker waits before anything shows, prompt included
// (null when nothing arrived). A reply that stopped midway is a failure,
// whatever arrived of it.
export const NO_OBSERVATIONS = Object.freeze({ recent: Object.freeze([]), strikes: 0, cooldownUntil: 0 });

const remember = (observations, request) => [...observations.recent, request].slice(-RECENT_REQUESTS);

export const afterSuccess = (observations, tokens, ms, wait?) =>
  ({ recent: remember(observations, { ok: true, tokens, ms, wait }), strikes: 0, cooldownUntil: 0 });

export function afterFailure(observations, now) {
  const strikes = observations.strikes + 1;
  return {
    recent: remember(observations, { ok: false, tokens: 0, ms: 0, wait: null }),
    strikes,
    cooldownUntil: now + Math.min(COOLDOWN_MAX_MS, COOLDOWN_BASE_MS * 2 ** (strikes - 1)),
  };
}

export const inCooldown = (observations, now) => now < observations.cooldownUntil;

// The share of recent requests the peer answered, or null before the first one.
export const successRate = ({ recent }) =>
  (recent.length ? recent.filter(request => request.ok).length / recent.length : null);

// The speed of one reply: `tokens` written in `ms` of writing, or null when either is nothing.
export const replySpeed = (tokens, ms) => (tokens > 0 && ms > 0 ? tokens / (ms / 1000) : null);

// Tokens per second over the recent answers, or null when none took measurable time.
export function tokensPerSecond({ recent }) {
  const ms = recent.reduce((sum, request) => sum + request.ms, 0);
  return ms > 0 ? recent.reduce((sum, request) => sum + request.tokens, 0) / (ms / 1000) : null;
}

// The middle of the recent answers' waits for their first fragment, in milliseconds, or null before one was timed.
export function firstTokenMs({ recent }) {
  const waits = recent.filter(request => request.ok && request.wait !== null).map(request => request.wait);
  return waits.length ? median(waits) : null;
}

// Higher is better. Every factor is positive, so none can hide another: a cheaper
// peer always scores above a more expensive one that is otherwise the same.
function score({ cost, standing, observations }) {
  const { recent } = observations;
  // One imagined success and one imagined failure: an untried peer sits between a proven one and a failing one.
  const reliability = (recent.filter(request => request.ok).length + 1) / (recent.length + 2);
  const speed = tokensPerSecond(observations) ?? TYPICAL_TOKENS_PER_SECOND;
  const swiftness = (speed + TYPICAL_TOKENS_PER_SECOND) / (speed + 2 * TYPICAL_TOKENS_PER_SECOND);
  // A peer with which this node stands well, for what it served that peer or peers that peer was served by, is the likeliest to say yes.
  const welcome = 0.5 + Math.atan(standing / STANDING_SCALE) / Math.PI;
  return reliability * swiftness * welcome / cost;
}

// What each route a request can ask for puts first, as a figure where lower is better
// (OpenRouter's `provider.sort`): what the request could cost at worst, the speed at which
// the peer writes, and how long it takes to start. Without one the order is balanced.
const ROUTES = {
  price: candidate => candidate.cost,
  throughput: candidate => -(tokensPerSecond(candidate.observations) ?? TYPICAL_TOKENS_PER_SECOND),
  latency: candidate => firstTokenMs(candidate.observations) ?? TYPICAL_FIRST_TOKEN_MS,
};
export const ROUTE_SORTS = Object.keys(ROUTES);

// Orders candidates ({ cost, standing, observations, warm, failedChecks, ... }) best first.
// `cost` is the most the request at hand could cost with the candidate, in credits, so a price
// counts by the tokens the request reads and writes. `standing` is this node's standing with the candidate, in credits, as far as this node can
// tell. Peers that are cooling down stay in the list, behind every peer that is not, as a last
// resort. `warm` says the peer has the model loaded now, by its own account: a claim, so it
// only breaks a tie, sparing the wait while a cold peer reads the weights. A peer that failed
// spot checks for the model is left out: what it answers is most likely another model than the
// one asked for, and no reply is better than a reply from the wrong weights. `sort`, one of
// ROUTE_SORTS or null, puts what it names ahead of the balanced score, which still decides between equals.
export function rankProviders(candidates, now, sort = null) {
  const routeFigure = sort ? ROUTES[sort] : () => 0;
  return candidates
    .filter(candidate => !candidate.failedChecks)
    .map(candidate => ({ candidate, cooling: inCooldown(candidate.observations, now), figure: routeFigure(candidate), score: score(candidate) }))
    .sort((a, b) => a.cooling - b.cooling || a.figure - b.figure || b.score - a.score || Number(b.candidate.warm === true) - Number(a.candidate.warm === true))
    .map(({ candidate }) => candidate);
}

// The candidates (each with its `peerId`) a request is to be put to, in the order to ask them,
// by what the request asks of its providers (src/shared/protocol/inference-request.ts `routePreferences`): only peers in
// `only` when it is given, none in `ignore`, those in `order` first and in that order, then the
// rest by `rankProviders`. Without `allow_fallbacks`, the peers named in `order`, or when it
// names none the one the ranking puts first, are all that is asked.
export function routeProviders(candidates, now, { sort, order, only, ignore, allow_fallbacks }) {
  const allowed = candidates.filter(candidate => (!only || only.includes(candidate.peerId)) && !ignore.includes(candidate.peerId));
  const ranked = rankProviders(allowed, now, sort);
  const named = [...new Set(order)].flatMap(peerId => ranked.filter(candidate => candidate.peerId === peerId));
  if (!allow_fallbacks) return order.length ? named : ranked.slice(0, 1);
  return [...named, ...ranked.filter(candidate => !order.includes(candidate.peerId))];
}
