// Which peer to ask first. The score comes from what this node saw happen to its own
// requests; nothing a peer says about itself is scored, and its word that it has the model
// loaded only settles a tie.

// Requests remembered per peer; older ones no longer say much about it.
export const RECENT_REQUESTS = 20;
// A failed or busy peer waits this long before it is preferred again, doubling with each failure in a row.
const COOLDOWN_BASE_MS = 2_000;
const COOLDOWN_MAX_MS = 300_000;
// A peer of unknown speed is ranked as if it were this fast.
const TYPICAL_TOKENS_PER_SECOND = 20;
// The standing at which it weighs about as much as a clean record against none.
const STANDING_SCALE = 2048;

// `recent` holds { ok, tokens, ms } per request, oldest first; `strikes` counts failures in a row.
// `ms` runs from a reply's first fragment to its end, so it measures how fast the peer
// generates and not how long the asker's own prompt took to read. A reply that stopped
// midway is a failure, whatever arrived of it.
export const NO_OBSERVATIONS = Object.freeze({ recent: Object.freeze([]), strikes: 0, cooldownUntil: 0 });

const remember = (observations, request) => [...observations.recent, request].slice(-RECENT_REQUESTS);

export const afterSuccess = (observations, tokens, ms) =>
  ({ recent: remember(observations, { ok: true, tokens, ms }), strikes: 0, cooldownUntil: 0 });

export function afterFailure(observations, now) {
  const strikes = observations.strikes + 1;
  return {
    recent: remember(observations, { ok: false, tokens: 0, ms: 0 }),
    strikes,
    cooldownUntil: now + Math.min(COOLDOWN_MAX_MS, COOLDOWN_BASE_MS * 2 ** (strikes - 1)),
  };
}

export const inCooldown = (observations, now) => now < observations.cooldownUntil;

// The share of recent requests the peer answered, or null before the first one.
export const successRate = ({ recent }) =>
  (recent.length ? recent.filter(request => request.ok).length / recent.length : null);

// Tokens per second over the recent answers, or null when none took measurable time.
export function tokensPerSecond({ recent }) {
  const ms = recent.reduce((sum, request) => sum + request.ms, 0);
  return ms > 0 ? recent.reduce((sum, request) => sum + request.tokens, 0) / (ms / 1000) : null;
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

// Orders candidates ({ cost, standing, observations, warm, failedChecks, ... }) best first.
// `cost` is the most the request at hand could cost with the candidate, in credits, so a price
// counts by the tokens the request reads and writes. `standing` is this node's standing with the candidate, in credits, as far as this node can
// tell. Peers that are cooling down stay in the list, behind every peer that is not, as a last
// resort. `warm` says the peer has the model loaded now, by its own account: a claim, so it
// only breaks a tie, sparing the wait while a cold peer reads the weights. A peer that failed
// spot checks for the model is left out: what it answers is most likely another model than the
// one asked for, and no reply is better than a reply from the wrong weights.
export function rankProviders(candidates, now) {
  return candidates
    .filter(candidate => !candidate.failedChecks)
    .map(candidate => ({ candidate, cooling: inCooldown(candidate.observations, now), score: score(candidate) }))
    .sort((a, b) => a.cooling - b.cooling || b.score - a.score || Number(b.candidate.warm === true) - Number(a.candidate.warm === true))
    .map(({ candidate }) => candidate);
}
