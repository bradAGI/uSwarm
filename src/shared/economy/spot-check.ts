// Spot checks: whether a provider answers like the exact weights it claims to serve.
//
// Two honest copies of one file, asked the same short prompt at temperature 0, start their
// answers with the same word almost every time: 99–100% for the same engine, about 96%
// across two engines, and never below 86% in the measurements this rule was set from.
// Other weights agree far less often. A provider is therefore compared, probe by probe,
// with another source of the same fingerprint, and marked when its recent agreement is
// too low to be the luck of an honest copy.
//
// The rule is a one-sided binomial test of the recent probes against HONEST_AGREEMENT, a
// rate below anything honest copies were seen to reach. A provider is marked once the
// chance that an honest copy agrees this rarely falls below FAIL_LEVEL, and only after
// MIN_PROBES, so that a few unlucky probes never condemn anyone. Only RECENT_PROBES are
// kept, so a provider that starts serving the right weights is cleared again: once its
// recent agreement is no longer unlikely for an honest copy at RESTORE_LEVEL. The gap
// between the two levels keeps a provider near the line from flapping.

export const HONEST_AGREEMENT = 0.8;
export const FAIL_LEVEL = 0.001;
export const RESTORE_LEVEL = 0.05;
export const MIN_PROBES = 12;
export const RECENT_PROBES = 50;
// What a probe asks for: the first word is what is compared, and a small randomized budget
// prevents providers from fingerprinting probes solely by `max_tokens === 4`.
export const PROBE_TOKENS = 4;
const PROBE_TOKEN_CHOICES = [4, 6, 8, 12, 16];

// `recent` holds whether each recent probe agreed, oldest first; `failed` whether the provider is marked.
export const NO_PROBES = Object.freeze({ recent: Object.freeze([]), failed: false });

// P(X <= k) for X ~ Binomial(n, p), summed term by term: n is never more than a few dozen.
export function binomialAtMost(k, n, p) {
  if (p >= 1) return k >= n ? 1 : 0;
  let term = (1 - p) ** n;
  let sum = term;
  for (let i = 0; i < Math.min(k, n); i++) {
    term *= ((n - i) / (i + 1)) * (p / (1 - p));
    sum += term;
  }
  return Math.min(1, sum);
}

export function afterProbe({ recent, failed }, agreed) {
  const kept = [...recent, agreed].slice(-RECENT_PROBES);
  if (kept.length < MIN_PROBES) return { recent: kept, failed: false };
  const chance = binomialAtMost(kept.filter(Boolean).length, kept.length, HONEST_AGREEMENT);
  return { recent: kept, failed: chance < (failed ? RESTORE_LEVEL : FAIL_LEVEL) };
}

// The first word of an answer, as the measurements compared it: any reasoning block left out,
// lowercased, without the punctuation or symbols around it.
export function firstWord(text) {
  const [word = ''] = text.replace(/<think>[\s\S]*?(?:<\/think>|$)/g, '').trim().split(/\s+/);
  return word.replace(/^[\p{P}\p{S}]+|[\p{P}\p{S}]+$/gu, '').toLowerCase();
}

export const sameAnswer = (a, b) => firstWord(a) === firstWord(b);

// Short statements to continue, built afresh from parts at every probe. The parts are many
// enough that the same prompt rarely comes twice, and they read like what people ask.
const SUBJECTS = ['cat', 'king', 'river', 'robot', 'farmer', 'teacher', 'dog', 'bird', 'ship', 'girl', 'boy', 'queen', 'baker', 'doctor', 'pilot', 'fox', 'child', 'painter', 'sailor', 'owl'];
const VERBS = ['saw', 'found', 'wanted', 'liked', 'made', 'took', 'heard', 'opened', 'lost', 'painted', 'carried', 'followed', 'built', 'forgot', 'washed'];
const OBJECTS = ['door', 'letter', 'box', 'garden', 'song', 'boat', 'map', 'cake', 'window', 'key', 'lamp', 'bridge', 'hat', 'stone', 'book'];
const PLACES = ['forest', 'city', 'kitchen', 'desert', 'library', 'harbor', 'village', 'castle', 'market', 'school'];
const ADJECTIVES = ['hot', 'tall', 'fast', 'heavy', 'early', 'bright', 'empty', 'soft', 'narrow', 'loud', 'rough', 'brave', 'wet', 'sharp', 'simple'];
const THINGS = ['a ripe banana', 'fresh snow', 'the night sky', 'a fire truck', 'grass in spring', 'a crow', 'the ocean', 'an orange', 'a lemon', 'rust'];
const LEADS = ['Continue:', 'Finish the sentence:', 'Complete this:', 'Go on:'];

const pick = list => list[crypto.getRandomValues(new Uint32Array(1))[0] % list.length];
const randInt = (min, max) => min + (crypto.getRandomValues(new Uint32Array(1))[0] % (max - min + 1));

export const probeMaxTokens = () => pick(PROBE_TOKEN_CHOICES);

const TIMES = ['morning', 'afternoon', 'evening', 'Tuesday', 'winter', 'autumn', 'spring', 'summer', 'midnight', 'dawn'];
const NAMES = ['Alex', 'Clara', 'Hana', 'Tariq', 'Nora', 'Sam', 'Elena', 'Marco', 'Priya', 'Owen', 'Mei', 'Leo', 'Kofi', 'Sora', 'Mina', 'David'];

const STATEMENTS = [
  () => `On day ${randInt(1, 365)}, the ${pick(ADJECTIVES)} ${pick(SUBJECTS)} ${pick(VERBS)} the ${pick(OBJECTS)} in the ${pick(PLACES)} and`,
  () => `In the ${pick(PLACES)} near mile ${randInt(2, 999)}, ${pick(NAMES)} and the ${pick(SUBJECTS)} ${pick(VERBS)} a`,
  () => `During a ${pick(ADJECTIVES)} ${pick(TIMES)}, ${pick(NAMES)} asked the ${pick(SUBJECTS)} what the opposite of ${pick(ADJECTIVES)} is:`,
  () => `At chapter ${randInt(1, 400)}, ${pick(NAMES)} told the ${pick(SUBJECTS)} that the color of ${pick(THINGS)} is`,
  () => `After walking ${randInt(2, 500)} steps past the ${pick(PLACES)}, a ${pick(ADJECTIVES)} ${pick(SUBJECTS)}`,
  () => `${pick(NAMES)} counted ${randInt(10, 9999)} ${pick(OBJECTS)}s on the ${pick(ADJECTIVES)} table, then the ${pick(SUBJECTS)}`,
];

// A probe as the messages of a chat. Nothing of any conversation of the owner's is in it.
export const probeMessages = () => [{ role: 'user', content: `${pick(LEADS)} ${pick(STATEMENTS)()}` }];
