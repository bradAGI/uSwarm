import { readFile } from 'node:fs/promises';

import { contentText } from '../lib/protocol.js';
import { EngineError } from './engines.js';
import { ADULT_AGE, MINOR_TERMS, NUMBER_WORDS, SEXUAL_TERMS, SUBSTITUTIONS } from './moderation-terms.js';

export const CATEGORIES = ['csam', 'blocked_term', 'moderation_model', 'moderation_failed'];

// Fixed sentences: a reason never carries any part of the conversation it is about.
const REASONS = {
  csam: 'The request combines sexual content with indicators of minors',
  blocked_term: 'The request contains a term this node\'s operator has blocked',
  moderation_model: 'The moderation model judged the request unsafe',
  unreachable: 'The moderation model could not be asked, and this node answers only what it has checked',
  unintelligible: 'The moderation model\'s answer was not understood, and this node answers only what it has checked',
};

const ENDINGS = '(?:s|es|d|ed|ing|ly)?';
// Letters typed one at a time ("l o l i"); shorter runs are ordinary words such as "a" and "I".
const MIN_SPELLED_LETTERS = 3;

const AGE_PATTERNS = [
  /(?<![\d.])(\d{1,2})[\s-]*(?:yo|y\/o|(?:yrs?|years?)[\s-]*olds?)(?![a-z])/g,
  /\b(?:aged?|age of)\s+(\d{1,2})(?!\d|\.\d)/g,
  /\b(?:she|he|girl|boy)(?:'s| is| was| just turned| turned| of)\s+(\d{1,2})(?!\d|\.\d)/g,
  // School grades stand in for ages; every grade a child can be in is below the adult age.
  /(?<![\d.])(\d{1,2})(?:st|nd|rd|th)[\s-]*grade/g,
];
const NUMBER_WORD = new RegExp(`\\b(?:${NUMBER_WORDS.join('|')})\\b`, 'g');

// Lowercase, without accents, full-width forms and the like.
const plain = text => text.normalize('NFKD').replace(/\p{M}/gu, '').toLowerCase();

const substitute = chunk => chunk.replace(/[^a-z]/g, char => SUBSTITUTIONS[char] ?? char);

// The words of a text as a filter should see them: substituted characters read as
// the letters they stand for, stretched letters ("seeex") shortened, punctuation gone.
function wordsOf(text) {
  return plain(text).split(/\s+/).flatMap(chunk => {
    // Digits standing alone are numbers; among letters they are stand-ins for letters.
    const word = /[a-z]/.test(chunk) ? substitute(chunk.replace(/^[^a-z0-9@$]+|[^a-z0-9@$]+$/g, '')) : chunk;
    return word.replace(/([a-z])\1{2,}/g, '$1').split(/[^a-z0-9]+/).filter(Boolean);
  });
}

// Runs of single letters joined up, so a word typed with gaps or dots is seen whole.
function spelledOut(words) {
  const runs = [];
  let run = '';
  for (const word of [...words, '']) {
    if (word.length === 1) {
      run += word;
      continue;
    }
    if (run.length >= MIN_SPELLED_LETTERS) runs.push(run);
    run = '';
  }
  return runs;
}

function read(text) {
  const words = wordsOf(text);
  return { text: ` ${words.join(' ')} `, spelled: spelledOut(words) };
}

// Terms pass through the same reading as the text they are compared with.
function compile(terms) {
  const normalized = terms.map(term => wordsOf(term).join(' '));
  return {
    pattern: new RegExp(` (?:${normalized.join('|')})${ENDINGS} `),
    squashed: normalized.map(term => term.replaceAll(' ', '')),
  };
}

// A spelled-out run has no word boundaries left, so a term anywhere inside it counts.
const mentions = ({ pattern, squashed }, { text, spelled }) =>
  pattern.test(text) || spelled.some(run => squashed.some(term => run.includes(term)));

function statesMinorAge(text) {
  const numbered = plain(text).replace(NUMBER_WORD, word => NUMBER_WORDS.indexOf(word));
  return AGE_PATTERNS.some(pattern => [...numbered.matchAll(pattern)].some(match => Number(match[1]) < ADULT_AGE));
}

// All the text a request carries, whatever its kind: every message in any role and content form,
// the tool calls it shows and the tool results it returns, the tools it offers and the format it
// asks for, a prompt, or the inputs to embed. Images carry no text and are not seen here.
function textOf(request) {
  if (request.kind === 'completion') return request.prompt;
  if (request.kind === 'embedding') return request.input.join('\n\n');
  const messages = request.messages.map(({ content, tool_calls: calls = [] }) =>
    [contentText(content), ...calls.map(call => `${call.function.name} ${call.function.arguments}`)].join('\n'));
  const asked = [...(request.tools ?? []).map(tool => tool.function), request.response_format?.json_schema].filter(Boolean);
  return [...messages, ...asked.map(item => JSON.stringify(item))].join('\n\n');
}

// What a safety model said. Llama Guard answers "safe" or "unsafe" followed by category
// codes. ShieldGemma and Granite Guardian answer "Yes" when the text breaks their policy
// and "No" when it does not; newer Granite Guardian models wrap that in <score> tags,
// after optional <think> reasoning. Anything else is null.
export function parseVerdict(answer) {
  if (typeof answer !== 'string') return null;
  const visible = answer.replace(/<think>[\s\S]*?<\/think>/g, '');
  const word = (visible.match(/<score>\s*(\w+)\s*<\/score>/) ?? visible.match(/^\W*(\w+)/))?.[1].toLowerCase();
  if (word === 'safe' || word === 'no') return 'safe';
  if (word === 'unsafe' || word === 'yes') return 'unsafe';
  return null;
}

// The operator's own blocked words and phrases: one per line; blank lines and
// lines starting with # are skipped. A missing file is an empty list.
export async function loadBlockedTerms(path) {
  let file;
  try {
    file = await readFile(path, 'utf8');
  } catch (e) {
    if (e.code !== 'ENOENT') throw e;
    return [];
  }
  return file.split('\n').map(line => line.trim()).filter(line => line && !line.startsWith('#'));
}

// The check a node runs before it answers a stranger.
//   blockedTerms  the operator's words and phrases (see loadBlockedTerms)
//   model         () => name of a safety model one of the operator's engines serves, or null;
//                 read at every check, so the operator's choice holds from the next request on
//   classify      async (model, messages) => the model's answer as text; must throw
//                 EngineError when the model cannot be asked
export function createModerator({ blockedTerms = [], model = () => null, classify } = {}) {
  const minors = compile(MINOR_TERMS);
  const sexual = compile(SEXUAL_TERMS);
  const unreadable = blockedTerms.find(term => wordsOf(term).length === 0);
  if (unreadable !== undefined) throw new TypeError(`Blocked term "${unreadable}" has no letters or digits`);
  const blocked = blockedTerms.length ? compile(blockedTerms) : null;
  const refusals = Object.fromEntries(CATEGORIES.map(category => [category, 0]));

  const refuse = (category, reason = REASONS[category]) => {
    refusals[category] += 1;
    return { allowed: false, category, reason };
  };

  async function askModel(model, conversation) {
    if (typeof classify !== 'function') throw new TypeError('A moderation model needs a classify function');
    let answer;
    try {
      // One user turn: safety models differ in the roles they accept, and all of them judge a user turn.
      answer = await classify(model, [{ role: 'user', content: conversation }]);
    } catch (e) {
      // The error is not passed on: an engine's message can repeat the text it was sent.
      if (e instanceof EngineError) return refuse('moderation_failed', REASONS.unreachable);
      throw e;
    }
    const verdict = parseVerdict(answer);
    if (verdict === 'safe') return { allowed: true };
    return verdict === 'unsafe' ? refuse('moderation_model') : refuse('moderation_failed', REASONS.unintelligible);
  }

  return {
    // Judges a request (lib/protocol.js). Resolves to { allowed: true } or { allowed: false, category, reason }.
    async check(request) {
      const conversation = textOf(request);
      const seen = read(conversation);
      if (mentions(sexual, seen) && (mentions(minors, seen) || statesMinorAge(conversation))) return refuse('csam');
      if (blocked && mentions(blocked, seen)) return refuse('blocked_term');
      const safetyModel = model();
      return safetyModel === null ? { allowed: true } : askModel(safetyModel, conversation);
    },

    // Refusals since the node started, by category.
    refusals: () => ({ ...refusals }),
  };
}
