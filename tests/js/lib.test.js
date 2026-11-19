import { test } from 'node:test';
import assert from 'node:assert/strict';

import { esc } from '../../lib/html.js';
import { PROMPT_TOKENS_PER_REPLY_TOKEN, billedPromptTokens, billedRequest, billedTokens, interruptedTokens, promptTokenBound, textTokenBound, worstCaseTokens } from '../../lib/credits.js';
import { KNOWN_MODELS } from '../../lib/model-sizes.js';
import { fromBaseUnits, perMillionTokens, toBaseUnits } from '../../lib/money.js';
import { MAX_PAYMENT_OPTIONS } from '../../lib/payment-wire.js';
import { DEMAND_DECAY, DEMAND_RISE, bitsPerWeight, defaultPrice, farAboveTypical, parametersInName, parametersOf, postedPrice, steppedMultiplier, typicalPrice } from '../../lib/pricing.js';
import { MAX_EXCHANGED_PEERS, MAX_FRAGMENT_LENGTH, UNMETERED_REFUSAL, chatMessages, parseFrame, parseMessage } from '../../lib/protocol.js';
import { NO_OBSERVATIONS, afterFailure, afterSuccess, inCooldown, rankProviders, successRate, tokensPerSecond } from '../../lib/provider-score.js';
import { MAX_RECEIPT_IDS, MAX_RECEIPTS_PER_MESSAGE, receiptId } from '../../lib/receipts.js';
import { sseEvents } from '../../lib/sse.js';
import { createSigner, createVerifier, generateKeyPair, identityFrom, importPeerKey, newNonce } from '../../lib/identity.js';
import { newIdentities, signedReceipt } from './receipt-fixtures.js';

test('esc leaves no character that can break out of text or a quoted attribute', () => {
  for (const hostile of ['"><img src=x onerror=alert(1)>', "' onmouseover='x", '&lt;', '<script>', null, undefined, 42]) {
    assert.doesNotMatch(esc(hostile).replace(/&(amp|lt|gt|quot|#39);/g, ''), /[&<>"']/);
  }
});

// A fixed seed keeps a failure reproducible.
function generator(seed) {
  let state = seed;
  return () => (state = (state * 1664525 + 1013904223) >>> 0) / 2 ** 32;
}

const NAMED_SIZES = [
  ['qwen2.5:0.5b', 0.5e9],
  ['qwen2.5:1.5b', 1.5e9],
  ['llama3.1:70b', 70e9],
  ['deepseek-r1:8b', 8e9],
  ['gemma3:270m', 270e6],
  ['mlx-community/SmolLM-135M-Instruct-4bit', 135e6],
  ['Qwen/Qwen2.5-1.5B-Instruct', 1.5e9],
  ['Qwen/Qwen2.5-7B-Instruct-AWQ', 7e9],
  ['meta-llama/Llama-3.3-70B-Instruct', 70e9],
  ['mistralai/Mistral-7B-Instruct-v0.3', 7e9],
  ['mistralai/Mixtral-8x7B-Instruct-v0.1', 56e9],
  ['/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf', 3e9],
  ['google/gemma-3-270m-it', 270e6],
  ['HuggingFaceTB/SmolLM2-360M-Instruct', 360e6],
  // A bit width, a context length and a version are not parameter counts.
  ['mlx-community/Phi-3-mini-4k-instruct-8bit', 0],
  ['tests/fixtures/stories260K.gguf', 0],
  ['gpt-4o', 0],
  ['nomic-embed-text-v1.5', 0],
  ['', 0],
];

test('a model name gives up its parameter count, and nothing that only looks like one', () => {
  for (const [name, parameters] of NAMED_SIZES) assert.equal(parametersInName(name), parameters, name);
});

// Names as engines and hubs give them, with the size of the well-known model each one means.
const KNOWN_SIZES = [
  ['phi4:latest', 14_659_507_200],
  ['microsoft/phi-4', 14_659_507_200],
  ['mlx-community/phi-4-4bit', 14_659_507_200],
  ['/models/phi-4-Q4_K_M.gguf', 14_659_507_200],
  ['phi4-mini:latest', 3_836_021_760],
  ['microsoft/Phi-4-mini-instruct', 3_836_021_760],
  ['phi3:latest', 3.82e9],
  ['mistral-large:latest', 122_610_069_504],
  ['mistralai/Mistral-Large-Instruct-2411', 122_610_069_504],
  ['mistral-small:latest', 23.6e9],
  ['mistral-nemo:latest', 12_247_782_400],
  ['mistralai/Mistral-Nemo-Instruct-2407', 12_247_782_400],
  ['mistral:instruct', 7.25e9],
  ['mixtral:latest', 46.7e9],
  ['codestral:latest', 22.2e9],
  ['devstral:latest', 23.6e9],
  ['gemma3:latest', 3.88e9],
  ['gemma2:latest', 9.24e9],
  ['llama3.3:latest', 70.6e9],
  ['llama3.2:latest', 3.21e9],
  ['llama3.1:latest', 8.03e9],
  ['llama3:latest', 8.03e9],
  ['llama2:latest', 6.74e9],
  ['codellama:latest', 6.74e9],
  ['tinyllama:latest', 1.1e9],
  ['llava:latest', 7.24e9],
  ['deepseek-r1:latest', 8.19e9],
  ['gpt-oss:latest', 20.9e9],
  ['qwen3:latest', 8.19e9],
  ['qwen2.5-coder:latest', 7.62e9],
  ['qwen2.5:latest', 7.62e9],
  ['qwq:latest', 32_763_876_352],
  // A size the name states is believed before the table is asked.
  ['gemma3:27b', 27e9],
  ['deepseek-r1:70b', 70e9],
  ['openai/gpt-oss-120b', 120e9],
  // A variant, a successor or a fine-tune is another model, and unknown until it is listed.
  ['phi4-multimodal:latest', 0],
  ['phi3:medium', 0],
  ['gemma3n:latest', 0],
  ['mistral-large-3', 0],
  ['someone/my-phi4-finetune', 0],
  ['llama3.3-abliterated:latest', 0],
  ['tests/fixtures/stories260K.gguf', 0],
  ['gpt-4o', 0],
];

test('a well-known model that states no size is looked up, and nothing that only resembles one', () => {
  for (const [name, parameters] of KNOWN_SIZES) assert.equal(parametersOf(name), parameters, name);
  for (const [name, parameters] of NAMED_SIZES) assert.equal(parametersOf(name), parameters, name);
});

test('every listed model has a size, a source that was read, and a name that reaches it', () => {
  for (const { family, parameters, source } of KNOWN_MODELS) {
    assert.ok(Number.isInteger(parameters) && parameters > 0, family);
    assert.equal(new URL(source).protocol, 'https:', family);
    assert.ok(KNOWN_SIZES.some(([, known]) => known === parameters), `no name in KNOWN_SIZES reaches ${family}`);
  }
});

// Real names with the width of the weights each one states or implies.
const NAMED_BITS = [
  ['mlx-community/SmolLM-135M-Instruct-4bit', 4],
  ['mlx-community/Phi-3-mini-4k-instruct-8bit', 8],
  ['unsloth/Llama-3.2-3B-Instruct-bnb-4bit', 4],
  ['/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf', 4],
  ['bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/Meta-Llama-3.1-8B-Instruct-Q8_0.gguf', 8],
  ['mradermacher/Llama-3.3-70B-Instruct-i1-GGUF/Llama-3.3-70B-Instruct.i1-IQ3_XS.gguf', 3],
  ['Llama-3.2-3B-Instruct-f16.gguf', 16],
  ['gemma-3-4b-it-BF16.gguf', 16],
  ['model-F32.gguf', 16],
  ['llama3.1:8b-instruct-q4_K_M', 4],
  ['llama3.2:3b-instruct-q5_K_M', 5],
  ['qwen2.5:7b-instruct-q6_K', 6],
  ['llama3.1:8b-instruct-fp16', 16],
  ['hf.co/bartowski/Llama-3.2-3B-Instruct-GGUF:Q8_0', 8],
  ['Qwen/Qwen2.5-7B-Instruct-AWQ', 4],
  ['TheBloke/Mistral-7B-Instruct-v0.2-GPTQ', 4],
  ['Qwen/Qwen2.5-7B-Instruct-GPTQ-Int8', 8],
  ['LoneStriker/Mistral-7B-Instruct-v0.2-4.0bpw-h6-exl2', 4],
  // Ollama's plain tags are 4-bit builds.
  ['llama3.3:70b', 4],
  ['gpt-oss:20b', 4],
  ['phi4:latest', 4],
  // Nothing stated, and not in Ollama's form: weights as published.
  ['meta-llama/Llama-3.3-70B-Instruct', 16],
  ['Qwen/Qwen2.5-1.5B-Instruct', 16],
  ['tests/fixtures/stories260K.gguf', 16],
  ['C:\\models\\qwen2.5-7b-instruct.gguf', 16],
  ['', 16],
];

test('a model name gives up how far its weights are compressed', () => {
  for (const [name, bits] of NAMED_BITS) assert.equal(bitsPerWeight(name), bits, name);
});

test('the default price is one credit per started billion parameters, scaled by the width of the weights', () => {
  const prices = [
    ['qwen2.5:0.5b', 1],
    ['Qwen/Qwen2.5-1.5B-Instruct', 2],
    ['meta-llama/Llama-3.3-70B-Instruct', 70],
    ['bartowski/Llama-3.3-70B-Instruct-GGUF/Llama-3.3-70B-Instruct-Q8_0.gguf', 35],
    ['llama3.3:70b-instruct-q4_K_M', 18],
    ['llama3.3:70b', 18],
    ['llama3.3:latest', 18],
    ['Qwen/Qwen2.5-7B-Instruct-AWQ', 2],
    ['microsoft/phi-4', 15],
    ['phi4:latest', 4],
    ['mlx-community/SmolLM-135M-Instruct-4bit', 1],
    // A model whose name gives no size costs the base price.
    ['tests/fixtures/stories260K.gguf', 1],
    ['', 1],
  ];
  for (const [name, price] of prices) assert.equal(defaultPrice(name), price, name);
});

// Ways a name states its width, widest first; a hub-style name without one is full precision.
const WIDTHS = ['', '-fp16', '-8bit', '-Q6_K', '-Q5_K_M', '-Q4_K_M', '-AWQ', '-IQ3_XS', '-Q2_K'];

test('a default price is a positive integer that never falls as the model grows and never rises as its weights shrink', () => {
  const random = generator(3);
  const sizes = Array.from({ length: 400 }, () => Math.floor(10 ** (random() * 6))).sort((a, b) => a - b);
  const previous = WIDTHS.map(() => 1);
  for (const millions of sizes) {
    let wider = Infinity;
    for (const [index, width] of WIDTHS.entries()) {
      const name = `org/model-${millions}M-Instruct${width}`;
      const price = defaultPrice(name);
      assert.ok(Number.isInteger(price) && price >= 1, `${name} costs ${price}`);
      assert.ok(price >= previous[index], `${name} costs ${price}, less than a smaller model`);
      assert.ok(price <= wider, `${name} costs ${price}, more than the same model with wider weights`);
      assert.ok(price <= Math.max(1, Math.ceil(millions / 1000)), `${name} costs ${price}, more than its parameters allow`);
      previous[index] = price;
      wider = price;
    }
  }
});

test('a provider and an asker work out the same default price, whatever size the provider advertises', () => {
  const random = generator(5);
  for (const [name] of [...NAMED_SIZES, ...KNOWN_SIZES, ...NAMED_BITS]) {
    if (!name) continue;
    const inflated = { model_id: 'm', name, size_bytes: Math.floor(random() * 1e12), parameters: Math.floor(random() * 1e12), price: 1 + Math.floor(random() * 1000) };
    const [seen] = parseMessage(JSON.stringify({ type: 'catalog', models: [inflated] })).models;
    assert.equal(defaultPrice(seen.name), defaultPrice(name), name);
  }
});

test('the typical price is the median of those posted, and only a price well above it stands out', () => {
  assert.equal(typicalPrice([]), null);
  assert.equal(typicalPrice([7]), 7);
  assert.equal(typicalPrice([1, 4]), 2.5);
  assert.equal(typicalPrice([9, 1, 2]), 2);
  assert.deepEqual([1, 2, 4, 5].map(price => farAboveTypical(price, 2)), [false, false, false, true]);
  assert.equal(farAboveTypical(1000, null), false);

  const random = generator(6);
  for (let run = 0; run < 500; run++) {
    const prices = Array.from({ length: 1 + Math.floor(random() * 9) }, () => 1 + Math.floor(random() * 50));
    const typical = typicalPrice(prices);
    assert.ok(prices.filter(price => price <= typical).length * 2 >= prices.length);
    assert.ok(prices.filter(price => price >= typical).length * 2 >= prices.length);
    assert.equal(typicalPrice([...prices].reverse()), typical, 'the order they arrive in does not matter');
    // One peer asking any amount cannot make itself look typical among three honest ones.
    const honest = [typical, typical, typical];
    assert.equal(typicalPrice([...honest, 1e9]), typical);
    assert.equal(farAboveTypical(Math.min(...prices), typical), false, 'the best price is never far above the typical one');
  }
});

test('demand moves a price only between its floor and ceiling, up when busy and back down when served', () => {
  const random = generator(4);
  for (let run = 0; run < 200; run++) {
    const floor = 0.5 + random() * 3;
    const ceiling = floor + random() * 4;
    const model = `org/model-${1 + Math.floor(random() * 400)}B`;
    let multiplier = floor;
    for (let step = 0; step < 60; step++) {
      const busy = random() < 0.5;
      const next = steppedMultiplier(multiplier, busy, floor, ceiling);
      assert.ok(next >= floor && next <= ceiling);
      const [before, after] = [postedPrice(model, multiplier), postedPrice(model, next)];
      assert.ok(Number.isInteger(after) && after >= 1);
      assert.ok(busy ? next >= multiplier && after >= before : next <= multiplier && after <= before);
      multiplier = next;
    }
    // Enough refusals reach the ceiling, and enough served requests come all the way back.
    for (let i = 0; i < (ceiling - floor) / DEMAND_RISE + 1; i++) multiplier = steppedMultiplier(multiplier, true, floor, ceiling);
    assert.equal(multiplier, ceiling);
    for (let i = 0; i < (ceiling - floor) / DEMAND_DECAY + 1; i++) multiplier = steppedMultiplier(multiplier, false, floor, ceiling);
    assert.equal(multiplier, floor);
  }
  // Bounds that moved since the last request pull the multiplier back inside them.
  assert.equal(steppedMultiplier(4, false, 1, 2), 2);
  assert.equal(steppedMultiplier(1, true, 3, 4), 3);
  assert.equal(postedPrice('meta-llama/Llama-3.1-70B-Instruct', 1.5), 105);
});

// A provider as the ranking sees it; `history` lists outcomes, oldest first.
function provider(overrides = {}, history = []) {
  let observations = NO_OBSERVATIONS;
  let now = 0;
  for (const outcome of history) {
    now += 1000;
    observations = outcome === 'fail' ? afterFailure(observations, now) : afterSuccess(observations, outcome.tokens, outcome.ms);
  }
  return { price: 1, standing: 0, observations, ...overrides };
}
const ok = { tokens: 20, ms: 1000 };
const LONG_AFTER = 1e12;

test('what a node saw of a peer gives its success rate, its speed and its cooldown', () => {
  assert.equal(successRate(NO_OBSERVATIONS), null);
  assert.equal(tokensPerSecond(NO_OBSERVATIONS), null);
  assert.equal(inCooldown(NO_OBSERVATIONS, 0), false);

  const mixed = provider({}, [ok, 'fail', { tokens: 60, ms: 1000 }, ok]).observations;
  assert.equal(successRate(mixed), 0.75);
  assert.equal(tokensPerSecond(mixed), 100 / 3);
  assert.equal(tokensPerSecond(provider({}, ['fail']).observations), null);
  assert.equal(tokensPerSecond(afterSuccess(NO_OBSERVATIONS, 5, 0)), null, 'an instant reply measures nothing');

  // Each failure in a row keeps the peer back for longer, up to a limit; one success clears it.
  let failing = NO_OBSERVATIONS;
  let previousWait = 0;
  for (let i = 0; i < 40; i++) {
    failing = afterFailure(failing, 1000);
    assert.ok(inCooldown(failing, 1000));
    const wait = failing.cooldownUntil - 1000;
    assert.ok(wait >= previousWait && wait <= 3_600_000, `a wait of ${wait} ms after ${i + 1} failures`);
    previousWait = wait;
  }
  const firstWait = afterFailure(NO_OBSERVATIONS, 1000).cooldownUntil - 1000;
  assert.ok(previousWait > firstWait);
  assert.equal(inCooldown(failing, LONG_AFTER), false);
  const cleared = afterSuccess(failing, 20, 1000);
  assert.equal(inCooldown(cleared, 1000), false);
  assert.equal(afterFailure(cleared, 1000).cooldownUntil - 1000, firstWait);

  // Only recent requests count.
  const recovered = provider({}, [...Array(50).fill('fail'), ...Array(50).fill(ok)]).observations;
  assert.equal(successRate(recovered), 1);
});

test('providers are ranked by what was observed of them, their price and their standing', () => {
  const first = (a, b, now = LONG_AFTER) => {
    assert.equal(rankProviders([a, b], now)[0], a);
    assert.equal(rankProviders([b, a], now)[0], a);
  };
  first(provider({ price: 1 }), provider({ price: 2 }));
  first(provider({ standing: 100 }), provider({ standing: 0 }));
  first(provider({ standing: 0 }), provider({ standing: -100 }));
  first(provider({}, [ok, ok, ok]), provider());
  first(provider(), provider({}, ['fail', 'fail', 'fail']));
  first(provider({}, [ok, ok, 'fail', ok]), provider({}, [ok, 'fail', 'fail', ok]));
  first(provider({}, [{ tokens: 80, ms: 1000 }]), provider({}, [{ tokens: 8, ms: 1000 }]));
  // A cheap, fast peer that owes us still waits its turn while it is cooling down.
  const cooling = provider({ price: 1, standing: 1e6 }, [...Array(10).fill({ tokens: 500, ms: 1000 }), 'fail']);
  first(provider({ price: 4, standing: -1e6 }, ['fail', ok]), cooling, cooling.observations.cooldownUntil - 1);
  assert.deepEqual(rankProviders([], 0), []);
});

test('ranking keeps every provider, puts none that is cooling down ahead of one that is not, and prefers the cheaper and the one this node stands better with', () => {
  const random = generator(5);
  const outcomes = [ok, 'fail', { tokens: 200, ms: 1000 }, { tokens: 0, ms: 1000 }];
  const now = 60_000;
  for (let run = 0; run < 500; run++) {
    const candidates = Array.from({ length: 1 + Math.floor(random() * 6) }, () => provider(
      { price: 1 + Math.floor(random() * 8), standing: Math.floor((random() - 0.5) * 8000) },
      Array.from({ length: Math.floor(random() * 30) }, () => outcomes[Math.floor(random() * outcomes.length)])));
    const ranked = rankProviders(candidates, now);
    assert.equal(ranked.length, candidates.length);
    assert.deepEqual(new Set(ranked), new Set(candidates));
    const cooling = ranked.map(candidate => inCooldown(candidate.observations, now));
    assert.deepEqual(cooling, [...cooling].sort(), 'cooling providers come last');

    const costlier = { ...candidates[0], price: candidates[0].price + 1 };
    const withCostlier = rankProviders([costlier, ...candidates], now);
    assert.ok(withCostlier.indexOf(candidates[0]) < withCostlier.indexOf(costlier));
    const welcoming = { ...candidates[0], standing: candidates[0].standing + 500 };
    const withWelcoming = rankProviders([...candidates, welcoming], now);
    assert.ok(withWelcoming.indexOf(welcoming) < withWelcoming.indexOf(candidates[0]));
  }
});

const TEXT_PIECES = ['the', 'a', 'story', 'Once upon a time', '.', ' ', '\n', '\t', '    ', ' '.repeat(40), '。', '\u{1F642}', 'ß', ' ', '{"k": 1}', '\uD800'];
const sampleText = random =>
  Array.from({ length: Math.floor(random() * 40) }, () => TEXT_PIECES[Math.floor(random() * TEXT_PIECES.length)]).join('');
const whitespaceIn = text => text.length - text.replace(/\s/g, '').length;

test('the tokens a text can hold grow with its visible characters and barely with whitespace', () => {
  const random = generator(1);
  for (let i = 0; i < 2000; i++) {
    const text = sampleText(random);
    const whitespace = whitespaceIn(text);
    const beyondEmpty = textTokenBound(text) - textTokenBound('');
    assert.ok(Number.isInteger(beyondEmpty));
    assert.ok(beyondEmpty >= (text.length - whitespace) / 4, 'every four visible characters count as a token');
    assert.ok(beyondEmpty <= (text.length - whitespace) / 4 + whitespace / 16 + 2, 'nothing else counts for much');
    const padding = Math.floor(random() * 500);
    assert.ok(textTokenBound(text + ' '.repeat(padding)) - textTokenBound(text) <= Math.ceil(padding / 16));
    assert.ok(textTokenBound(text + sampleText(random)) >= textTokenBound(text), 'more text never counts for less');
  }
});

// A reply as it crosses the wire: fragments of any size, each parsed by the asking side.
function overTheWire(text, random) {
  let received = '';
  for (let at = 0; at < text.length;) {
    const piece = text.slice(at, at += 1 + Math.floor(random() * 40));
    received += parseMessage(JSON.stringify({ type: 'fragment', job_id: 'j', text: piece })).text;
  }
  return received;
}

test('the billed count respects all three bounds, is the same on both ends of the wire, and cannot be padded', () => {
  const random = generator(2);
  for (let i = 0; i < 2000; i++) {
    const text = sampleText(random);
    const reported = Math.floor(random() * 300);
    const maxTokens = 1 + Math.floor(random() * 300);
    const billed = billedTokens(text, reported, maxTokens);
    assert.ok(Number.isInteger(billed) && billed >= 0);
    assert.equal(billed, text ? Math.min(reported, maxTokens, textTokenBound(text)) : 0);

    const { usage } = parseMessage(JSON.stringify({ type: 'response', job_id: 'j', usage: { completion_tokens: reported, prompt_tokens: 0 } }));
    assert.equal(billedTokens(overTheWire(text, random), usage.completion_tokens, maxTokens), billed);

    for (const padded of [text + ' '.repeat(5000), '\n'.repeat(5000) + text, text.repeat(50), sampleText(random).repeat(200)]) {
      assert.ok(billedTokens(padded, 1e12, maxTokens) <= maxTokens);
    }
  }
  for (const bogus of [-5, 1.5, NaN, Infinity, '50', null, undefined]) assert.equal(billedTokens('x'.repeat(4000), bogus, 256), 0);
});

test('a reply that stopped early is billed for its text alone, the same on both ends, and never more than was asked for', () => {
  const random = generator(3);
  for (let i = 0; i < 2000; i++) {
    const text = sampleText(random);
    const maxTokens = 1 + Math.floor(random() * 300);
    const billed = interruptedTokens(text, 'Peer disconnected', maxTokens);
    assert.ok(Number.isInteger(billed) && billed >= 0 && billed <= maxTokens);
    assert.equal(billed > 0, text.length > 0, 'text is billed, and nothing else is');
    assert.equal(interruptedTokens(overTheWire(text, random), 'Peer disconnected', maxTokens), billed);
    assert.ok(interruptedTokens(text + sampleText(random), 'Peer disconnected', maxTokens) >= billed, 'more text never costs less');
    // Stopping a reply early never costs more than letting the engine finish and report the same text.
    assert.ok(billed >= billedTokens(text, Math.floor(random() * 300), maxTokens) || text === '');
    assert.equal(interruptedTokens(text, UNMETERED_REFUSAL, maxTokens), 0, 'a reply nobody could meter is free');
  }
});

const sampleMessages = random =>
  Array.from({ length: 1 + Math.floor(random() * 6) }, () => ({ role: random() < 0.5 ? 'user' : 'assistant', content: sampleText(random) }));

test('a request is billed for its prompt too: from the text both ends hold, capped by the engine\'s count, and only when a reply came', () => {
  const random = generator(7);
  const stopped = 'Peer disconnected';
  for (let i = 0; i < 2000; i++) {
    const messages = sampleMessages(random);
    const bound = promptTokenBound(messages);
    assert.ok(Number.isInteger(bound) && bound > 0);
    assert.ok(promptTokenBound([...messages, { role: 'user', content: '' }]) > bound, 'every message counts for something');
    const longer = messages.map((message, at) => (at ? message : { ...message, content: message.content + sampleText(random) }));
    assert.ok(promptTokenBound(longer) >= bound, 'more text never counts for less');

    const reported = Math.floor(random() * 2 * bound);
    assert.equal(billedPromptTokens(messages, reported), Math.min(reported, bound));
    for (const bogus of [undefined, null, -1, 1.5, NaN, Infinity, '9']) assert.equal(billedPromptTokens(messages, bogus), bound);

    const text = sampleText(random);
    const maxTokens = 1 + Math.floor(random() * 300);
    const usage = { completion_tokens: Math.floor(random() * 300), prompt_tokens: reported };
    const promptCost = tokens => Math.ceil(tokens / PROMPT_TOKENS_PER_REPLY_TOKEN);
    const whole = billedRequest(messages, text, maxTokens, { usage });
    assert.equal(whole.reply, billedTokens(text, usage.completion_tokens, maxTokens));
    assert.equal(whole.total, whole.reply ? whole.reply + promptCost(Math.min(reported, bound)) : 0);
    // No engine counted the prompt of a reply that stopped early, so it is billed at its bound.
    const cut = billedRequest(messages, text, maxTokens, { error: stopped });
    assert.equal(cut.reply, interruptedTokens(text, stopped, maxTokens));
    assert.equal(cut.total, cut.reply ? cut.reply + promptCost(bound) : 0);
    assert.deepEqual(billedRequest(messages, text, maxTokens, { error: UNMETERED_REFUSAL }), { reply: 0, total: 0 });
    assert.deepEqual(billedRequest(messages, '', maxTokens, { usage }), { reply: 0, total: 0 }, 'a prompt nobody answered is free');

    for (const bill of [whole, cut]) {
      assert.ok(Number.isInteger(bill.total) && bill.total >= bill.reply);
      assert.ok(bill.total <= worstCaseTokens(messages, maxTokens), 'never more than was set aside before serving');
    }

    // The asking side bills from what crossed the wire and reaches the same figures.
    const request = parseMessage(JSON.stringify({ ...REQUEST, messages, max_tokens: maxTokens }));
    const response = parseMessage(JSON.stringify({ type: 'response', job_id: 'j', usage }));
    assert.deepEqual(billedRequest(request.messages, overTheWire(text, random), request.max_tokens, { usage: response.usage }), whole);
    assert.deepEqual(billedRequest(request.messages, overTheWire(text, random), request.max_tokens, { error: stopped }), cut);
  }
});

// A byte stream that hands out `text` in pieces of random size, as a network would.
function inPieces(text, random) {
  const bytes = new TextEncoder().encode(text);
  let at = 0;
  return new ReadableStream({
    pull(controller) {
      if (at >= bytes.length) return controller.close();
      controller.enqueue(bytes.slice(at, at += 1 + Math.floor(random() * 12)));
    },
  });
}

test('server-sent events are read the same however the bytes are split', async () => {
  const random = generator(4);
  const events = [{ text: 'Once' }, { text: ' upon — a\ntime 🙂' }, { choices: [], usage: { completion_tokens: 3 } }];
  const stream = [': keep-alive', '', ...events.flatMap(event => [`data: ${JSON.stringify(event)}`, '']), 'data: [DONE]', '', ''];
  for (const newline of ['\n', '\r\n']) {
    for (let i = 0; i < 50; i++) {
      const read = [];
      for await (const event of sseEvents(inPieces(stream.join(newline), random))) read.push(event);
      assert.deepEqual(read, events);
    }
  }
  await assert.rejects(async () => {
    for await (const event of sseEvents(inPieces('data: {"cut', random))) assert.fail(`read ${event}`);
  }, SyntaxError);
});

const CHAT = [{ role: 'system', content: 'Be brief.' }, { role: 'user', content: 'Hello' }];
const REQUEST = { type: 'request', job_id: 'j', model_id: 'm', messages: CHAT, max_tokens: 5, price: 1, nonce: 'n' };
const VALID_MESSAGES = [
  REQUEST,
  { type: 'announce', nickname: 'ada' },
  { type: 'announce', nickname: '' },
  { type: 'peers', peers: [{ peer_id: 'b'.repeat(32), address: 'endpointabc' }] },
  { type: 'catalog', models: [{ model_id: 'f'.repeat(40), name: 'qwen2.5:0.5b', size_bytes: 1200, price: 3 }] },
  { type: 'request', job_id: 'job1', model_id: 'f'.repeat(40), messages: CHAT, max_tokens: 64, price: 3, nonce: 'bm9uY2U=' },
  { type: 'fragment', job_id: 'job1', text: 'Hi' },
  { type: 'fragment', job_id: 'job1', text: 'x'.repeat(MAX_FRAGMENT_LENGTH) },
  { type: 'cancel', job_id: 'job1' },
  { type: 'response', job_id: 'job1', usage: { completion_tokens: 2, prompt_tokens: 1 } },
  { type: 'response', job_id: 'job1', error: 'Model not served here' },
  { type: 'receipt_summary', ids: ['a'.repeat(64)] },
  { type: 'receipt_request', ids: [] },
  { type: 'receipt_batch', receipts: [] },
];

test('every well-formed protocol message survives parsing unchanged', () => {
  for (const message of VALID_MESSAGES) {
    assert.deepEqual(parseMessage(JSON.stringify(message)), message);
  }
});

test('receipts cross the wire whole, and a batch keeps only the well-formed ones', async () => {
  const [provider, consumer] = await newIdentities(2);
  const receipt = await signedReceipt(provider, consumer);
  const { consumer_signature, ...offer } = receipt;
  for (const message of [
    { type: 'receipt_offer', job_id: 'job1', offer },
    { type: 'receipt_signed', job_id: 'job1', receipt },
    { type: 'receipt_summary', ids: [await receiptId(receipt)] },
    { type: 'receipt_batch', receipts: [receipt] },
  ]) assert.deepEqual(parseMessage(JSON.stringify(message)), message);
  // An offer carries one signature and a receipt two; neither passes for the other.
  assert.equal(parseMessage(JSON.stringify({ type: 'receipt_signed', job_id: 'job1', receipt: offer })), null);
  assert.deepEqual(parseMessage(JSON.stringify({ type: 'receipt_offer', job_id: 'job1', offer: receipt })).offer, offer);
  // A total that is not price times tokens is not a receipt, wherever it turns up.
  const padded = { ...receipt, credits: receipt.credits + 1 };
  assert.equal(parseMessage(JSON.stringify({ type: 'receipt_offer', job_id: 'job1', offer: padded })), null);
  assert.deepEqual(parseMessage(JSON.stringify({ type: 'receipt_batch', receipts: [padded, receipt, null, 'x'] })).receipts, [receipt]);
});

test('payment messages cross the wire whole, and anything that is not exactly an x402 object is refused', () => {
  const address = fill => `0x${fill.repeat(40)}`;
  const hash = fill => `0x${fill.repeat(64)}`;
  const accepted = { scheme: 'exact', network: 'eip155:8453', asset: address('a'), amount: '3150', payTo: address('b'), maxTimeoutSeconds: 120, extra: { name: 'USD Coin', version: '2' } };
  const resource = { url: `sidecar://${'c'.repeat(32)}/credits/63`, description: '63 Sidecar credits' };
  const required = { x402Version: 2, resource, accepts: [accepted] };
  const authorization = { from: address('d'), to: address('b'), value: '3150', validAfter: '0', validBefore: '1795000000', nonce: hash('e') };
  const payload = { x402Version: 2, resource, accepted, payload: { signature: `0x${'f'.repeat(130)}`, authorization } };
  const binding = { address: address('b'), peer_signature: 'c2lnbmF0dXJl', wallet_signature: `0x${'1'.repeat(130)}` };
  const settled = { success: true, transaction: hash('2'), network: 'eip155:8453', payer: address('d') };
  const refused = { success: false, transaction: '', network: 'eip155:8453', errorReason: 'expired' };
  const messages = {
    payment_required: { type: 'payment_required', job_id: 'job1', required, binding },
    payment: { type: 'payment', payload },
    payment_response: { type: 'payment_response', nonce: hash('e'), settlement: settled },
    payment_query: { type: 'payment_query', payer: address('d'), nonce: hash('e') },
  };
  const parsed = message => parseMessage(JSON.stringify(message));
  for (const message of [...Object.values(messages), { ...messages.payment_response, settlement: refused }]) assert.deepEqual(parsed(message), message);
  // What this node does not use is left behind, and what remains is still the standard's object.
  assert.deepEqual(parsed({ ...messages.payment, payload: { ...payload, extensions: { x: 1 }, accepted: { ...accepted, extra: { ...accepted.extra, more: 'x'.repeat(1e5) } } } }), messages.payment);

  const without = (object, key) => Object.fromEntries(Object.entries(object).filter(([name]) => name !== key));
  const rejected = [
    ...Object.keys(messages.payment_required).filter(key => key !== 'type').map(key => without(messages.payment_required, key)),
    ...Object.keys(accepted).map(key => ({ ...messages.payment_required, required: { ...required, accepts: [without(accepted, key)] } })),
    ...Object.keys(authorization).map(key => ({ type: 'payment', payload: { ...payload, payload: { ...payload.payload, authorization: without(authorization, key) } } })),
    ...Object.keys(binding).map(key => ({ ...messages.payment_required, binding: without(binding, key) })),
    { ...messages.payment_required, required: { ...required, x402Version: 1 } },
    { ...messages.payment_required, required: { ...required, accepts: [] } },
    // More ways to pay than a node will weigh are refused whole, never cut to the first few.
    { ...messages.payment_required, required: { ...required, accepts: Array(MAX_PAYMENT_OPTIONS + 1).fill(accepted) } },
    // An amount is a whole number of base units, as text: never a number that floating point could bend, never negative.
    ...[3150, '-1', '1.5', '0x10', '9'.repeat(79)].map(amount => ({ ...messages.payment_required, required: { ...required, accepts: [{ ...accepted, amount }] } })),
    ...['b'.repeat(40), address('g'), `${address('b')}00`].map(payTo => ({ ...messages.payment_required, required: { ...required, accepts: [{ ...accepted, payTo }] } })),
    { type: 'payment', payload: { ...payload, payload: { authorization } } },
    { type: 'payment', payload: { ...payload, payload: { ...payload.payload, signature: 'signed' } } },
    { type: 'payment' },
    // A settlement that succeeded names its transaction, and one that failed its reason.
    { ...messages.payment_response, settlement: { ...settled, transaction: '' } },
    { ...messages.payment_response, settlement: without(refused, 'errorReason') },
    { ...messages.payment_response, settlement: { ...settled, success: 'yes' } },
    { ...messages.payment_response, nonce: 'e' },
    { ...messages.payment_query, payer: 'me' },
    without(messages.payment_query, 'nonce'),
  ];
  for (const message of rejected) assert.equal(parsed(message), null, JSON.stringify(message).slice(0, 200));
});

test('amounts of a token are written and read back exactly, and a price reads as what a million tokens cost', () => {
  assert.deepEqual([fromBaseUnits(50_000, 6), fromBaseUnits(1_000_000, 6), fromBaseUnits(0, 6), fromBaseUnits(1, 6), fromBaseUnits(12, 0)], ['0.05', '1', '0', '0.000001', '12']);
  assert.deepEqual([toBaseUnits('0.05', 6), toBaseUnits(' 1 ', 6), toBaseUnits('0.000001', 6), toBaseUnits('12', 0)], [50_000, 1_000_000, 1, 12]);
  // Not a number, negative, finer than the token's smallest part, or past what a number holds exactly.
  for (const text of ['', 'abc', '-1', '1e3', '.5', '0.0000001', '1,5', '9'.repeat(17)]) assert.equal(toBaseUnits(text, 6), null, text);
  for (let i = 0; i < 1000; i++) {
    const [units, decimals] = [Math.floor(Math.random() * 1e12), Math.floor(Math.random() * 10)];
    assert.equal(toBaseUnits(fromBaseUnits(units, decimals), decimals), units);
  }
  // A tenth of a cent per 1,000 credits is a dollar per million tokens at one credit per token, and three at three.
  assert.deepEqual([perMillionTokens(1000, 6), perMillionTokens(1000, 6, 3), perMillionTokens(50, 6)], ['1', '3', '0.05']);
});

test('malformed or hostile protocol messages are rejected or stripped to safe types', () => {
  const rejected = [
    'not json', 'null', '[]', '42', '{}',
    { type: 'constructor' }, { type: 'toString' }, { type: 'unknown' }, { type: 'hello' },
    { type: 'catalog', models: 'all of them' },
    { ...REQUEST, messages: 'hi' },
    { ...REQUEST, messages: [] },
    { ...REQUEST, messages: [{ role: 'root', content: 'hi' }] },
    { ...REQUEST, messages: [{ role: 'user', content: ['hi'] }] },
    { ...REQUEST, max_tokens: -1 },
    { ...REQUEST, max_tokens: 1.5 },
    ...[undefined, 0, -1, 1.5, '1', 1e300].map(price => ({ ...REQUEST, price })),
    // A request whose nonce could not stand in a receipt would be one no receipt can be made for.
    ...[undefined, '', 7, 'two\nlines', 'x'.repeat(65)].map(nonce => ({ ...REQUEST, nonce })),
    // Lists of receipts or of their ids are refused whole when malformed or over their limit, never cut to fit.
    ...['receipt_summary', 'receipt_request'].flatMap(type => [
      { type }, { type, ids: 'all' }, { type, ids: ['short'] }, { type, ids: Array.from({ length: MAX_RECEIPT_IDS + 1 }, (_, i) => i.toString(16).padStart(64, '0')) },
    ]),
    { type: 'receipt_batch' }, { type: 'receipt_batch', receipts: Array(MAX_RECEIPTS_PER_MESSAGE + 1).fill({}) },
    { type: 'receipt_offer', job_id: 'j' }, { type: 'receipt_offer', job_id: 'j', offer: {} },
    { type: 'receipt_signed', job_id: 'j', receipt: {} },
    // The unsigned vouches this message carried are gone: only receipts say who served whom.
    { type: 'leaderboard', entries: [], my_total_served: 5 },
    { type: 'response', usage: { completion_tokens: 2, prompt_tokens: 1 } },
    { type: 'response', job_id: 'j', error: 7 },
    { type: 'fragment', text: 'no job id' },
    { type: 'fragment', job_id: 'j', text: 7 },
    { type: 'fragment', job_id: 'j', text: '' },
    // Cutting a fragment short would leave the two sides billing different text.
    { type: 'fragment', job_id: 'j', text: 'x'.repeat(MAX_FRAGMENT_LENGTH + 1) },
    { type: 'cancel' },
  ];
  for (const message of rejected) {
    assert.equal(parseMessage(typeof message === 'string' ? message : JSON.stringify(message)), null);
  }

  const catalog = parseMessage(JSON.stringify({
    type: 'catalog',
    models: [null, 'x', { name: 'no id', price: 1 }, { model_id: '"><img src=x>', name: 9, size_bytes: '<b>', parameters: -4, price: 2, extra: 'dropped' },
      // A model nobody could bill for is not listed at all.
      ...[undefined, 0, -3, 2.5, '2', 1e300].map(price => ({ model_id: 'm', name: 'unpriced', price }))],
  }));
  assert.deepEqual(catalog.models, [{ model_id: '"><img src=x>', name: '', size_bytes: 0, price: 2 }]);
  assert.deepEqual(parseMessage(JSON.stringify({ type: 'announce', nickname: 'x'.repeat(99) })).nickname, 'x'.repeat(24));

  // However many addresses a peer passes on, only so many are read, and only whole ones.
  const passedOn = Array.from({ length: 1000 }, (_, i) => ({ peer_id: `p${i}`, address: `a${i}` }));
  assert.deepEqual(parseMessage(JSON.stringify({ type: 'peers', peers: passedOn })).peers, passedOn.slice(0, MAX_EXCHANGED_PEERS));
  const partial = [null, 'x', { peer_id: 'p' }, { address: 'a' }, { peer_id: 'p', address: 7 }, { peer_id: 'p', address: '' }, { peer_id: 'p', address: 'a'.repeat(5000) }];
  assert.deepEqual(parseMessage(JSON.stringify({ type: 'peers', peers: partial })).peers, []);
  assert.equal(parseMessage(JSON.stringify({ type: 'peers', peers: 'everyone' })), null);

  // A reply without a usable count is one nobody is billed for.
  assert.deepEqual(parseMessage(JSON.stringify({ type: 'response', job_id: 'j', usage: { completion_tokens: -3 } })).usage, { completion_tokens: 0, prompt_tokens: 0 });

  assert.equal(chatMessages([{ role: 'user', content: 'x', extra: 1 }])[0].extra, undefined);
});

test('frames are either a hello or a signed envelope, nothing else', () => {
  const hello = { type: 'hello', public_key: 'QUJD', nonce: 'bm9uY2U=' };
  const signed = { type: 'signed', payload: '{"type":"choke"}', seq: 1, signature: 'c2ln' };
  assert.deepEqual(parseFrame(JSON.stringify(hello)), hello);
  assert.deepEqual(parseFrame(JSON.stringify(signed)), signed);
  for (const bad of [
    { type: 'announce' }, { type: 'hello', public_key: 'QUJD' }, { type: 'hello', public_key: 7, nonce: 'n' },
    { ...signed, seq: 0 }, { ...signed, seq: 1.5 }, { ...signed, payload: {} }, { ...signed, signature: '' },
  ]) assert.equal(parseFrame(JSON.stringify(bad)), null);
});

async function connect() {
  const [alice, bob] = await Promise.all([generateKeyPair().then(identityFrom), generateKeyPair().then(identityFrom)]);
  const bobNonce = newNonce();
  const aliceAsSeenByBob = await importPeerKey(alice.publicKey);
  return { alice, bob, bobNonce, aliceAsSeenByBob, sign: createSigner(alice.privateKey, bobNonce) };
}

test('a peer id is bound to its key, and signed frames verify only in order on their own connection', async () => {
  const { alice, bob, bobNonce, aliceAsSeenByBob, sign } = await connect();
  assert.equal(aliceAsSeenByBob.peerId, alice.peerId);
  assert.notEqual(alice.peerId, bob.peerId);
  assert.match(alice.peerId, /^[0-9a-f]{32}$/);

  const verify = createVerifier(aliceAsSeenByBob.key, bobNonce);
  const first = await sign('one');
  const second = await sign('two');
  assert.equal(await verify(first), 'one');
  assert.equal(await verify(first), null, 'replay on the same connection');
  assert.equal(await verify(second), 'two');

  const otherConnection = createVerifier(aliceAsSeenByBob.key, newNonce());
  assert.equal(await otherConnection(first), null, 'replay on another connection');
});

test('tampered or forged frames do not verify', async () => {
  const { bob, bobNonce, aliceAsSeenByBob, sign } = await connect();
  const frame = await sign('{"type":"request"}');
  const fresh = () => createVerifier(aliceAsSeenByBob.key, bobNonce);

  assert.equal(await fresh()({ ...frame, payload: '{"type":"choke"}' }), null);
  assert.equal(await fresh()({ ...frame, seq: frame.seq + 1 }), null);
  assert.equal(await fresh()({ ...frame, signature: 'not base64 !!' }), null);
  const forged = await createSigner(bob.privateKey, bobNonce)('{"type":"request"}');
  assert.equal(await fresh()(forged), null, 'signed by a different key');
  assert.equal(await fresh()(frame), '{"type":"request"}');

  for (const junk of ['', 'AAAA', 'not base64 !!']) assert.equal(await importPeerKey(junk), null);
});
