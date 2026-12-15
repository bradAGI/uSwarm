// A seeded generator of hostile input for the fuzz tests: random JSON-like values of every type,
// and mutations of valid ones. The same seed gives the same values, so a failure reproduces with
// SIDECAR_FUZZ_SEED set to the seed it reports; SIDECAR_FUZZ_RUNS runs each target longer.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const DEFAULT_SEED = 0x5eed;
const DEFAULT_RUNS = 300;
export const FUZZ_SEED = Number(process.env.SIDECAR_FUZZ_SEED ?? DEFAULT_SEED);
export const FUZZ_RUNS = Number(process.env.SIDECAR_FUZZ_RUNS ?? DEFAULT_RUNS);

// Far above what any input here takes to read, and far below what a catastrophic regular
// expression or an unbounded loop would take.
const ITERATION_BUDGET_MS = 2000;
// Keys that reach an object's prototype when assigned rather than defined.
export const POLLUTION_KEYS = ['__proto__', 'constructor', 'prototype'];
const MAX_KEYS = 6;
const MAX_ITEMS = 5;
const MAX_DEPTH = 4;
// Nesting deep enough to overflow anything that walks JSON recursively.
const DEEP_NESTING = [40, 2_000, 20_000];
const MUTATIONS_PER_INPUT = 4;
const MAX_PATH_DEPTH = 12;
// Strings are made around these lengths, give or take one, besides the limits of the code under test.
const LENGTHS = [0, 1, 24, 32, 40, 64, 88, 128, 256, 1024];

// sfc32: small, fast, and the same everywhere for a given seed.
export function randomSource(seed) {
  let [a, b, c, d] = [0x9e3779b9, 0x243f6a88, 0xb7e15162, seed >>> 0];
  const next = () => {
    const t = (((a + b) | 0) + d) | 0;
    d = (d + 1) | 0;
    a = b ^ (b >>> 9);
    b = (c + (c << 3)) | 0;
    c = (c << 21) | (c >>> 11);
    c = (c + t) | 0;
    return (t >>> 0) / 2 ** 32;
  };
  for (let i = 0; i < 16; i++) next();
  const rng = {
    next,
    int: n => Math.floor(next() * n),
    chance: p => next() < p,
    pick: list => list[rng.int(list.length)],
  };
  return rng;
}

// Each target gets a stream of its own, so adding a target never changes what another is fed.
const seedFor = name => [...name].reduce((hash, c) => Math.imul(hash ^ c.charCodeAt(0), 0x01000193) >>> 0, FUZZ_SEED >>> 0);

// Runs the code under test, `run`, and fails when it takes longer than its budget. Only the code
// under test is timed, not the making of its input.
async function timed(run) {
  const started = performance.now();
  const result = await run();
  const took = performance.now() - started;
  assert.ok(took < ITERATION_BUDGET_MS, `the code under test took ${Math.round(took)} ms`);
  return result;
}

// Runs `check(rng, timed)` `runs` times on the target's own stream; `check` passes each call of
// the code under test through `timed`. A failure says how to reproduce it.
export async function fuzz(name, check, runs = FUZZ_RUNS) {
  const rng = randomSource(seedFor(name));
  for (let i = 0; i < runs; i++) {
    try {
      await check(rng, timed);
    } catch (e) {
      e.message = `${e.message}\n  fuzz target "${name}", iteration ${i}: reproduce with SIDECAR_FUZZ_SEED=${FUZZ_SEED}`;
      throw e;
    }
  }
}

// Words the code under test reads or compares: its property names and quoted strings, so that
// random objects hit the fields and values it looks for, whatever they are called today.
export function vocabularyOf(...files) {
  const words = new Set();
  for (const file of files) {
    const source = readFileSync(new URL(file, import.meta.url), 'utf8');
    for (const [, word] of source.matchAll(/\.([a-z_][a-zA-Z0-9_]*)\b/g)) words.add(word);
    for (const [, word] of source.matchAll(/'([^'\\\n]{1,40})'/g)) words.add(word);
  }
  return [...words];
}

// Numeric exports named MAX_*: the limits a module promises to keep.
export const limitsOf = (...modules) =>
  [...new Set(modules.flatMap(module => Object.entries(module).filter(([name, v]) => name.startsWith('MAX_') && Number.isSafeInteger(v)).map(([, v]) => v as number)))];

const hex = (rng, length) => Array.from({ length }, () => '0123456789abcdef'[rng.int(16)]).join('');
const BASE64 = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
const base64 = (rng, length) => Array.from({ length }, () => BASE64[rng.int(64)]).join('');
const ODD_CHARACTERS = ['\u0000', '\n', '\r', '\t', '"', '\\', '\uD800', '\uDC00', '\u{1F642}', '‮', '﻿', 'ß', '。', '%', '<', '/', ':', '@', '='];
const NUMERIC_TEXTS = ['NaN', 'Infinity', '-Infinity', '-0', '1e999', '0x10', '1.5', ' 1 ', '-1', '00', '9'.repeat(79), '1_000'];
const NUMBERS = [0, -0, 1, -1, 0.5, -0.5, 2, 3, 2 ** 31 - 1, 2 ** 31, 2 ** 32, 2 ** 40, 2 ** 40 + 1, Number.MAX_SAFE_INTEGER, Number.MAX_SAFE_INTEGER + 2, -Number.MAX_SAFE_INTEGER, 1e21, 1e300, -1e300, Number.MIN_VALUE, Number.EPSILON];
// Not JSON: only for targets that are called directly rather than read off the wire.
const NON_JSON = [NaN, Infinity, -Infinity, undefined];

// Generates values from `vocabulary` and the lengths in `limits`. With `json: false` it also
// produces numbers and undefined that JSON cannot carry.
export function values(rng, { vocabulary, limits = [], json = true }) {
  const lengths = [...LENGTHS, ...limits.flatMap(limit => [limit - 1, limit, limit + 1])].filter(n => n >= 0);
  // Long strings only now and then, so that a run stays quick.
  const length = () => (rng.chance(0.9) ? rng.pick(LENGTHS) : rng.pick(lengths));
  const sized = (piece, n) => piece.repeat(Math.ceil(n / Math.max(1, piece.length))).slice(0, n);

  const string = () => {
    switch (rng.int(9)) {
      case 0: return rng.pick(vocabulary);
      case 1: return hex(rng, rng.pick([32, 40, 64, rng.int(70)]));
      case 2: return base64(rng, rng.pick([86, 87, 88, rng.int(100)])) + rng.pick(['', '=', '==']);
      case 3: return rng.pick(NUMERIC_TEXTS);
      case 4: return rng.pick(POLLUTION_KEYS);
      case 5: return sized(rng.pick([...ODD_CHARACTERS, 'x', 'ab']), length());
      case 6: return `0x${hex(rng, rng.pick([40, 64, 130, rng.int(140)]))}`;
      case 7: return rng.pick(vocabulary) + rng.pick(ODD_CHARACTERS) + rng.pick(vocabulary);
      default: return sized(rng.pick(vocabulary), length());
    }
  };
  const number = () => (rng.chance(0.5) ? rng.pick(NUMBERS) : rng.chance(0.5) ? rng.pick(lengths) : rng.int(2000) - 1000);

  const deep = (inner = rng.pick([1, 'x', null, {}])) => {
    let value = inner;
    const arrays = rng.chance(0.5);
    for (let i = rng.pick(DEEP_NESTING); i > 0; i--) value = arrays ? [value] : { [rng.pick(vocabulary)]: value };
    return value;
  };

  const value = (depth = 0) => {
    const roll = rng.int(depth >= MAX_DEPTH ? 5 : 8);
    switch (roll) {
      case 0: return null;
      case 1: return rng.chance(0.5);
      case 2: return json || rng.chance(0.7) ? number() : rng.pick(NON_JSON);
      case 3: case 4: return string();
      case 5: return Array.from({ length: rng.int(MAX_ITEMS) }, () => value(depth + 1));
      case 6: return object(depth + 1);
      default: return rng.chance(0.05) ? deep() : object(depth + 1);
    }
  };

  const object = depth => {
    const result = {};
    for (let i = rng.int(MAX_KEYS); i > 0; i--) define(result, rng.chance(0.1) ? rng.pick(POLLUTION_KEYS) : rng.pick(vocabulary), value(depth));
    return result;
  };

  return { value, string, object: () => object(0), deep };
}

// An own property even for `__proto__`, as JSON.parse makes one.
export const define = (object, key, value) =>
  Object.defineProperty(object, key, { value, enumerable: true, writable: true, configurable: true });

const clone = value => (value === undefined ? undefined : JSON.parse(JSON.stringify(value)));

// Every place in `value` that a mutation can change, as paths of keys, down to a depth that
// keeps the list short when the value nests deeply.
function pathsOf(value) {
  const paths = [[]];
  const stack = [[value, []]];
  while (stack.length) {
    const [node, path] = stack.pop();
    if (node === null || typeof node !== 'object' || path.length >= MAX_PATH_DEPTH) continue;
    for (const key of Object.keys(node)) {
      const at = [...path, key];
      paths.push(at);
      stack.push([node[key], at]);
    }
  }
  return paths;
}

// A copy of the JSON value `valid` with a few random changes: a field replaced by any value,
// removed, added, retyped, nudged across a boundary, or a list grown past a limit.
export function mutate(rng, valid, generate, limits = []) {
  const root = { value: clone(valid) };
  for (let n = 1 + rng.int(MUTATIONS_PER_INPUT); n > 0; n--) {
    const path = ['value', ...rng.pick(pathsOf(root.value))];
    const key = path.at(-1);
    const parent = path.slice(0, -1).reduce((node, k) => node[k], root);
    const current = parent[key];
    switch (rng.int(10)) {
      case 0: define(parent, key, generate.value()); break;
      case 1:
        if (Array.isArray(parent)) parent.splice(Number(key), 1);
        else delete parent[key];
        break;
      case 2:
        if (current !== null && typeof current === 'object' && !Array.isArray(current)) define(current, rng.chance(0.3) ? rng.pick(POLLUTION_KEYS) : generate.string(), generate.value());
        break;
      case 3:
        if (Array.isArray(current) && current.length) {
          const size = rng.chance(0.5) && limits.length ? rng.pick(limits) + rng.int(3) - 1 : current.length * 2;
          define(parent, key, Array.from({ length: Math.max(0, size) }, (_, i) => current[i % current.length]));
        }
        break;
      case 4:
        if (typeof current === 'number') define(parent, key, rng.pick([current + 1, current - 1, -current, current * 2 ** 20, current + 0.5, String(current)]));
        break;
      case 5:
        if (typeof current === 'string') {
          define(parent, key, rng.pick([
            '', current.slice(0, rng.int(current.length + 1)), current + rng.pick(ODD_CHARACTERS), current.toUpperCase(),
            current.repeat(2), Number(current), current.slice(1),
          ]));
        }
        break;
      case 6: define(parent, key, rng.pick([[current], { [generate.string()]: current }, null, true])); break;
      case 7: define(parent, key, generate.string()); break;
      case 8: define(parent, key, generate.deep(current)); break;
      default:
        if (Array.isArray(current) && current.length > 1) define(parent, key, [...current].reverse());
    }
  }
  return root.value;
}

// The text of a valid message with a few characters cut, changed or added: what a truncated or
// corrupted frame looks like.
export function garble(rng, text) {
  let result = text;
  for (let n = 1 + rng.int(3); n > 0; n--) {
    const at = rng.int(result.length + 1);
    switch (rng.int(4)) {
      case 0: result = result.slice(0, at); break;
      case 1: result = result.slice(0, at) + result.slice(at + 1 + rng.int(8)); break;
      case 2: result = result.slice(0, at) + rng.pick([...ODD_CHARACTERS, '{', '}', '[', ']', ',', '"', '1', 'e', '-']) + result.slice(at); break;
      default: result = result.slice(0, at) + result.slice(at, at + 1 + rng.int(16)) + result.slice(at);
    }
  }
  return result;
}

// A field no version of any schema has, defined on one object somewhere in `value`: whatever
// reads `value` must leave it behind.
export const CANARY = 'fuzz_canary_field';
export function plant(rng, value) {
  const objects = pathsOf(value).map(path => path.reduce((node, key) => node[key], value))
    .filter(node => node !== null && typeof node === 'object' && !Array.isArray(node));
  if (objects.length) define(rng.pick(objects), CANARY, rng.int(10));
  return value;
}

// Holds when no object in `value` has a prototype other than a plain object's or an array's, and
// no key names a prototype or is the canary, except below a key in `opaque` (data passed on unread).
export function assertPlain(value, opaque = []) {
  const stack = [value];
  while (stack.length) {
    const node = stack.pop();
    if (node === null || typeof node !== 'object') continue;
    assert.ok([Object.prototype, Array.prototype].includes(Object.getPrototypeOf(node)), 'an object with a foreign prototype came out');
    for (const key of Object.keys(node)) {
      assert.ok(![...POLLUTION_KEYS, CANARY].includes(key), `the key ${key} came out`);
      if (!opaque.includes(key)) stack.push(node[key]);
    }
  }
}

// JSON text for any value the generator makes. JSON.stringify recurses, and the deepest values
// here would overflow it before the code under test ever saw them.
export function toJson(value) {
  const text = [];
  const stack = [value];
  while (stack.length) {
    const item = stack.pop();
    if (item instanceof Literal) text.push(item.text);
    else if (item === null || typeof item !== 'object') text.push(JSON.stringify(item) ?? 'null');
    else if (Array.isArray(item)) {
      const parts = [...item].flatMap((element, i) => (i ? [COMMA, element] : [element]));
      stack.push(new Literal(']'), ...parts.reverse(), new Literal('['));
    } else {
      const parts = Object.entries(item).filter(([, v]) => v !== undefined)
        .flatMap(([key, v], i) => [...(i ? [COMMA] : []), new Literal(`${JSON.stringify(key)}:`), v]);
      stack.push(new Literal('}'), ...parts.reverse(), new Literal('{'));
    }
  }
  return text.join('');
}

class Literal {
  declare text: string;
  constructor(text) {
    this.text = text;
  }
}
const COMMA = new Literal(',');

// The global prototypes, as they are before any input is read; compare with `assertUntouched`.
const PROTOTYPES = [Object.prototype, Array.prototype, Function.prototype, String.prototype];
export const prototypeKeys = () => PROTOTYPES.map(prototype => Reflect.ownKeys(prototype).map(String).sort());
export const assertUntouched = before => assert.deepEqual(prototypeKeys(), before, 'a global prototype was changed');
