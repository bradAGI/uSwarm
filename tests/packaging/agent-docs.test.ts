// AGENTS.md is the one guide for coding agents; CLAUDE.md and GEMINI.md only load it, the same
// way, so every agent gets the same guidance. These checks keep the three in step and keep
// AGENTS.md true to the repository: the files it names exist, and its commands are real.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

import { ROOT } from '../support/helpers.ts';

const read = file => readFileSync(join(ROOT, file), 'utf8').replace(/\r\n/g, '\n');
const AGENTS = read('AGENTS.md');
// Paths in other repositories that the notes cite on purpose (llama.cpp, radiance).
const ELSEWHERE = new Set(['src/llama-arch.cpp', 'src/abi/rad_format.h']);
// Files a command makes and git ignores, which a fresh checkout does not have.
const GENERATED = new Set(['docs/api-reference.html']);

test('CLAUDE.md and GEMINI.md say the same thing, each in its own name, and load AGENTS.md', () => {
  const claude = read('CLAUDE.md');
  const gemini = read('GEMINI.md');
  const neutral = (text, file, tool) => text.replaceAll(file, 'FILE').replaceAll(tool, 'TOOL');
  assert.equal(neutral(gemini, 'GEMINI.md', 'Gemini CLI'), neutral(claude, 'CLAUDE.md', 'Claude Code'));
  for (const [file, text] of [['CLAUDE.md', claude], ['GEMINI.md', gemini]]) {
    assert.match(text, /^@\.\/AGENTS\.md$/m, `${file} imports AGENTS.md`);
    assert.ok(text.split('\n').length < 15, `${file} holds no guidance of its own`);
  }
});

test('AGENTS.md has every part an agent needs', () => {
  for (const heading of ['Commands', 'Keep everything in step with the code, in the same change', 'Structure and naming', 'Before you call a change done', 'Codebase notes']) {
    assert.match(AGENTS, new RegExp(`^## ${heading}$`, 'm'), heading);
  }
});

test('every file AGENTS.md, CLAUDE.md and GEMINI.md name exists', () => {
  const missing = [];
  for (const file of ['AGENTS.md', 'CLAUDE.md', 'GEMINI.md']) {
    for (const [, path] of read(file).matchAll(/`((?:src|tests|docs|scripts|workers|build|skills|\.github)\/[^`\s]+?)`/g)) {
      const clean = path.replace(/[),.:;]+$/, '').replace(/\/$/, '');
      // A pattern (`<domain>`, `{a,b}`, `*`) names no single file.
      if (/[<{*]/.test(clean) || ELSEWHERE.has(clean) || GENERATED.has(clean)) continue;
      if (!existsSync(join(ROOT, clean))) missing.push(`${file}: ${clean}`);
    }
  }
  assert.deepEqual(missing, []);
});

test('every npm command AGENTS.md gives is a script in package.json', () => {
  const { scripts } = JSON.parse(read('package.json'));
  const named = [...AGENTS.matchAll(/`npm (?:run )?([a-z][\w:-]*)/g)].map(match => match[1]).filter(name => !['ci', 'install', 'install-scripts', 'link'].includes(name));
  assert.ok(named.length >= 8, `AGENTS.md names ${named.length} npm commands`);
  assert.deepEqual([...new Set(named)].filter(name => !Object.hasOwn(scripts, name)), []);
});
