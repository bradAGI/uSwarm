// The docs hold together: every page in docs/ is numbered in reading order, the index lists each
// once in that order, and no link in any Markdown file points at a file or heading that is not there.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { dirname, join, normalize, relative } from 'node:path';

import { ROOT } from '../support/helpers.ts';

const PAGES = readdirSync(join(ROOT, 'docs')).filter(name => name.endsWith('.md') && name !== 'README.md').sort();

test('every page in docs/ is numbered, from 01 with no gap or repeat, and kebab-case', () => {
  for (const name of PAGES) assert.match(name, /^\d{2}-[a-z0-9]+(-[a-z0-9]+)*\.md$/, name);
  assert.deepEqual(PAGES.map(name => Number(name.slice(0, 2))), PAGES.map((_, i) => i + 1));
});

test('the docs index lists every page once, in order', () => {
  const index = readFileSync(join(ROOT, 'docs/README.md'), 'utf8');
  // The numbered rows of its tables: `| 08 | [Network](08-network.md) | ...`.
  const listed = [...index.matchAll(/^\| (\d{2}) \| \[[^\]]+\]\((\d{2}-[a-z0-9-]+\.md)\)/gm)].map(([, number, name]) => {
    assert.equal(name.slice(0, 2), number, `${name} sits in the row numbered ${number}`);
    return name;
  });
  assert.deepEqual(listed, PAGES, 'every page, once, in number order');
});

// GitHub's anchor for a heading: lower case, punctuation dropped, spaces as hyphens, repeats numbered.
function anchorsOf(file) {
  const seen = new Map();
  for (const [, heading] of readFileSync(file, 'utf8').replace(/```[\s\S]*?```/g, '').matchAll(/^#{1,6}\s+(.+)$/gm)) {
    const slug = heading.trim().toLowerCase().replace(/<[^>]+>/g, '').replace(/[^\p{L}\p{N}\s_-]/gu, '').replace(/\s/g, '-');
    seen.set(slug, (seen.get(slug) ?? -1) + 1);
  }
  return new Set([...seen].flatMap(([slug, repeats]) => [slug, ...Array.from({ length: repeats }, (_, i) => `${slug}-${i + 1}`)]));
}

test('every link in the repository\'s Markdown points at a file and heading that exist', () => {
  const files = execFileSync('git', ['ls-files', '--cached', '--others', '--exclude-standard', '*.md'], { cwd: ROOT, encoding: 'utf8' })
    .trim().split('\n').filter(file => !file.startsWith('tests/') && existsSync(join(ROOT, file)));
  assert.ok(files.length > 25, `${files.length} Markdown files found`);
  const broken = [];
  for (const file of files) {
    const text = readFileSync(join(ROOT, file), 'utf8').replace(/```[\s\S]*?```/g, '');
    for (const [, inline, html] of text.matchAll(/\]\(([^)\s]+)\)|href="([^"]+)"/g)) {
      const target = inline ?? html;
      if (/^(https?:|mailto:|data:)/.test(target)) continue;
      const [path, anchor] = target.split('#');
      const goal = path ? normalize(join(ROOT, dirname(file), decodeURIComponent(path))) : join(ROOT, file);
      if (path && !existsSync(goal)) broken.push(`${file}: ${target} (no such file)`);
      else if (anchor && goal.endsWith('.md') && !anchorsOf(goal).has(anchor)) broken.push(`${file}: ${target} (no heading ${relative(ROOT, goal)}#${anchor})`);
    }
  }
  assert.deepEqual(broken, []);
});

// The footer every page ends with, so that the docs read as one path from the first page to the last.
test('every page ends with links to the page before it, the contents, the glossary and the page after it', () => {
  const titleOf = name => readFileSync(join(ROOT, 'docs', name), 'utf8').match(/^# (.+)$/m)[1].trim();
  const glossary = PAGES.find(name => name.endsWith('-glossary.md'));
  const wrong = PAGES.filter((name, i) => {
    const links = [
      i > 0 && `← [${titleOf(PAGES[i - 1])}](${PAGES[i - 1]})`,
      '[Contents](README.md)',
      name !== glossary && `[Glossary](${glossary})`,
      i < PAGES.length - 1 && `[${titleOf(PAGES[i + 1])}](${PAGES[i + 1]}) →`,
    ].filter(Boolean).join(' · ');
    const lines = readFileSync(join(ROOT, 'docs', name), 'utf8').trimEnd().split(/\r?\n/);
    return lines.at(-1) !== links || lines.at(-3) !== '---';
  });
  assert.deepEqual(wrong, []);
});

// AGENTS.md keeps the operators' guide short enough to be read whole: under 1,200 words, its footer aside.
test('docs/14-operators.md stays under 1,200 words', () => {
  const page = readFileSync(join(ROOT, 'docs/14-operators.md'), 'utf8').split('<!-- page-nav')[0];
  const words = page.split(/\s+/).filter(Boolean).length;
  assert.ok(words < 1200, `${words} words`);
});
