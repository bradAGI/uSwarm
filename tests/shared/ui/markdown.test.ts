import { test } from 'node:test';
import assert from 'node:assert/strict';

import { markdownBlocks } from '../../../src/shared/ui/markdown.ts';
import { generator } from '../../support/receipt-fixtures.ts';

const render = text => markdownBlocks(text).join('');
const link = (href, label) => `<a href="${href}" target="_blank" rel="noopener noreferrer">${label}</a>`;
const code = (language, body) => `<div class="md-code"><div class="md-code-head"><span>${language}</span><button type="button" class="md-copy">Copy</button></div><pre><code>${body}</code></pre></div>`;

// Every tag the renderer may write, in the exact form it writes it. Anything else in its output is a hole.
const PLAIN_TAGS = 'p|h[1-6]|strong|em|del|code|pre|ul|ol|li|blockquote|table|thead|tbody|tr|th|td|span|div|a|button';
const OPENING = [
  new RegExp(`^<(?:${PLAIN_TAGS.replace('|div|a|button', '')})>$`),
  /^<ol start="\d{1,9}">$/,
  /^<t[hd] class="md-(?:right|center)">$/,
  /^<div class="md-(?:code|code-head|table)">$/,
  /^<button type="button" class="md-copy">$/,
  /^<a href="[^"<>\s]+" target="_blank" rel="noopener noreferrer">$/,
];
const CLOSING = new RegExp(`^</(${PLAIN_TAGS})>$`);
const VOID = /^<(?:br|hr)>$/;
const ENTITIES = { '&amp;': '&', '&lt;': '<', '&gt;': '>', '&quot;': '"', '&#39;': "'" };

// Fails unless `html` is well-formed markup made only of the tags above, with every other
// character escaped and every link an http or https address.
function assertSafe(html, source) {
  const about = `rendering ${JSON.stringify(source)} gave ${html}`;
  const open = [];
  for (const [tag] of html.matchAll(/<[^>]*>/g)) {
    if (VOID.test(tag)) continue;
    const closing = CLOSING.exec(tag);
    if (closing) {
      assert.equal(open.pop(), closing[1], about);
      continue;
    }
    assert.ok(OPENING.some(pattern => pattern.test(tag)), `unexpected tag ${tag}: ${about}`);
    open.push(/^<([a-z0-9]+)/.exec(tag)[1]);
    const href = /href="([^"]*)"/.exec(tag)?.[1].replace(/&(?:amp|lt|gt|quot|#39);/g, entity => ENTITIES[entity]);
    if (href !== undefined) assert.match(new URL(href).protocol, /^https?:$/, about);
  }
  assert.deepEqual(open, [], about);
  const text = html.replace(/<[^>]*>/g, '').replace(/&(?:amp|lt|gt|quot|#39);/g, '');
  assert.doesNotMatch(text, /[&<>"']/, about);
}

const CASES = [
  ['plain words', '<p>plain words</p>'],
  ['one\ntwo\n\nthree', '<p>one<br>two</p><p>three</p>'],
  ['# Title\n###### Small ##\n#hashtag', '<h1>Title</h1><h6>Small</h6><p>#hashtag</p>'],
  ['**bold** *italic* __bold__ _italic_ ~~gone~~', '<p><strong>bold</strong> <em>italic</em> <strong>bold</strong> <em>italic</em> <del>gone</del></p>'],
  ['***both*** and *a **b** c*', '<p><strong><em>both</em></strong> and <em>a <strong>b</strong> c</em></p>'],
  ['snake_case_name 2 * 3 * 4 **open', '<p>snake_case_name 2 * 3 * 4 **open</p>'],
  ['use `a < b` and ``tick ` inside`` and `open', '<p>use <code>a &lt; b</code> and <code>tick ` inside</code> and `open</p>'],
  ['\\*not italic\\* \\<b>', '<p>*not italic* &lt;b&gt;</p>'],
  ['```js\nconst a = "<b>";\n\n  indented\n```\nafter', `${code('js', 'const a = &quot;&lt;b&gt;&quot;;\n\n  indented')}<p>after</p>`],
  ['~~~\n``` not a fence\n~~~', code('', '``` not a fence')],
  ['```python\nstill streaming', code('python', 'still streaming')],
  ['- one\n- two\n  - nested\n  - again\n- three', '<ul><li>one</li><li>two<ul><li>nested</li><li>again</li></ul></li><li>three</li></ul>'],
  ['1. first\n2. second\n   more of it\n\n   own paragraph\n3. third', '<ol><li>first</li><li>second<br>more of it<p>own paragraph</p></li><li>third</li></ol>'],
  ['3) three\n4) four', '<ol start="3"><li>three</li><li>four</li></ol>'],
  ['1. step\n  - detail\n2. next', '<ol><li>step<ul><li>detail</li></ul></li><li>next</li></ol>'],
  ['- item\n\n  ```\n  code\n  ```\n- last', `<ul><li>item${code('', 'code')}</li><li>last</li></ul>`],
  ['- one\n\nafter the list', '<ul><li>one</li></ul><p>after the list</p>'],
  ['In\n2024. it rained\n- but this is a list', '<p>In<br>2024. it rained</p><ul><li>but this is a list</li></ul>'],
  ['- ', '<ul><li></li></ul>'],
  ['*', '<p>*</p>'],
  ['> quoted **text**\n> - item\n>\n> > deeper\n\nout', '<blockquote><p>quoted <strong>text</strong></p><ul><li>item</li></ul><blockquote><p>deeper</p></blockquote></blockquote><p>out</p>'],
  ['above\n\n---\n* * *\nbelow', '<p>above</p><hr><hr><p>below</p>'],
  ['| Name | Count |\n|:-----|------:|\n| a\\|b | 1 |\n| **c** |\n\nend', '<div class="md-table"><table><thead><tr><th>Name</th><th class="md-right">Count</th></tr></thead><tbody><tr><td>a|b</td><td class="md-right">1</td></tr><tr><td><strong>c</strong></td><td class="md-right"></td></tr></tbody></table></div><p>end</p>'],
  ['a | b\n:-: | -\n1 | 2', '<div class="md-table"><table><thead><tr><th class="md-center">a</th><th>b</th></tr></thead><tbody><tr><td class="md-center">1</td><td>2</td></tr></tbody></table></div>'],
  ['| just | a row |', '<p>| just | a row |</p>'],
  ['[site](https://example.com/a?b=1&c=2 "title") and [paren](http://example.com/a_(b))', `<p>${link('https://example.com/a?b=1&amp;c=2', 'site')} and ${link('http://example.com/a_(b)', 'paren')}</p>`],
  ['[**bold** label](https://example.com)', `<p>${link('https://example.com/', '<strong>bold</strong> label')}</p>`],
  ['see https://example.com/path. Or (https://example.com/x) or <https://example.com>', `<p>see ${link('https://example.com/path', 'https://example.com/path')}. Or (${link('https://example.com/x', 'https://example.com/x')}) or ${link('https://example.com/', 'https://example.com')}</p>`],
  ['![alt](https://example.com/pixel.png)', `<p>!${link('https://example.com/pixel.png', 'alt')}</p>`],
  ['windows\r\nlines\rtoo', '<p>windows<br>lines<br>too</p>'],
  ['', ''],
];

// What a reply might try in order to run code or leave the page. None of it may become markup.
const HOSTILE = [
  '<script>alert(1)</script>',
  '<img src=x onerror=alert(1)>',
  '<a href="javascript:alert(1)" onclick="alert(1)">x</a>',
  '[click](javascript:alert(1))',
  '[click](JaVaScRiPt:alert(1))',
  '[click](java\tscript:alert(1))',
  '[click](data:text/html,<script>alert(1)</script>)',
  '[click](vbscript:msgbox(1))',
  '[click](file:///etc/passwd)',
  '[click](//example.com/protocol-relative)',
  '[click](/relative "onmouseover=alert(1)")',
  '[x](https://example.com/"onmouseover="alert(1))',
  '[x](https://example.com/ "t" onclick=alert(1))',
  '[<img src=x onerror=alert(1)>](https://example.com)',
  '<javascript:alert(1)>',
  '<https://example.com/"onmouseover="alert(1)>',
  'https://example.com/"><script>alert(1)</script>',
  "https://example.com/'onmouseover='alert(1)",
  '```"><script>alert(1)</script>\n</code></pre><script>alert(1)</script>\n```',
  '```js" onclick="alert(1)\ncode\n```',
  '| <script>alert(1)</script> | b |\n|---|---|\n| <img src=x onerror=alert(1)> | `</td><script>` |',
  '# <svg onload=alert(1)>',
  '> <iframe src="javascript:alert(1)"></iframe>',
  '- <style>*{display:none}</style>',
  '1. <form action="https://example.com"><input name=q></form>',
  '&lt;script&gt; &#x3C;script&#x3E; &amp;',
  '`<script>alert(1)</script>`',
  '**<b onmouseover=alert(1)>bold</b>**',
  '<!-- comment --> <![CDATA[ x ]]> <?php echo 1 ?>',
  '\u0000<script>‮',
];

test('Markdown renders to the expected elements', () => {
  for (const [source, html] of CASES) assert.equal(render(source), html, JSON.stringify(source));
});

test('one element is returned per top-level block, so a page can redraw them one at a time', () => {
  const parts = markdownBlocks('# Title\n\ntext\n\n- a\n- b\n\n```\ncode\n```\n\n> quote\n\n---\n\n| a |\n|---|\n| 1 |');
  assert.deepEqual(parts.map(html => /^<([a-z0-9]+)/.exec(html)[1]), ['h1', 'p', 'ul', 'div', 'blockquote', 'hr', 'div']);
  for (const html of parts) assertSafe(html, html);
});

test('a reply cannot add markup, script or a link that is not http or https', () => {
  for (const source of HOSTILE) {
    const html = render(source);
    assertSafe(html, source);
    assert.doesNotMatch(html, /<a [^>]*href="(?!https?:\/\/)/, source);
  }
  // The hostile text is still shown, as text.
  assert.equal(render('<script>alert(1)</script>'), '<p>&lt;script&gt;alert(1)&lt;/script&gt;</p>');
  assert.equal(render('[click](javascript:alert(1))'), '<p>[click](javascript:alert(1))</p>');
});

test('every prefix of a reply renders safely, as it does while the reply is still arriving', () => {
  for (const source of [...CASES.map(([text]) => text), ...HOSTILE]) {
    for (let length = 0; length <= source.length; length++) assertSafe(render(source.slice(0, length)), source.slice(0, length));
  }
});

test('an unfinished code block or list keeps its shape as more of it arrives', () => {
  const growing = 'Intro\n\n```js\nlet a = 1;\nlet b = 2;';
  for (let length = 'Intro\n\n```'.length; length <= growing.length; length++) {
    const parts = markdownBlocks(growing.slice(0, length));
    assert.deepEqual([parts.length, parts[0], parts[1].startsWith('<div class="md-code">')], [2, '<p>Intro</p>', true], growing.slice(0, length));
  }
  const listed = '- one\n- two\n  - three';
  for (let length = 1; length <= listed.length; length++) {
    const parts = markdownBlocks(listed.slice(0, length));
    assert.deepEqual([parts.length, parts[0].startsWith('<ul>')], [1, true], listed.slice(0, length));
  }
});

test('random text renders safely and never throws', () => {
  const random = generator(7);
  const pieces = ['*', '**', '_', '~~', '`', '```', '\n', '\n\n', ' ', '  ', '- ', '1. ', '> ', '# ', '|', '---', '[', ']', '(', ')', '<', '>', '"', "'", '&', '\\',
    'javascript:', 'data:', 'https://example.com', 'http://', '<script>', 'onerror=', 'word', 'x', '\t', '\r', '\u0000', '\u{1F600}', 'é'];
  for (let run = 0; run < 3000; run++) {
    const source = Array.from({ length: Math.floor(random() * 40) }, () => pieces[Math.floor(random() * pieces.length)]).join('');
    assertSafe(render(source), source);
  }
});

test('deeply nested and very long hostile text is rendered in bounded time and depth', () => {
  const size = 20_000;
  // How deep the tags of `html` nest at most.
  const depthOf = (html: string) => {
    let depth = 0;
    let deepest = 0;
    for (const [, closing, tag] of html.matchAll(/<(\/?)([a-z][a-z0-9]*)\b[^>]*>/g)) {
      if (['br', 'hr', 'img', 'input'].includes(tag)) continue;
      depth += closing ? -1 : 1;
      deepest = Math.max(deepest, depth);
    }
    return deepest;
  };
  for (const source of ['>'.repeat(size), '- '.repeat(size), '*a '.repeat(size), '['.repeat(size), '`'.repeat(size) + 'a', '**a__b'.repeat(size), `${'*a'.repeat(size)}${'*'.repeat(size)}`, '|'.repeat(size), `${'  '.repeat(200)}- deep`, `${'> '.repeat(size)}x`, `${'**'.repeat(size)}x${'**'.repeat(size)}`]) {
    const started = performance.now();
    const html = render(source);
    const took = performance.now() - started;
    assertSafe(html, source.slice(0, 40));
    // Rendering stops nesting at six levels of quotes, lists and emphasis; a few wrapping tags
    // (a list item's paragraph, a code block's frame) sit around them.
    assert.ok(depthOf(html) <= 12, `${JSON.stringify(source.slice(0, 20))}: tags nest ${depthOf(html)} deep`);
    // Linear work on 20,000 characters takes milliseconds; quadratic work would take seconds.
    assert.ok(took < 1500, `${JSON.stringify(source.slice(0, 20))}: rendered in ${Math.round(took)} ms`);
  }
});
