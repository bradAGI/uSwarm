import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../support/page-imports.ts';

// components/dom.ts: the page's one HTML sink and the attribute helpers.
const { attrs, classes, dataAttrs, setHtml, into, part, drawnParts, HTML_POLICY_NAME } = await pageModule('components/dom.ts');

test('attrs escapes every value and leaves out false, null and undefined', () => {
  assert.equal(attrs({ id: 'x', disabled: true, title: null, hidden: false, alt: undefined }), ' id="x" disabled');
  assert.equal(attrs({ title: '"><img src=x onerror=alert(1)>' }), ' title="&quot;&gt;&lt;img src=x onerror=alert(1)&gt;"');
  assert.throws(() => attrs({ 'on click': 'x' }), /Not an attribute name/);
});

test('dataAttrs names data- attributes in kebab-case; classes drops the empty ones', () => {
  assert.equal(dataAttrs({ rowAct: 'chat' }), ' data-row-act="chat"');
  assert.equal(classes('btn', false, '', 'btn-sm', null), 'btn btn-sm');
});

test('without Trusted Types, setHtml and into write the markup as it is', () => {
  assert.equal(HTML_POLICY_NAME, 'uswarm');
  const element = { innerHTML: '' };
  setHtml(element, '<b>a</b>');
  assert.equal(element.innerHTML, '<b>a</b>');
  into(element).html = '<i>b</i>';
  assert.equal(element.innerHTML, '<i>b</i>');
});

// The page's CSP requires Trusted Types, so in a browser every write must pass the one `uswarm`
// policy: a stand-in records the policy made and wraps what it lets through, as the browser's does.
test('with Trusted Types, one policy named uswarm is made and every write goes through it', async () => {
  const made = [];
  const passed = [];
  (globalThis as any).trustedTypes = {
    createPolicy(name, rules) {
      made.push(name);
      return { createHTML: html => { passed.push(html); return { trusted: rules.createHTML(html) }; } };
    },
  };
  try {
    const fresh = await import(`${new URL('../../../src/page/components/dom.ts', import.meta.url).href}?trusted-types`);
    const element = { innerHTML: null };
    fresh.setHtml(element, '<b>a</b>');
    assert.deepEqual(element.innerHTML, { trusted: '<b>a</b>' });
    fresh.into(element).html = '<i>b</i>';
    assert.deepEqual([made, passed], [['uswarm'], ['<b>a</b>', '<i>b</i>']]);
  } finally {
    delete (globalThis as any).trustedTypes;
  }
});

test('a part is written again only when what it shows has changed', () => {
  const element = { innerHTML: '', writes: 0 };
  const counted = new Proxy(element, { set(target, key, value) { if (key === 'innerHTML') target.writes++; target[key] = value; return true; } });
  (globalThis as any).document = { getElementById: id => (id === 'peers' ? counted : null) };
  try {
    part('peers').html = '<li>a</li>';
    part('peers').html = '<li>a</li>';
    assert.equal(element.writes, 1, 'the same markup is not written again');
    part('peers').html = '<li>b</li>';
    assert.deepEqual([element.writes, element.innerHTML], [2, '<li>b</li>']);
    // Forgetting what was drawn makes the next write happen even with the same markup.
    drawnParts.delete('peers');
    part('peers').html = '<li>b</li>';
    assert.equal(element.writes, 3);
  } finally {
    delete (globalThis as any).document;
  }
});
