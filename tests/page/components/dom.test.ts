import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../support/page-imports.ts';

// components/dom.ts: the page's one HTML sink and the attribute helpers.
const { attrs, classes, dataAttrs, setHtml, into, HTML_POLICY_NAME } = await pageModule('components/dom.ts');

test('attrs escapes every value and leaves out false, null and undefined', () => {
  assert.equal(attrs({ id: 'x', disabled: true, title: null, hidden: false, alt: undefined }), ' id="x" disabled');
  assert.doesNotMatch(attrs({ title: '"><img src=x onerror=alert(1)>' }).slice(' title="'.length, -1), /[<>"']/);
  assert.throws(() => attrs({ 'on click': 'x' }), /Not an attribute name/);
});

test('dataAttrs names data- attributes in kebab-case; classes drops the empty ones', () => {
  assert.equal(dataAttrs({ rowAct: 'chat' }), ' data-row-act="chat"');
  assert.equal(classes('btn', false, '', 'btn-sm', null), 'btn btn-sm');
});

test('setHtml and into write through innerHTML, through the uswarm policy where Trusted Types exist', () => {
  assert.equal(HTML_POLICY_NAME, 'uswarm');
  const element = { innerHTML: '' };
  setHtml(element, '<b>a</b>');
  assert.equal(element.innerHTML, '<b>a</b>');
  into(element).html = '<i>b</i>';
  assert.equal(element.innerHTML, '<i>b</i>');
});
