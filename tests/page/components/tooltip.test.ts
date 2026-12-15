import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';

import { pageModule } from '../../support/page-imports.ts';
const ROOT = join(import.meta.dirname, '../../..');

// components/tooltip.ts: the Tooltip pattern, one bubble the page's controls share.
const { tipAttr, titleAttr, tooltipPlacement, describedBy, nextTooltip, TOOLTIP_ID } = await pageModule('components/tooltip.ts');
const { button } = await pageModule('components/button.ts');
const { tab } = await pageModule('components/tabs.ts');
const { menuItem } = await pageModule('components/context-menu.ts');
const { switchControl, checkbox } = await pageModule('components/switch.ts');
const { sortTip } = await pageModule('components/data-table.ts');

test('a tooltip is given in data-tip, escaped; a title only where there is text', () => {
  assert.equal(tipAttr('"><img src=x onerror=alert(1)>'), ' data-tip="&quot;&gt;&lt;img src=x onerror=alert(1)&gt;"');
  assert.equal(tipAttr(''), '');
  assert.equal(tipAttr(null), '');
  assert.equal(titleAttr(''), '');
  assert.equal(titleAttr(null), '');
  assert.equal(titleAttr(3), ' title="3"');
});

test('the bubble goes under its control, or over it when there is no room below, and never on it', () => {
  const view = { width: 390, height: 844 };
  const bubble = { width: 200, height: 40 };
  const below = tooltipPlacement({ left: 100, top: 100, width: 60, height: 24 }, bubble, view);
  assert.equal(below.side, 'below');
  assert.ok(below.top >= 124, 'starts under the control');
  const above = tooltipPlacement({ left: 100, top: 800, width: 60, height: 24 }, bubble, view);
  assert.equal(above.side, 'above');
  assert.ok(above.top + bubble.height <= 800, 'ends over the control');
});

test('the bubble stays inside the window at every width', () => {
  for (const width of [390, 768, 1440, 2560]) {
    const view = { width, height: 900 };
    const bubble = { width: 280, height: 40 };
    for (const left of [0, width / 2, width - 30]) {
      const place = tooltipPlacement({ left, top: 10, width: 30, height: 24 }, bubble, view);
      assert.ok(place.left >= 8, `${width}: not past the left edge`);
      assert.ok(place.left + bubble.width <= width - 8, `${width}: not past the right edge`);
    }
  }
});

test('the control names the bubble in aria-describedby only while it shows, keeping its other ids', () => {
  assert.equal(describedBy(null, true), TOOLTIP_ID);
  assert.equal(describedBy('hint', true), `hint ${TOOLTIP_ID}`);
  assert.equal(describedBy(`hint ${TOOLTIP_ID}`, true), `hint ${TOOLTIP_ID}`);
  assert.equal(describedBy(`hint ${TOOLTIP_ID}`, false), 'hint');
  assert.equal(describedBy(TOOLTIP_ID, false), '');
});

test('the pointer shows a tooltip after the delay; the keyboard shows it at once', () => {
  const a = { name: 'a' };
  const b = { name: 'b' };
  let state = { shown: null, waiting: null };
  state = nextTooltip(state, { type: 'pointerenter', control: a });
  assert.deepEqual(state, { shown: null, waiting: a }, 'waits before showing');
  state = nextTooltip(state, { type: 'timer', control: b });
  assert.equal(state.shown, null, 'a timer for another control does nothing');
  state = nextTooltip(state, { type: 'timer', control: a });
  assert.deepEqual(state, { shown: a, waiting: null });
  state = nextTooltip({ shown: null, waiting: null }, { type: 'focus', control: b });
  assert.deepEqual(state, { shown: b, waiting: null }, 'focus shows it at once');
});

test('Escape, a press, scrolling, blur and the pointer leaving each hide it', () => {
  const a = { name: 'a' };
  const shown = { shown: a, waiting: null };
  for (const type of ['escape', 'press', 'scroll']) assert.deepEqual(nextTooltip(shown, { type }), { shown: null, waiting: null }, type);
  assert.deepEqual(nextTooltip(shown, { type: 'blur', control: a }), { shown: null, waiting: null });
  assert.deepEqual(nextTooltip(shown, { type: 'pointerleave', control: a }), { shown: null, waiting: null });
  assert.deepEqual(nextTooltip({ shown: null, waiting: a }, { type: 'pointerleave', control: a }), { shown: null, waiting: null }, 'leaving before the delay cancels it');
  assert.deepEqual(nextTooltip(shown, { type: 'blur', control: { name: 'other' } }), shown, 'another control losing focus leaves it');
});

test('every component that draws a control gives it a tooltip', () => {
  assert.match(button({ label: 'Go', tip: 'Goes' }), /data-tip="Goes"/);
  assert.match(tab({ label: 'A', tip: 'Shows A', selected: true }), /role="tab" aria-selected="true" data-tip="Shows A"/);
  assert.match(menuItem({ label: 'Copy', tip: 'Copies it' }), /data-tip="Copies it"/);
  assert.match(switchControl({ label: 'On', tip: 'Turns it on', checked: true }), /<label class="choice" data-tip="Turns it on">/);
  assert.match(checkbox({ label: 'Verified', tip: 'Only verified', checked: false }), /<label data-tip="Only verified"><input type="checkbox">Verified<\/label>/);
  assert.equal(sortTip({ key: 'size' }, { sort: null, descending: false }), 'Sort by this column');
  assert.equal(sortTip({ key: 'size', title: 'Weights on disk' }, { sort: 'size', descending: false }), 'Weights on disk. Reverse the order');
});

// The tags a person presses or ticks: each must carry its tooltip where it is written.
const CONTROL_TAG = /<(button|a|summary)\b[^>]*>|<input\b[^>]*type="(?:checkbox|radio|range)"[^>]*>/g;
const tipped = (tag: string) => /data-tip=|tipAttr\(/.test(tag);

test('every button, link, tab, disclosure and toggle in the page markup has tooltip text', () => {
  const html = readFileSync(join(ROOT, 'src/page/index.html'), 'utf8');
  const missing: string[] = [];
  for (const [tag] of html.matchAll(CONTROL_TAG)) {
    if (tipped(tag)) continue;
    // A box inside a label is described by its label.
    missing.push(tag.slice(0, 120));
  }
  assert.deepEqual(missing, []);
  assert.doesNotMatch(html, /<(?:button|a|summary)\b[^>]*\stitle="/, 'no control uses the browser title');
});

test('every control a view writes by hand has tooltip text', () => {
  const views = join(ROOT, 'src/page/views');
  const files: string[] = [];
  const walk = (dir: string) => {
    for (const name of readdirSync(dir)) {
      const path = join(dir, name);
      if (statSync(path).isDirectory()) walk(path);
      else if (name.endsWith('.ts')) files.push(path);
    }
  };
  walk(views);
  const missing: string[] = [];
  for (const file of files) {
    const source = readFileSync(file, 'utf8');
    for (const [tag] of source.matchAll(CONTROL_TAG)) if (!tipped(tag)) missing.push(`${file.slice(views.length + 1)}: ${tag.slice(0, 100)}`);
    // A control's native title is set nowhere; its tooltip is data-tip.
    for (const [line] of source.matchAll(/^.*\b(?:Btn|btn|button|pill)\.title = .*$/gm)) missing.push(`${file.slice(views.length + 1)}: ${line.trim()}`);
  }
  assert.deepEqual(missing, []);
});
