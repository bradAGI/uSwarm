// Tabs: https://www.w3.org/WAI/ARIA/apg/patterns/tabs/
// A `role="tablist"` of `role="tab"` buttons, each tied to its `role="tabpanel"` by
// `aria-controls` and `aria-labelledby`. Arrow keys, Home and End move between tabs and select
// the one they reach (automatic activation); only the selected tab is in the Tab order.
// Looks: styles/components/tabs.css.
import { esc } from '../shared/ui/escape-html.ts';
import { attrs, dataAttrs } from './dom.ts';
import { tipAttr } from './tooltip.ts';

// Which tab the arrow keys, Home and End move to from `at`, among `count` (null for another key).
export function nextTabIndex(at: number, count: number, key: string): number | null {
  if (!count) return null;
  return ({ ArrowLeft: at <= 0 ? count - 1 : at - 1, ArrowRight: (at + 1) % count, Home: 0, End: count - 1 })[key] ?? null;
}

// The same for a vertical tab list (`aria-orientation="vertical"`), such as Settings' section
// list: Up and Down move between tabs, as do Home and End.
export function nextVerticalTabIndex(at: number, count: number, key: string): number | null {
  return nextTabIndex(at, count, ({ ArrowUp: 'ArrowLeft', ArrowDown: 'ArrowRight' })[key] ?? key);
}

// A tab button, for tab lists drawn from data.
export const tab = ({ id, label, tip, selected, controls, data }: { id?: string; label: string; tip: string; selected: boolean; controls?: string; data?: Record<string, unknown> }) =>
  `<button type="button" role="tab"${attrs({ id, 'aria-selected': String(selected), 'aria-controls': controls, tabindex: selected ? null : '-1' })}${tipAttr(tip)}${dataAttrs(data)}>${esc(label)}</button>`;

// Wire arrow-key navigation onto a horizontal tab list: `onSelect` gets the tab moved to.
export function wireTablistKeys(list: HTMLElement, onSelect: (tab: HTMLElement) => void) {
  list.addEventListener('keydown', e => {
    const target = e.target as HTMLElement;
    if (!target.matches('[role="tab"]')) return;
    const tabs = [...list.querySelectorAll<HTMLElement>('[role="tab"]:not([hidden])')];
    const next = nextTabIndex(tabs.indexOf(target), tabs.length, e.key);
    if (next === null) return;
    e.preventDefault();
    onSelect(tabs[next]);
    tabs[next].focus();
  });
}

// Wire Up, Down, Home and End onto a vertical tab list: `onSelect` gets the tab moved to.
export function wireVerticalTablistKeys(list: HTMLElement, onSelect: (tab: HTMLElement) => void) {
  list.addEventListener('keydown', e => {
    const target = e.target as HTMLElement;
    if (!target.matches('[role="tab"]') || e.key === 'ArrowLeft' || e.key === 'ArrowRight') return;
    const tabs = [...list.querySelectorAll<HTMLElement>('[role="tab"]:not([hidden])')];
    const next = nextVerticalTabIndex(tabs.indexOf(target), tabs.length, e.key);
    if (next === null) return;
    e.preventDefault();
    onSelect(tabs[next]);
    tabs[next].focus();
  });
}

// Ties each tab of `list` to its panel, as `panelOf(tab)` finds it: ids on both, `aria-controls`
// on the tab, `role="tabpanel"` and `aria-labelledby` on the panel. Tabs with no panel of their
// own (one panel redrawn for each tab) all control that one panel.
export function linkTabs(list: HTMLElement, panelOf: (tab: HTMLElement) => HTMLElement | null) {
  const listId = list.id || 'tabs';
  for (const [index, tabEl] of [...list.querySelectorAll<HTMLElement>('[role="tab"]')].entries()) {
    const panel = panelOf(tabEl);
    if (!panel) continue;
    tabEl.id ||= `${listId}-tab-${index}`;
    panel.id ||= `${listId}-panel-${index}`;
    tabEl.setAttribute('aria-controls', panel.id);
    panel.setAttribute('role', 'tabpanel');
    if (!panel.hasAttribute('aria-labelledby') || tabEl.getAttribute('aria-selected') === 'true') panel.setAttribute('aria-labelledby', tabEl.id);
  }
}

// Marks `selected` as the selected tab of `list` (and every other as not), keeps only it in the
// Tab order, and labels a shared panel by it.
export function selectTab(list: HTMLElement, selected: HTMLElement | null) {
  for (const tabEl of list.querySelectorAll<HTMLElement>('[role="tab"]')) {
    const on = tabEl === selected;
    tabEl.setAttribute('aria-selected', String(on));
    tabEl.tabIndex = on ? 0 : -1;
  }
  const panel = selected?.getAttribute('aria-controls') ? document.getElementById(selected.getAttribute('aria-controls')) : null;
  if (panel && selected.id) panel.setAttribute('aria-labelledby', selected.id);
}

// A tab list drawn from data, its tabs carrying `data-<attribute>`.
export const tabList = (tabs: { key: string; label: string; tip: string }[], selectedKey: string, attribute: string, controls?: string) =>
  tabs.map(item => tab({ label: item.label, tip: item.tip, selected: item.key === selectedKey, controls, data: { [attribute]: item.key } })).join('');
