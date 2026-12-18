// Settings' search box: hides every setting whose label and help text do not hold all the words
// typed (src/shared/ui/settings-search.ts), and every card and section left with none, showing the
// sections that match one above the other, and the section list's entries for those alone. Says so
// when nothing matches. Clearing it (or Escape) puts back the section the owner was on.
import { matchesSearch, searchTerms } from '../../shared/ui/settings-search.ts';
import { getState } from '../../store/store.ts';
import { $ } from '../../components/dom.ts';
import { currentDesign } from '../shell/design.ts';
import { classicGroupFor, showSettingsSection } from './settings-form.ts';

// What the search hides is marked, never `hidden`, which other parts of Settings set for reasons
// of their own (a desktop-only card in a browser): the mark hides it (styles/views/settings.css).
const MISS = 'data-search-miss';
let terms: string[] = [];

export const isSearchingSettings = () => terms.length > 0;

const textOf = (element: Element | null) => element?.textContent ?? '';
// What a row is found by: its label and its help text, not the values in its fields.
const rowText = (row: HTMLElement) => (row.querySelector('.setting-row__text') ? `${textOf(row.querySelector('.setting-row__label'))} ${textOf(row.querySelector('.setting-row__hint'))}` : textOf(row));

const hide = (element: HTMLElement | null, miss: boolean) => element?.toggleAttribute(MISS, miss);

function clearMisses() {
  for (const element of $('view-settings').querySelectorAll<HTMLElement>(`[${MISS}]`)) element.removeAttribute(MISS);
}

// Applies the search to Settings as it is drawn now; views that redraw part of Settings call it again.
export function applySettingsSearch() {
  clearMisses();
  const form = $('view-settings');
  form.dataset.searching = String(isSearchingSettings());
  $('settings-search-empty').hidden = true;
  if (!isSearchingSettings()) return;
  let found = 0;
  const matchedTabs = new Set<string>();
  const classic = currentDesign() !== 'studio';
  for (const section of form.querySelectorAll<HTMLElement>('.settings__section')) {
    const sectionTitle = textOf(section.querySelector('.settings__title'));
    let shown = 0;
    // A card hidden for another reason (a desktop-only card in a browser) stays hidden.
    for (const card of section.querySelectorAll<HTMLElement>('.settings-card')) {
      if (card.hidden) continue;
      const cardTitleMatches = matchesSearch(`${sectionTitle} ${textOf(card.querySelector('.settings-card__title, .settings-card__summary'))}`, terms);
      const rows = [...card.querySelectorAll<HTMLElement>('.setting-row')].filter(row => !row.hidden);
      let rowsShown = 0;
      if (rows.length) {
        for (const row of rows) {
          const miss = !cardTitleMatches && !matchesSearch(rowText(row), terms);
          hide(row, miss);
          if (!miss) rowsShown++;
        }
      } else if (cardTitleMatches || matchesSearch(textOf(card), terms)) rowsShown = 1;
      hide(card, rowsShown === 0);
      if (rowsShown) card.closest('details')?.setAttribute('open', '');
      shown += rowsShown;
    }
    // Every section that holds a match is shown, one above the other.
    section.hidden = shown === 0;
    if (shown > 0) matchedTabs.add(classic ? classicGroupFor(section.dataset.section) : section.dataset.section);
    found += shown;
  }
  for (const tab of $('settings-tabs').querySelectorAll<HTMLElement>('[data-section]')) {
    hide(tab, !matchedTabs.has(tab.dataset.section));
  }
  $('settings-search-empty').hidden = found > 0;
  $('settings-search-empty').textContent = found ? '' : `No setting matches "${terms.join(' ')}".`;
}

function search(query: string) {
  const was = isSearchingSettings();
  terms = searchTerms(query);
  if (!isSearchingSettings()) {
    clearMisses();
    $('view-settings').dataset.searching = 'false';
    $('settings-search-empty').hidden = true;
    // Back to the one section the owner was on.
    if (was) showSettingsSection(getState().settingsSection);
    return;
  }
  applySettingsSearch();
  $('settings-form').scrollTop = 0;
}

// Wires this view's controls; app.ts calls it once, in page order.
export function mountSettingsSearch() {
  const field = $<HTMLInputElement>('settings-search');
  field.addEventListener('input', () => search(field.value));
  field.addEventListener('keydown', e => {
    if (e.key !== 'Escape' || !field.value) return;
    e.stopPropagation();
    field.value = '';
    search('');
  });
}
