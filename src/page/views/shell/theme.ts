// The light, dark or system theme.
import { storage, THEME_KEY } from '../../store/storage.ts';
import { $, part } from '../../components/dom.ts';
import { icon } from '../../components/icon.ts';
import type { IconName } from '../../components/icon.ts';
import { currentDesign, onDesignChange } from './design.ts';

const THEMES = { system: 'System', light: 'Light', dark: 'Dark' };
// Studio's round theme button at the foot of its rail shows the theme's own icon.
const THEME_ICONS: Record<string, IconName> = { system: 'monitor', light: 'sun', dark: 'moon' };

// `system` follows the device; the other two pin the theme through the root's data-theme.
function applyTheme(theme) {
  if (theme === 'system') delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = theme;
  $('theme-name').textContent = `Theme: ${THEMES[theme]}`;
  $('theme-toggle').dataset.theme = theme;
  const rail = $('rail-theme');
  rail.dataset.theme = theme;
  rail.setAttribute('aria-label', `Theme: ${THEMES[theme]}`);
  rail.dataset.tip = `Theme: ${THEMES[theme]}. Switch between light, dark and the system’s theme`;
  part('rail-theme').html = icon(THEME_ICONS[theme]);
}

// The rail's theme button is Studio's alone: hidden, so out of reach, in Classic.
const showRailTheme = () => { $('rail-theme').hidden = currentDesign() !== 'studio'; };
const savedTheme = storage.read(THEME_KEY, 'system');

// Wires this view's controls; app.ts calls it once, in page order.
export function mountTheme() {
  const advance = (e: Event) => {
    const names = Object.keys(THEMES);
    const next = names[(names.indexOf((e.currentTarget as HTMLElement).dataset.theme) + 1) % names.length];
    storage.write(THEME_KEY, next);
    applyTheme(next);
  };
  $('theme-toggle').addEventListener('click', advance);
  $('rail-theme').addEventListener('click', advance);
  onDesignChange(showRailTheme);
  showRailTheme();
  applyTheme(Object.hasOwn(THEMES, savedTheme) ? savedTheme : 'system');
}
