// The light, dark or system theme. A theme change cross-fades in, the old look fading out as the
// new one fades in (styles/base.css), through the browser's view transitions: one the owner picks,
// and the device's own while the theme is `system`. That is why `system` too is pinned on the
// root's data-theme, to the device's theme of the moment: a style that followed the device by
// itself would change before a transition could catch the old look.
import { storage, THEME_KEY } from '../../store/storage.ts';
import { $, part } from '../../components/dom.ts';
import { icon } from '../../components/icon.ts';
import type { IconName } from '../../components/icon.ts';
import { currentDesign, onDesignChange } from './design.ts';

const THEMES = { system: 'System', light: 'Light', dark: 'Dark' };
// Studio's round theme button at the foot of its rail shows the theme's own icon.
const THEME_ICONS: Record<string, IconName> = { system: 'monitor', light: 'sun', dark: 'moon' };

const deviceDark = matchMedia('(prefers-color-scheme: dark)');
let chosenTheme = 'system';
const themeListeners: Array<() => void> = [];

// The theme chosen (`system`, `light` or `dark`), its name and its icon, for another control that shows it.
export const currentTheme = () => chosenTheme;
export const themeName = (theme: string) => THEMES[theme];
export const themeIcon = (theme: string) => THEME_ICONS[theme];
// Called after every change of the theme shown, so another control can follow it.
export const onThemeChange = (listener: () => void) => { themeListeners.push(listener); };

// The theme the root shows: the one chosen, or for `system` the device's.
export const shownTheme = (theme: string, deviceIsDark: boolean) => (theme === 'system' ? (deviceIsDark ? 'dark' : 'light') : theme);

function applyTheme(theme) {
  chosenTheme = theme;
  document.documentElement.dataset.theme = shownTheme(theme, deviceDark.matches);
  $('theme-name').textContent = `Theme: ${THEMES[theme]}`;
  $('theme-toggle').dataset.theme = theme;
  const rail = $('rail-theme');
  rail.dataset.theme = theme;
  rail.setAttribute('aria-label', `Theme: ${THEMES[theme]}`);
  rail.dataset.tip = `Theme: ${THEMES[theme]}. Switch between light, dark and the system’s theme`;
  part('rail-theme').html = icon(THEME_ICONS[theme]);
  const sb = $('statusbar-theme');
  if (sb) {
    sb.dataset.theme = theme;
    sb.setAttribute('aria-label', `Theme: ${THEMES[theme]}`);
    sb.dataset.tip = `Theme: ${THEMES[theme]}. Switch between light, dark and the system’s theme`;
    part('statusbar-theme').html = icon(THEME_ICONS[theme]);
  }
  for (const listener of themeListeners) listener();
}

interface ThemeChanger {
  startViewTransition?: (update: () => void) => unknown;
  lessMotion: boolean;
}

// Applies a theme through a view transition where the browser has one and motion is welcome, and
// at once otherwise.
export function themeChange(apply: () => void, { startViewTransition, lessMotion }: ThemeChanger) {
  if (lessMotion || typeof startViewTransition !== 'function') apply();
  else startViewTransition(apply);
}

const lessMotion = matchMedia('(prefers-reduced-motion: reduce)');

// The rail's theme button is Studio's alone: hidden, so out of reach, in Classic.
const showRailTheme = () => { $('rail-theme').hidden = currentDesign() !== 'studio'; };
const savedTheme = storage.read(THEME_KEY, 'system');

// Saves and shows `theme` (`system`, `light` or `dark`), with the cross-fade.
function chooseTheme(theme: string) {
  if (!Object.hasOwn(THEMES, theme)) return;
  storage.write(THEME_KEY, theme);
  themeChange(() => applyTheme(theme), {
    startViewTransition: document.startViewTransition?.bind(document),
    lessMotion: lessMotion.matches,
  });
}

// Moves to the next theme, system to light to dark and round again: what every theme button does.
export function advanceTheme() {
  const names = Object.keys(THEMES);
  chooseTheme(names[(names.indexOf(chosenTheme) + 1) % names.length]);
}

// Wires this view's controls; app.ts calls it once, in page order.
export function mountTheme() {
  const advance = () => advanceTheme();
  $('theme-toggle').addEventListener('click', advance);
  // The device switched between light and dark: the page follows it, with the same cross-fade.
  deviceDark.addEventListener('change', () => {
    if (chosenTheme === 'system') themeChange(() => applyTheme('system'), { startViewTransition: document.startViewTransition?.bind(document), lessMotion: lessMotion.matches });
  });
  $('rail-theme').addEventListener('click', advance);
  $('statusbar-theme')?.addEventListener('click', advance);
  onDesignChange(showRailTheme);
  showRailTheme();
  applyTheme(Object.hasOwn(THEMES, savedTheme) ? savedTheme : 'system');
}
