// The light, dark or system theme.
import { storage, THEME_KEY } from '../../store/storage.ts';
import { $ } from '../../components/dom.ts';

const THEMES = { system: 'System', light: 'Light', dark: 'Dark' };

// `system` follows the device; the other two pin the theme through the root's data-theme.
function applyTheme(theme) {
  if (theme === 'system') delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = theme;
  $('theme-name').textContent = `Theme: ${THEMES[theme]}`;
  $('theme-toggle').dataset.theme = theme;
}
const savedTheme = storage.read(THEME_KEY, 'system');

// Wires this view's controls; app.ts calls it once, in page order.
export function mountTheme() {
  $('theme-toggle').addEventListener('click', e => {
    const names = Object.keys(THEMES);
    const next = names[(names.indexOf((e.currentTarget as HTMLElement).dataset.theme) + 1) % names.length];
    storage.write(THEME_KEY, next);
    applyTheme(next);
  });
  applyTheme(Object.hasOwn(THEMES, savedTheme) ? savedTheme : 'system');
}
