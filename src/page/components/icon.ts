// Icon: the page's one set of line icons, drawn as inline SVG on a 16-pixel grid with a 1.4-pixel
// stroke in the text's own color. An icon is decoration (`aria-hidden="true"`): the control it
// sits in is named by its text or `aria-label`, never by the icon
// (https://www.w3.org/WAI/WCAG22/Understanding/non-text-content). No emoji or text glyph stands in
// for an icon anywhere on the page. Looks: styles/components/icon.css.
import { attrs, classes, setHtml } from './dom.ts';

// Each icon's paths, in a 16x16 box.
export const ICONS = {
  chat: '<path d="M2.5 3.5h11v7.5h-6l-3 2.5v-2.5h-2z"/>',
  library: '<rect x="2.5" y="2.5" width="11" height="11" rx="1"/><path d="M5 6h6M5 9.5h6"/>',
  device: '<path d="M3 10.5v2h10v-2M8 2.5v7M5.5 6.5L8 9l2.5-2.5"/>',
  network: '<circle cx="8" cy="8" r="5.5"/><path d="M2.5 8h11M8 2.5a8 8 0 0 1 0 11M8 2.5a8 8 0 0 0 0 11"/>',
  search: '<circle cx="7" cy="7" r="4.5"/><path d="M10.5 10.5l3 3"/>',
  swarms: '<circle cx="8" cy="3.8" r="1.8"/><circle cx="3.8" cy="11.8" r="1.8"/><circle cx="12.2" cy="11.8" r="1.8"/><path d="M7.1 5.4L4.7 10.2M8.9 5.4l2.4 4.8M5.6 11.8h4.8"/>',
  pool: '<rect x="2" y="3.5" width="4.5" height="9" rx="1"/><rect x="9.5" y="3.5" width="4.5" height="9" rx="1"/><path d="M6.5 8h3"/>',
  peers: '<circle cx="5.5" cy="5.5" r="2.2"/><circle cx="11" cy="6.5" r="1.8"/><path d="M2 13a3.5 3.5 0 0 1 7 0M9 13a2.7 2.7 0 0 1 5 0"/>',
  activity: '<path d="M2 9.5h2.5l2-5 3 7 2-3.5H14"/>',
  settings: '<circle cx="8" cy="8" r="2.2"/><path d="M8 2v2M8 12v2M2 8h2M12 8h2M3.8 3.8l1.4 1.4M10.8 10.8l1.4 1.4M12.2 3.8l-1.4 1.4M5.2 10.8l-1.4 1.4"/>',
  play: '<path d="M5 3.5v9l7-4.5z"/>',
  stop: '<rect x="4" y="4" width="8" height="8" rx="1"/>',
  pause: '<path d="M5.5 3.5v9M10.5 3.5v9"/>',
  download: '<path d="M8 2.5v8M4.5 7L8 10.5 11.5 7M3 13.5h10"/>',
  upload: '<path d="M8 13V5M4.5 8.5L8 5l3.5 3.5M3 2.5h10"/>',
  plus: '<path d="M8 3v10M3 8h10"/>',
  close: '<path d="M4 4l8 8M12 4l-8 8"/>',
  check: '<path d="M3.5 8.5l3 3 6-7"/>',
  theme: '<circle cx="8" cy="8" r="5.5"/><path d="M8 2.5v11a5.5 5.5 0 0 0 0-11z"/>',
  sun: '<circle cx="8" cy="8" r="2.8"/><path d="M8 1.5v1.6M8 12.9v1.6M1.5 8h1.6M12.9 8h1.6M3.4 3.4l1.1 1.1M11.5 11.5l1.1 1.1M12.6 3.4l-1.1 1.1M4.5 11.5l-1.1 1.1"/>',
  moon: '<path d="M13 9.6A5.5 5.5 0 1 1 6.4 3a4.4 4.4 0 0 0 6.6 6.6z"/>',
  monitor: '<rect x="2" y="3" width="12" height="8.5" rx="1"/><path d="M6 14h4M8 11.5V14"/>',
  cog: '<circle cx="8" cy="8" r="2"/><path d="M8 1.6l1.2 1.6 2-.4.4 2 1.6 1.2-1 1.8 1 1.8-1.6 1.2-.4 2-2-.4L8 14.4l-1.2-1.6-2 .4-.4-2-1.6-1.2 1-1.8-1-1.8 1.6-1.2.4-2 2 .4z"/>',
  lock: '<rect x="3.5" y="7" width="9" height="6.5" rx="1"/><path d="M5.5 7V5a2.5 2.5 0 0 1 5 0v2"/>',
  shield: '<path d="M8 1.5l5.5 2.2v4.5c0 3.2-2.3 5.4-5.5 6.3-3.2-.9-5.5-3.1-5.5-6.3V3.7z"/>',
  gear: '<circle cx="8" cy="8" r="2"/><path d="M8 1.8v1.7M8 12.5v1.7M1.8 8h1.7M12.5 8h1.7M3.6 3.6l1.2 1.2M11.2 11.2l1.2 1.2M12.4 3.6l-1.2 1.2M4.8 11.2l-1.2 1.2"/>',
  sliders: '<path d="M3 4.5h10M3 11.5h10"/><circle cx="6" cy="4.5" r="1.6"/><circle cx="10.5" cy="11.5" r="1.6"/>',
  menu: '<path d="M2.5 4h11M2.5 8h11M2.5 12h11"/>',
  chevronDown: '<path d="M4 6l4 4 4-4"/>',
  chevronUp: '<path d="M4 10l4-4 4 4"/>',
  chevronRight: '<path d="M6 4l4 4-4 4"/>',
  chevronLeft: '<path d="M10 4L6 8l4 4"/>',
  arrowRight: '<path d="M3 8h10M9 4l4 4-4 4"/>',
  arrowLeft: '<path d="M13 8H3M7 4L3 8l4 4"/>',
  arrowUp: '<path d="M8 13V3M4 7l4-4 4 4"/>',
  arrowDown: '<path d="M8 3v10M4 9l4 4 4-4"/>',
  external: '<path d="M9 2.5h4.5V7M13.5 2.5L7.5 8.5M11.5 9.5v4h-9v-9h4"/>',
  refresh: '<path d="M13 8a5 5 0 1 1-1.5-3.5M13 2.5v3h-3"/>',
  copy: '<rect x="5.5" y="5.5" width="8" height="8" rx="1"/><path d="M10.5 5.5v-3h-8v8h3"/>',
  edit: '<path d="M10.5 2.5l3 3-8 8h-3v-3z"/>',
  trash: '<path d="M2.5 4.5h11M6 4.5V3h4v1.5M4 4.5l.7 9h6.6l.7-9"/>',
  link: '<path d="M7 9l2-2M6 5.5l1-1a2.8 2.8 0 0 1 4 4l-1 1M10 10.5l-1 1a2.8 2.8 0 0 1-4-4l1-1"/>',
  info: '<circle cx="8" cy="8" r="5.5"/><path d="M8 7.5v3.5M8 5v.5"/>',
  help: '<circle cx="8" cy="8" r="5.5"/><path d="M6.3 6.3a1.8 1.8 0 1 1 2.4 1.7c-.5.2-.7.6-.7 1.1v.4M8 11.3v.2"/>',
  alert: '<path d="M8 2l6 11H2z"/><path d="M8 6.5v3M8 11.3v.2"/>',
  filter: '<path d="M2.5 3.5h11l-4.3 5v4l-2.4 1v-5z"/>',
  sort: '<path d="M5 3v10M2.5 10.5L5 13l2.5-2.5M11 13V3M8.5 5.5L11 3l2.5 2.5"/>',
  key: '<circle cx="5.5" cy="10.5" r="2.5"/><path d="M7.3 8.7L13 3M11 5l1.5 1.5"/>',
  folder: '<path d="M2 4.5v8h12v-6.5H7.5L6 4.5z"/>',
  cpu: '<rect x="4" y="4" width="8" height="8" rx="1"/><path d="M6 1.5v2.5M10 1.5v2.5M6 12v2.5M10 12v2.5M1.5 6h2.5M1.5 10h2.5M12 6h2.5M12 10h2.5"/>',
  plug: '<path d="M6 2v3M10 2v3M4.5 5h7v3a3.5 3.5 0 0 1-7 0zM8 11.5V14"/>',
  pin: '<path d="M6 2.5h4M7 2.5v4L4.5 9h7L9 6.5v-4M8 9v4.5"/>',
  paperclip: '<path d="M12.5 7.5l-4.8 4.8a3 3 0 0 1-4.2-4.2l5-5a2 2 0 0 1 2.8 2.8l-5 5a1 1 0 0 1-1.4-1.4L9.5 4.9"/>',
  offline: '<path d="M2 2l12 12M5.2 7.8a4.5 4.5 0 0 1 5.6 0M3 5.6A7.6 7.6 0 0 1 6 4.2M13 5.6a7.6 7.6 0 0 0-2.4-1.3M7 10.3a1.8 1.8 0 0 1 2 0"/>',
} as const;

export type IconName = keyof typeof ICONS;

export const isIconName = (name: string): name is IconName => Object.hasOwn(ICONS, name);

// An icon's markup: an inline SVG, hidden from assistive technology.
export function icon(name: IconName, { className }: { className?: string } = {}) {
  return `<svg${attrs({ class: classes('icon', className), viewBox: '0 0 16 16', fill: 'none', stroke: 'currentColor', 'stroke-width': '1.4', 'stroke-linecap': 'round', 'stroke-linejoin': 'round', 'aria-hidden': 'true', focusable: 'false' })}>${ICONS[name]}</svg>`;
}

// Draws the icon each `[data-icon]` placeholder of the static page names (`<span data-icon="play">`)
// inside it, once, so index.html and the views share the one set.
export function hydrateIcons(root: ParentNode = document) {
  for (const holder of root.querySelectorAll<HTMLElement>('[data-icon]')) {
    const name = holder.dataset.icon;
    if (!isIconName(name) || holder.dataset.iconDrawn) continue;
    holder.dataset.iconDrawn = '1';
    setHtml(holder, icon(name));
  }
}
