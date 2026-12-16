// The page's design: Classic, a compact torrent-client layout, or Studio, roomier with each
// view's details on the right. A design changes styles only, never views: it is the root's
// `data-design` (none for Classic), which the stylesheets under styles/design/ read. Kept per
// browser, like the theme, and never sent to the node; boot.ts applies it before the first paint.
import { storage, DESIGN_KEY } from '../../store/storage.ts';
import { selectInput } from '../../components/form-field.ts';
import { $, part } from '../../components/dom.ts';

export const DESIGNS = ['classic', 'studio'] as const;
export type Design = typeof DESIGNS[number];
const DESIGN_NAMES: Record<Design, string> = { classic: 'Classic', studio: 'Studio' };

// A stored value as a design: anything that is not one is Classic.
export const designOf = (value: unknown): Design => (DESIGNS as readonly unknown[]).includes(value) ? value as Design : 'classic';

const listeners = new Set<(design: Design) => void>();

// Calls `listener` with the new design each time it changes; returns what stops it.
export function onDesignChange(listener: (design: Design) => void) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export const currentDesign = (): Design => designOf(document.documentElement.dataset.design);

// Shows `design` at once, keeps it for the next visit, and tells whoever listens.
export function applyDesign(value: unknown) {
  const design = designOf(value);
  if (design === 'classic') delete document.documentElement.dataset.design;
  else document.documentElement.dataset.design = design;
  storage.write(DESIGN_KEY, design);
  const select = $('design-select') as HTMLSelectElement | null;
  if (select && select.value !== design) select.value = design;
  for (const listener of listeners) listener(design);
}

// Draws the Design row's select in Settings › General and wires it; app.ts calls it once.
export function mountDesign() {
  const design = designOf(storage.read(DESIGN_KEY, 'classic', 'classic'));
  part('design-control').html = selectInput({
    id: 'design-select',
    describedBy: 'design-select-hint',
    options: DESIGNS.map(name => ({ value: name, label: DESIGN_NAMES[name], selected: name === design })),
  });
  $('design-select').addEventListener('change', e => applyDesign((e.target as HTMLSelectElement).value));
  // boot.ts showed the stored design already; this only puts a bad stored value right.
  if (currentDesign() !== design) applyDesign(design);
}
