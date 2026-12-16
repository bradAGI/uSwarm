// Sizes computed from data (a progress bar's fill, a segment of a piece map) are drawn as
// `data-fill` (a width in percent) and `data-left` (an offset in percent) and set here through the
// CSSOM, which the page's Content Security Policy allows, instead of as `style` attributes, which
// it refuses. One observer applies them to whatever any view draws, before the browser paints.

// A percentage the page may set, as written in the attribute: a number from 0 to 100.
export function percentValue(raw: string | undefined): string | null {
  if (raw === undefined || !/^\d{1,3}(\.\d+)?$/.test(raw)) return null;
  const value = Number(raw);
  return value <= 100 ? `${value}%` : null;
}

export function applyComputedStyles(root: ParentNode) {
  const elements = [...root.querySelectorAll<HTMLElement>('[data-fill], [data-left]')];
  if (root instanceof HTMLElement && root.matches('[data-fill], [data-left]')) elements.push(root);
  for (const element of elements) {
    const width = percentValue(element.dataset.fill);
    const left = percentValue(element.dataset.left);
    if (width !== null) element.style.setProperty('width', width);
    if (left !== null) element.style.setProperty('left', left);
  }
}

// Applies them to the page now, and to every part drawn or changed from now on.
export function watchComputedStyles(root: HTMLElement = document.body) {
  applyComputedStyles(root);
  new MutationObserver(records => {
    for (const record of records) {
      if (record.type === 'attributes') applyComputedStyles(record.target as HTMLElement);
      else for (const node of record.addedNodes) if (node instanceof HTMLElement) applyComputedStyles(node);
    }
  }).observe(root, { childList: true, subtree: true, attributes: true, attributeFilter: ['data-fill', 'data-left'] });
}
