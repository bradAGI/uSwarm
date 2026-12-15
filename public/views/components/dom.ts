// Finding elements, and drawing a part of the page only when what it shows has changed.
export const $ = <T extends HTMLElement = HTMLElement>(id: string): T => document.getElementById(id) as T;

// The node pushes its state often, and most pushes leave most of the page as it was. A part
// is rebuilt only when what it shows has changed: rebuilding it anyway would replace the
// element under the pointer in the middle of a click.
export const drawnParts = new Map<string, string>();
export const part = (id: string) => ({
  set html(value: string) {
    if (drawnParts.get(id) === value) return;
    drawnParts.set(id, value);
    $(id).innerHTML = value;
  },
});
