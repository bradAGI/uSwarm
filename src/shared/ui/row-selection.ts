// Choosing several rows of a list, as file managers do: a click chooses one row, a Ctrl or Cmd click
// adds or takes away one, and a Shift click chooses every row from the last one clicked to this one.

export interface RowSelection {
  keys: string[];
  // The row a Shift click counts from: the last one clicked without Shift.
  anchor: string | null;
}

// The selection after a click on the row `key` of the rows shown in `order`. `toggle` is a Ctrl or
// Cmd click (or a click on the row's checkbox), `range` a Shift click.
export function clickedSelection(current: RowSelection, order: string[], key: string, { toggle = false, range = false } = {}): RowSelection {
  const anchor = current.anchor && order.includes(current.anchor) ? current.anchor : null;
  if (range && anchor) {
    const [from, to] = [order.indexOf(anchor), order.indexOf(key)].sort((a, b) => a - b);
    const span = order.slice(from, to + 1);
    const keys = toggle ? [...new Set([...current.keys, ...span])] : span;
    return { keys: order.filter(k => keys.includes(k)), anchor };
  }
  if (toggle) {
    const keys = current.keys.includes(key) ? current.keys.filter(k => k !== key) : [...current.keys, key];
    return { keys: order.filter(k => keys.includes(k)), anchor: key };
  }
  return { keys: [key], anchor: key };
}

// The selection kept to the rows still shown.
export const shownSelection = (current: RowSelection, order: string[]): RowSelection => ({
  keys: current.keys.filter(k => order.includes(k)),
  anchor: current.anchor && order.includes(current.anchor) ? current.anchor : null,
});
