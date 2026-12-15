// Which columns of the Models list a viewer sees, from the layout their browser stored. A layout
// records the columns it knew of (`known`) beside the ones it shows, so that a column added in a
// later version shows by default (where it is a default column) while one the viewer hid stays
// hidden. Pure, so the rule can be held to every layout.

// `saved` is the stored layout (`{ columns, known }`, or anything else when none was stored),
// `all` every column's key in its order, `defaults` the keys shown by default. A layout stored
// before layouts recorded `known` is taken to know the columns it shows and those not shown by
// default: a default column missing from it is one it could not have known of, or was hidden
// before the viewer's choices were kept for good, and either way it is shown once more.
export function restoredColumns(saved, all, defaults) {
  if (!Array.isArray(saved?.columns)) return { columns: [...defaults], known: [...all] };
  const known = Array.isArray(saved.known) ? saved.known : [...saved.columns, ...all.filter(key => !defaults.includes(key))];
  const kept = saved.columns.filter(key => all.includes(key));
  const added = defaults.filter(key => !known.includes(key) && !kept.includes(key));
  return { columns: [...kept, ...added], known: [...all] };
}
