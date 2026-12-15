// Whether the owner turned off seeding for `model`: its name, repository or source repository is
// in `list` (the `unseeded_models` setting), exactly or in another case.
export function isUnseeded(list, model) {
  if (!list.length || !model) return false;
  const keys = [model.name, model.facts?.repository, model.facts?.converted_from].filter(Boolean);
  const lower = new Set(list.map(v => String(v).toLowerCase()));
  return keys.some(k => list.includes(k) || lower.has(String(k).toLowerCase()));
}
