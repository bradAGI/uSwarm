// How much memory a peer gives to models, and which loaded models make way for a new one.

// Decimal, as sizes are shown everywhere else in the app.
const BYTES_PER_GB = 1e9;

// A running model needs more than its file: the context, its cache and engine buffers.
const LOAD_OVERHEAD = 1.2;

// Share of the device's memory given to models when the owner has set no figure.
const AUTOMATIC_SHARE = 0.5;

// Browsers that do not report device memory are assumed to have this much.
const UNREPORTED_DEVICE_GB = 4;

export const memoryNeeded = sizeBytes => Math.ceil((sizeBytes || 0) * LOAD_OVERHEAD);

// `configuredGb` is the owner's figure, 0 meaning automatic; `deviceGb` is what the browser reports, if anything.
export const memoryBudget = ({ configuredGb, deviceGb }) =>
  Math.floor((configuredGb > 0 ? configuredGb : (deviceGb || UNREPORTED_DEVICE_GB) * AUTOMATIC_SHARE) * BYTES_PER_GB);

export const memoryInUse = loaded => loaded.reduce((sum, m) => sum + memoryNeeded(m.size_bytes), 0);

export const freeMemory = (budget, loaded) => Math.max(0, budget - memoryInUse(loaded));

// The loaded models to unload so that `needed` bytes fit in `budget`: the least
// recently used evictable ones, and no more of them than it takes. Null when
// the model cannot fit even then. `loaded` holds { model_id, size_bytes, lastUsed, evictable }.
export function evictionPlan(needed, budget, loaded) {
  let free = budget - memoryInUse(loaded);
  const plan = [];
  const candidates = loaded.filter(m => m.evictable).sort((a, b) => a.lastUsed - b.lastUsed);
  for (const m of candidates) {
    if (free >= needed) break;
    free += memoryNeeded(m.size_bytes);
    plan.push(m.model_id);
  }
  return free >= needed ? plan : null;
}

// Peers that already run the model come first, then those that give us priority,
// then those with the most memory to spare. `providers` holds { warm, choked, freeBytes }.
export const rankProviders = providers => [...providers].sort((a, b) =>
  (b.warm - a.warm) || (a.choked - b.choked) || (b.freeBytes - a.freeBytes));
