// The environment variables µSwarm reads, all named USWARM_<NAME>. For one release a variable
// still spelled with the earlier name's prefix is read where its USWARM_ spelling is not set, with
// one warning per variable; the USWARM_ spelling always wins.
import { log } from '../core/logger.ts';

type Env = Record<string, string | undefined>;

const PREFIX = 'USWARM_';
// Migration only: the prefix of the earlier name, read as a deprecated fallback until the next release.
const EARLIER_PREFIX = 'SIDECAR_';

const warned = new Set<string>();

function warnOnce(name: string) {
  if (warned.has(name)) return;
  warned.add(name);
  log.warn(`[env] ${EARLIER_PREFIX}${name} is deprecated and stops working in the next release: rename it ${PREFIX}${name}`);
}

// The full name of the variable `name` (`envName('PORT')` is `USWARM_PORT`).
export const envName = (name: string) => PREFIX + name;

// The value of USWARM_<name>, else of its deprecated spelling, else undefined.
export function envOf(name: string, env: Env = process.env): string | undefined {
  const value = env[PREFIX + name];
  if (value !== undefined) return value;
  const earlier = env[EARLIER_PREFIX + name];
  if (earlier !== undefined) warnOnce(name);
  return earlier;
}

// Removes both spellings of USWARM_<name> from `env`, as for a secret that must not reach a child.
export function deleteEnv(name: string, env: Env) {
  delete env[PREFIX + name];
  delete env[EARLIER_PREFIX + name];
}

// A copy of `env` in which every variable of the deprecated spelling is given its USWARM_ name
// where that is not set, for the children (the GPU Pool's workers) that read only the new names.
export function withCurrentNames(env: Env): Env {
  const out = { ...env };
  for (const [key, value] of Object.entries(env)) {
    if (!key.startsWith(EARLIER_PREFIX) || value === undefined) continue;
    const name = key.slice(EARLIER_PREFIX.length);
    delete out[key];
    if (out[PREFIX + name] === undefined) out[PREFIX + name] = value;
    warnOnce(name);
  }
  return out;
}
