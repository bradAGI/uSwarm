// Text the page writes from numbers and names: pure, no DOM, no state.
import { formatCredits, typedCredits, UNITS_PER_CREDIT } from '../shared/economy/money.ts';

export const plural = (count, noun) => `${count} ${noun}${count === 1 ? '' : 's'}`;

// How many of a list's newest entries are shown, of how many are kept ("The newest 50 of 300 events").
export function newestOfText(shown: number, total: number, noun: string): string {
  if (!total) return `No ${noun}s yet`;
  return shown < total ? `The newest ${shown} of ${plural(total, noun)}` : plural(total, noun);
}

export function fmtRelativeTime(timestamp) {
  if (!timestamp) return '—';
  const diffSec = Math.max(0, Math.round((Date.now() - timestamp) / 1000));
  if (diffSec < 60) return 'just now';
  const mins = Math.round(diffSec / 60);
  if (mins < 60) return `${mins}m ago`;
  const hrs = Math.round(mins / 60);
  if (hrs < 48) return `${hrs}h ago`;
  const days = Math.round(hrs / 24);
  return `${days}d ago`;
}
export const peerName = ({ nickname, peer_id }) => (nickname ? `${nickname} (${peer_id.slice(0, 8)})` : peer_id.slice(0, 16));
// Base units as Swarm Points a person reads, with their unit ("1 point", "0.2 points").
export const creditsText = units => `${formatCredits(units)} point${Math.round(units) === UNITS_PER_CREDIT ? '' : 's'}`;
// The base units of credits as typed ("2,000", "0.2" or "1.5k"). Text that is no amount of credits
// is sent as typed, for the node to refuse.
export const creditsTyped = text => typedCredits(text) ?? text;
// A price, `{ input, output }` in base units of credit per million tokens, as credits: what reading and what writing cost.
export const priceText = ({ input, output }) => `${formatCredits(input)} in · ${formatCredits(output)} out`;

const COUNT_UNITS = ['', 'K', 'M', 'B', 'T'];
// A model's parameter count as a model card writes it ("260K", "7.6B"); empty when not known.
export function paramsText(count) {
  if (!(count > 0)) return '';
  const shown = unit => {
    const scaled = count / 10 ** (3 * unit);
    return scaled >= 100 || !unit ? Math.round(scaled) : Number(scaled.toFixed(1));
  };
  let unit = Math.min(COUNT_UNITS.length - 1, Math.floor(Math.log10(count) / 3));
  // A count just under a thousand of one unit rounds to a thousand: it is written in the next.
  if (shown(unit) >= 1000 && unit < COUNT_UNITS.length - 1) unit++;
  return `${shown(unit)}${COUNT_UNITS[unit]}`;
}

const SIZE_UNITS = ['B', 'KB', 'MB', 'GB', 'TB'];
// Empty when the engine did not report a size.
export function fmtSize(bytes) {
  if (!bytes) return '';
  const shown = unit => (bytes / 10 ** (3 * unit)).toFixed(unit ? 1 : 0);
  let unit = Math.min(SIZE_UNITS.length - 1, Math.floor(Math.log10(bytes) / 3));
  // A size just under a thousand of one unit rounds to "1000.0": it is written in the next.
  if (Number(shown(unit)) >= 1000 && unit < SIZE_UNITS.length - 1) unit++;
  return `${shown(unit)} ${SIZE_UNITS[unit]}`;
}
