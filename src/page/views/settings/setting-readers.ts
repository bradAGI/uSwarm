// How a setting typed in a field is shown in it and read back from it.
import { CREDIT_DECIMALS, formatCredits } from '../../shared/economy/money.ts';
import { creditsTyped } from '../../lib/format.ts';

export const lines = text => text.split('\n').map(line => line.trim()).filter(Boolean);
export const AS_TEXT = { show: value => value, read: text => text.trim() };
export const AS_LINES = { show: value => value.join('\n'), read: lines };
export const AS_NUMBER = { show: String, read: Number };
// Swarm Points are typed in points, and kept in base units.
export const AS_CREDITS = { show: formatCredits, read: creditsTyped, invalid: `Enter an amount of Swarm Points, such as 2,000, 0.2 or 1.5k, with at most ${CREDIT_DECIMALS} decimals` };
export const AS_SOME_CREDITS = { ...AS_CREDITS, invalid: `Enter an amount of Swarm Points, such as 2,000, 0.2 or 1.5k, ${formatCredits(1)} or more` };
