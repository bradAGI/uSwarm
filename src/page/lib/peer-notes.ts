// What the Peers view says of peers it is not connected to: why some were turned away, where one
// seen before is known from, and the blocked list after a change. Pure, no DOM, no state.
import { plural } from './format.ts';

// The note under the list when connections were turned away since the node started: how many, and why.
export function refusedText(refused: number, publicNetwork: boolean, blocked: number): string {
  if (!refused) return '';
  const why = [
    blocked ? `${plural(blocked, 'peer')} you blocked` : '',
    publicNetwork ? '' : 'peers in none of your groups, while you are out of the public network',
  ].filter(Boolean).join(', and ');
  return `${plural(refused, 'connection')} turned away since your node started. ${why
    ? `Your node lets go of ${why} as soon as they say who they are.`
    : 'Your node lets go of a peer it does not admit as soon as it says who it is.'}`;
}

// Where a peer seen before is known from: the peers this node remembers, its leaderboard, or only the blocked list.
export function knownFromText(peer: { remembered: boolean; on_leaderboard: boolean }): string {
  return [peer.remembered && 'Remembered', peer.on_leaderboard && 'Leaderboard'].filter(Boolean).join(' · ') || 'Blocked list';
}

// The blocked list with `peerId` added at its end, or taken off.
export function blockedWith(blocked: string[], peerId: string, block: boolean): string[] {
  const without = blocked.filter(id => id !== peerId);
  return block ? [...without, peerId] : without;
}
