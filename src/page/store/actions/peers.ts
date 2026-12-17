// Peers the owner reaches by hand: adding one by the address its owner handed on, and blocking or
// unblocking one (`blocked_peers`). Adding answers `{ connected, peer_id }` and leaves the store to
// the state the node pushes; blocking saves the settings and takes the state from the answer.
import { blockedWith } from '../../lib/peer-notes.ts';
import { saveSettings } from './settings.ts';
import { getState } from '../store.ts';

export { addPeer } from '../../node-api/client.ts';

export function setPeerBlocked(peerId: string, block: boolean) {
  return saveSettings({ blocked_peers: blockedWith(getState().node?.settings.blocked_peers ?? [], peerId, block) });
}
