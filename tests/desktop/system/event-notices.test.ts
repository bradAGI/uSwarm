// Which desktop notifications the app shows for what the node does (src/desktop/system/event-notices.ts)
// and the tray's activity line (src/desktop/menus/tray-status.ts): both pure, run without Electron.
import { test } from 'node:test';
import assert from 'node:assert/strict';

import { EventNotices, NOTICE_GAP_MS } from '../../../src/desktop/system/event-notices.ts';
import { nodeActivityLabel } from '../../../src/desktop/menus/tray-status.ts';

const A = 'a'.repeat(32);
const B = 'b'.repeat(32);
const C = 'c'.repeat(32);
const clock = () => {
  let now = 1_000_000;
  return { now: () => now, pass: (ms: number) => { now += ms; } };
};

test('a peer is told the first time it connects this session, and peers close together are one notice', () => {
  const time = clock();
  const notices = new EventNotices({ now: time.now });
  notices.peerConnected(A, [{ peer_id: A, nickname: 'ada' }]);
  notices.peerConnected(B);
  notices.peerConnected(A);
  assert.deepEqual(notices.take(), [{ kind: 'peer', title: '2 peers connected', body: `ada (${A.slice(0, 8)}), ${B.slice(0, 8)}` }]);
  notices.peerConnected(A);
  assert.deepEqual(notices.take(), [], 'a peer seen before is not told again');
});

test('each kind is told at most once a gap, and what waits is summed up when its turn comes', () => {
  const time = clock();
  const notices = new EventNotices({ now: time.now });
  notices.downloadFinished({ model_id: 'm'.repeat(64), name: 'qwen', status: 'completed' });
  assert.equal(notices.take()[0].title, 'Download finished');
  notices.downloadFinished({ model_id: 'n'.repeat(64), name: null, status: 'failed', error: 'checksum' });
  notices.downloadFinished({ model_id: 'o'.repeat(64), name: 'llama', status: 'canceled' });
  notices.peerConnected(C);
  // The download waits for its gap; the peer, a kind of its own, does not.
  assert.deepEqual(notices.take().map(notice => notice.kind), ['peer']);
  assert.equal(notices.nextDueIn(), NOTICE_GAP_MS);
  time.pass(NOTICE_GAP_MS);
  assert.deepEqual(notices.take(), [{ kind: 'download', title: 'Download finished', body: `${'n'.repeat(12)} failed: checksum` }]);
  assert.equal(notices.nextDueIn(), null);
});

test('the content check stopping serving, and groups joined, are read from the state against the one before', () => {
  const time = clock();
  const notices = new EventNotices({ now: time.now });
  const group = (members: string[]) => ({ group_id: 'g1', name: 'Lab', members: members.map(peerId => ({ peer_id: peerId, is_self: peerId === A })) });
  notices.stateChanged({ moderation: { error: null }, groups: [group([A])] });
  assert.deepEqual(notices.take(), [], 'the first state only sets what later ones are compared with');
  notices.stateChanged({ moderation: { error: 'The safety model is not served.' }, groups: [group([A, B]), { group_id: 'g2', name: 'Home', members: [] }] });
  notices.stateChanged({ moderation: { error: 'The safety model is not served.' }, groups: [group([A, B])] });
  const told = notices.take();
  assert.deepEqual(told.find(notice => notice.kind === 'moderation'), { kind: 'moderation', title: 'Serving peers stopped', body: 'The safety model is not served. Peers are not served until it is fixed.' });
  assert.deepEqual(told.find(notice => notice.kind === 'group'), { kind: 'group', title: '2 group changes', body: `${B.slice(0, 8)} joined Lab, You are in Home` });
  notices.clear();
  assert.equal(notices.nextDueIn(), null);
});

test('the tray says how many peers are connected, and what is being served and downloaded when anything is', () => {
  assert.equal(nodeActivityLabel({ peers: [] }), '0 peers connected');
  assert.equal(nodeActivityLabel({ peers: [{}], transfers: [{ direction: 'asking' }], downloads: [{ status: 'completed' }] }), '1 peer connected');
  assert.equal(nodeActivityLabel({ peers: [{}, {}], transfers: [{ direction: 'serving' }, { direction: 'serving' }], downloads: [{ status: 'downloading' }, { status: 'verifying' }, { status: 'failed' }] }), '2 peers connected · 2 serving · 2 downloading');
});
