import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../support/page-imports.ts';

// lib/peer-notes.ts: what the Peers view says of peers it is not connected to.
const { blockedWith, knownFromText, refusedText } = await pageModule('lib/peer-notes.ts');
const { newestOfText } = await pageModule('lib/format.ts');

test('the note on peers turned away says how many, and the reasons that hold now', () => {
  assert.equal(refusedText(0, false, 3), '');
  assert.equal(refusedText(1, true, 0), '1 connection turned away since your node started. Your node lets go of a peer it does not admit as soon as it says who it is.');
  assert.equal(refusedText(4, true, 2), '4 connections turned away since your node started. Your node lets go of 2 peers you blocked as soon as they say who they are.');
  assert.match(refusedText(4, false, 1), /1 peer you blocked, and peers in none of your groups, while you are out of the public network/);
});

test('a peer seen before is known from memory, the leaderboard, or only the blocked list', () => {
  assert.equal(knownFromText({ remembered: true, on_leaderboard: true }), 'Remembered · Leaderboard');
  assert.equal(knownFromText({ remembered: false, on_leaderboard: true }), 'Leaderboard');
  assert.equal(knownFromText({ remembered: false, on_leaderboard: false }), 'Blocked list');
});

test('blocking adds a peer once, at the end; unblocking takes it off', () => {
  assert.deepEqual(blockedWith(['a', 'b'], 'a', true), ['b', 'a']);
  assert.deepEqual(blockedWith(['a', 'b'], 'c', true), ['a', 'b', 'c']);
  assert.deepEqual(blockedWith(['a', 'b'], 'a', false), ['b']);
  assert.deepEqual(blockedWith([], 'a', false), []);
});

test('a list shows how many of its newest entries it holds, of those kept', () => {
  assert.equal(newestOfText(0, 0, 'event'), 'No events yet');
  assert.equal(newestOfText(1, 1, 'event'), '1 event');
  assert.equal(newestOfText(50, 300, 'event'), 'The newest 50 of 300 events');
});
