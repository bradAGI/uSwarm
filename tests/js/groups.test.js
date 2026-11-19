// Private groups: the group record on its own, then real nodes that keep to their groups.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile, stat } from 'node:fs/promises';
import { join } from 'node:path';

import { parseMessage } from '../../lib/protocol.js';
import { PUBLIC_CHANNEL } from '../../server/discovery.js';
import { GroupError, Groups, groupChannel } from '../../server/groups.js';
import { scratchDir } from './helpers.js';
import { newIdentity } from './receipt-fixtures.js';

const OWNER_ONLY = 0o600;

async function openGroups(identity, dir) {
  return Groups.open(join(dir ?? await scratchDir(), 'groups.json'), identity);
}

// An owner with a group, and a friend the owner has invited.
async function ownerAndFriend() {
  const [ownerId, friendId] = [await newIdentity(), await newIdentity()];
  const owner = await openGroups(ownerId);
  const friend = await openGroups(friendId);
  const groupId = await owner.create('Team');
  const invite = await owner.invite(groupId, friendId.peerId);
  return { ownerId, friendId, owner, friend, groupId, invite };
}

// What goes over the wire, as the receiving side reads it.
const overTheWire = roster => parseMessage(JSON.stringify({ type: 'group_roster', roster })).roster;

test('an invite admits only the peer it was made for, and carries nothing that signs for the group', async () => {
  const { ownerId, friendId, owner, friend, groupId, invite } = await ownerAndFriend();
  assert.equal(await friend.join(invite), groupId);
  assert.deepEqual(friend.groupsOf(ownerId.peerId), [groupId]);
  assert.deepEqual(owner.groupsOf(friendId.peerId), [groupId]);
  assert.deepEqual(friend.list().map(group => [group.name, group.owner, group.members.sort()]), [['Team', false, [ownerId.peerId, friendId.peerId].sort()]]);

  // Someone else holding the invite is not on its roster.
  const stranger = await openGroups(await newIdentity());
  await assert.rejects(stranger.join(invite), GroupError);
  assert.deepEqual(stranger.list(), []);
  // The holder of an invite cannot extend the roster: only the owner's key signs one.
  await assert.rejects(friend.invite(groupId, (await newIdentity()).peerId), GroupError);
  const decoded = Buffer.from(invite.slice(invite.indexOf(':') + 1), 'base64url').toString();
  assert.ok(!decoded.includes('"d"'), 'no private key in the invite');
  await assert.rejects(friend.join('sidecar-invite:not an invite'), GroupError);
});

test('a roster is believed only when the owner signed it, newer than the one held, and over the wire as it was signed', async () => {
  const { ownerId, friendId, owner, friend, groupId, invite } = await ownerAndFriend();
  await friend.join(invite);
  const third = await newIdentity();
  await owner.invite(groupId, third.peerId);
  const newer = owner.rosterOf(groupId);
  assert.ok(await friend.adopt(overTheWire(newer)));
  assert.deepEqual(friend.groupsOf(third.peerId), [groupId]);
  // The same roster again, an older one, and one with a member slipped in after signing change nothing.
  assert.equal(await friend.adopt(overTheWire(newer)), false);
  const forged = { ...newer, version: newer.version + 1, members: [...newer.members, (await newIdentity()).peerId] };
  assert.equal(await friend.adopt(overTheWire(forged)), false);
  // A member signing a roster of its own is not the owner.
  const byFriend = await Groups.open(join(await scratchDir(), 'groups.json'), friendId);
  assert.equal(await byFriend.adopt(overTheWire(newer)), false, 'a roster for a group it is not in');
  assert.equal(owner.rosterOf(groupId).version, newer.version);
  assert.deepEqual(owner.groupsOf(ownerId.peerId), [groupId]);
});

test('a member that is removed is out at once for the owner, and leaves the group when it reads the roster that removed it', async () => {
  const { friendId, owner, friend, groupId, invite } = await ownerAndFriend();
  await friend.join(invite);
  await owner.remove(groupId, friendId.peerId);
  assert.deepEqual(owner.groupsOf(friendId.peerId), []);
  await assert.rejects(owner.remove(groupId, owner.list()[0].owner_id), GroupError, 'the owner cannot remove itself');
  assert.ok(await friend.adopt(overTheWire(owner.rosterOf(groupId))));
  assert.deepEqual(friend.list(), []);
});

test('groups survive a restart in a file only the owner can read, and leaving one forgets it', async () => {
  const identity = await newIdentity();
  const dir = await scratchDir();
  const groups = await openGroups(identity, dir);
  const groupId = await groups.create('Family');
  await groups.share(groupId, ['llama3']);
  assert.equal((await stat(join(dir, 'groups.json'))).mode & 0o777, OWNER_ONLY);
  const again = await openGroups(identity, dir);
  assert.deepEqual(again.list(), groups.list());
  assert.deepEqual(again.list()[0].shared_models, ['llama3']);
  await again.leave(groupId);
  assert.deepEqual((await openGroups(identity, dir)).list(), []);
  assert.ok(!(await readFile(join(dir, 'groups.json'), 'utf8')).includes(groupId));
});

test('a group\'s announcements can be read only with its secret, under a tag that says nothing of the public one', async () => {
  const { owner, friend, groupId, invite } = await ownerAndFriend();
  await friend.join(invite);
  const [ours] = owner.channels();
  const [theirs] = friend.channels();
  assert.equal(ours.tag, theirs.tag);
  assert.notEqual(ours.tag, PUBLIC_CHANNEL.tag);
  assert.ok(!ours.tag.includes(groupId));
  const sealed = await ours.seal('an address');
  assert.ok(!sealed.includes('an address'));
  assert.equal(await theirs.open(sealed), 'an address');
  // Each sealing differs, so two announcements of one address cannot be matched.
  assert.notEqual(await ours.seal('an address'), sealed);
  const other = groupChannel(Buffer.alloc(32, 7).toString('base64url'));
  assert.equal(await other.open(sealed), null);
  assert.equal(await ours.open('not sealed'), null);
});
