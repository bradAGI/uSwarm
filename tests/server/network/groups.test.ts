// Private groups: the group record on its own, then real nodes that keep to their groups.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync, readdirSync } from 'node:fs';
import { readFile, stat, writeFile } from 'node:fs/promises';
import { setTimeout as pause } from 'node:timers/promises';
import { join } from 'node:path';

import { parseMessage as parsePeerMessage } from '../../../src/shared/protocol/protocol.ts';
import { PUBLIC_CHANNEL } from '../../../src/server/network/discovery.ts';
import { GroupError, Groups, groupChannel } from '../../../src/server/network/groups.ts';
import { llamaServerOrStandIn, MODEL_ID, joinAsPeer, promptTokensRead, request, scratchDir, startDht, startNode, startRelay, stateWhen, TOKEN_PRICE } from '../../support/helpers.ts';
import { newIdentity } from '../../support/receipt-fixtures.ts';
import { requirement } from '../../support/requirements.ts';
// The parser as these tests probe it: any input, and its fields read back whatever its type,
// so typed loosely on purpose. The node itself works with the typed PeerMessage.
const parseMessage = (json: string): any => parsePeerMessage(json);

const OWNER_ONLY = 0o600;

async function openGroups(identity, dir?) {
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
  await assert.rejects(friend.join('uswarm-invite:not an invite'), GroupError);
});

test('groups kept from an earlier protocol are signed again by their owner only if genuinely signed, left by members, and corrupted records are backed up without re-signing', async () => {
  const [ownerId, friendId] = [await newIdentity(), await newIdentity()];
  const [ownerDir, friendDir, badDir] = [await scratchDir(), await scratchDir(), await scratchDir()];
  const owner = await openGroups(ownerId, ownerDir);
  const friend = await openGroups(friendId, friendDir);
  const groupId = await owner.create('Team');
  await friend.join(await owner.invite(groupId, friendId.peerId));
  await Promise.all([owner.close(), friend.close()]);
  // Build a genuine legacy sidecar_v9 group id and roster signature.
  const makeLegacy = async dir => {
    const path = join(dir, 'groups.json');
    const [group] = JSON.parse(await readFile(path, 'utf8'));
    const legacyId = createHash('sha256').update('sidecar group id\n').update(Buffer.from(group.secret, 'base64url')).digest('hex').slice(0, 32);
    const payload = Buffer.from(['sidecar-group-roster-v1', legacyId, group.roster.version, group.roster.members.join(',')].join('\n'));
    const sig = Buffer.from(await crypto.subtle.sign({ name: 'ECDSA', hash: 'SHA-256' }, ownerId.privateKey, payload)).toString('base64');
    await writeFile(path, JSON.stringify([{ ...group, group_id: legacyId, roster: { ...group.roster, group_id: legacyId, signature: sig } }]));
    return group;
  };
  const origGroup = await makeLegacy(ownerDir);
  await makeLegacy(friendDir);

  const ownerAgain = await openGroups(ownerId, ownerDir);
  assert.deepEqual(ownerAgain.list().map(group => [group.group_id, group.version, group.members.sort()]), [[groupId, 3, [ownerId.peerId, friendId.peerId].sort()]]);
  assert.deepEqual(JSON.parse(await readFile(join(ownerDir, 'groups.json'), 'utf8')).map(group => group.group_id), [groupId]);
  assert.deepEqual((await openGroups(friendId, friendDir)).list(), []);

  // A corrupted or forged group claiming owner_id === identity.peerId without a valid legacy signature must NOT be re-signed.
  const forgedPath = join(badDir, 'groups.json');
  const forgedGroup = { ...origGroup, group_id: 'f'.repeat(32), roster: { ...origGroup.roster, group_id: 'f'.repeat(32), members: [ownerId.peerId, 'attacker-peer'] } };
  await writeFile(forgedPath, JSON.stringify([forgedGroup]));
  const badOpened = await openGroups(ownerId, badDir);
  assert.deepEqual(badOpened.list(), []);
  assert.ok(readdirSync(badDir).some(f => f.startsWith('groups.json.invalid-backup-')), 'corrupted groups.json backed up');
});

test('an invite whose roster nests too deep to write out is refused as not an invite', async () => {
  const { friend, invite } = await ownerAndFriend();
  const content = Buffer.from(invite.slice(invite.indexOf(':') + 1), 'base64url').toString();
  const roster = `${'['.repeat(100_000)}${']'.repeat(100_000)}`;
  const crafted = `uswarm-invite:${Buffer.from(content.replace(/"roster":\{.*\}\}$/, `"roster":${roster}}`)).toString('base64url')}`;
  await assert.rejects(friend.join(crafted), GroupError);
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
  // Windows keeps no POSIX modes, so there is none to check.
  if (await requirement('posix')) assert.equal((await stat(join(dir, 'groups.json'))).mode & 0o777, OWNER_ONLY);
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

const TIMEOUT_MS = 300_000;
const CHAT = { messages: [{ role: 'user', content: 'Once upon a time' }], max_tokens: 12 };
// Nodes on a local relay and a private DHT only, at a pinned price so credit figures are exact.
const network = (relay, dht) => ({ nostr_relays: [relay.url], dht_bootstrap: dht, iroh_relays: [], price_floor: 1, price_ceiling: 1 });
const PRIVATE = { public_network: false };
const idOf = node => node.facade.peerId;
const peerRow = (state, peerId) => state.peers.find(peer => peer.peer_id === peerId);
const askPeers = node => request(node, 'POST', '/v1/chat/completions', { ...CHAT, model: MODEL_ID, mode: 'p2p' });

// Every peer a node lists from now on.
function everListed(node) {
  const seen = new Set();
  const note = () => node.facade.state().peers.forEach(peer => seen.add(peer.peer_id));
  node.facade.on('changed', note);
  note();
  return seen;
}

// An owner whose node shares the engine's model with a new group, and a friend that joins it
// by invite. Everything goes through the page's API.
async function groupOfTwo(t, swarm, engine, ownerSettings: Record<string, unknown> = PRIVATE) {
  const owner = await startNode(t, { ...swarm, ...ownerSettings, engines: [engine.url], nickname: 'owner' });
  const friendDir = await scratchDir();
  const friend = await startNode(t, { ...swarm, ...PRIVATE, nickname: 'friend' }, friendDir);
  const created = await request(owner, 'POST', '/api/groups', { name: 'Team' });
  assert.equal(created.status, 200);
  const [{ group_id: groupId }] = created.body.groups;
  assert.equal((await request(owner, 'PUT', '/api/groups/models', { group_id: groupId, shared_models: [engine.model] })).status, 200);
  const { body: { invite } } = await request(owner, 'POST', '/api/groups/invite', { group_id: groupId, peer_id: idOf(friend) });
  assert.equal((await request(friend, 'POST', '/api/groups/join', { invite })).status, 200);
  return { owner, friend, friendDir, groupId };
}

test('two members find each other only through their group and trade credit as any peers do; a stranger on the same relay and DHT never meets them and is refused at a known address', { timeout: TIMEOUT_MS }, async t => {
  const [engine, relay, dht] = await Promise.all([llamaServerOrStandIn(t), startRelay(t), startDht(t)]);
  const swarm = network(relay, dht);
  const stranger = await startNode(t, { ...swarm, nickname: 'stranger' });
  const strangerSaw = everListed(stranger);
  const { owner, friend, friendDir, groupId } = await groupOfTwo(t, swarm, engine);
  const ownerSaw = everListed(owner);

  const seen: any = await stateWhen(friend, state => state.network_models.some(model => model.model_id === MODEL_ID));
  assert.deepEqual(peerRow(seen, idOf(owner)).groups, [groupId]);
  assert.deepEqual(seen.groups.map(group => [group.name, group.owner, group.members.every(member => member.is_self || member.connected)]), [['Team', false, true]]);
  const reply = await askPeers(friend);
  assert.equal(reply.status, 200, JSON.stringify(reply.body));
  assert.equal(reply.body.uswarm.peer, idOf(owner));
  const { cost: credits } = reply.body.uswarm;
  assert.ok(credits > 0);
  await Promise.all([
    stateWhen(owner, state => peerRow(state, idOf(friend))?.served === credits && state.receipts_held === 1),
    stateWhen(friend, state => peerRow(state, idOf(owner))?.used === credits && state.receipts_held === 1),
  ]);

  // A node that dials the owner where the friend reached it is let go as soon as it has said who it is.
  // The friend writes what it remembers a moment after it connects, through a rename.
  const rememberedFile = join(friendDir, 'peers.json');
  for (const until = Date.now() + 15_000; !existsSync(rememberedFile); await pause(20)) {
    if (Date.now() > until) throw new Error(`${rememberedFile} was not written within 15 s of the friend connecting`);
  }
  const [remembered]: any[] = Object.values(JSON.parse(await readFile(rememberedFile, 'utf8')));
  assert.equal(remembered.peer_id, idOf(owner));
  const dialingDir = await scratchDir();
  await writeFile(join(dialingDir, 'peers.json'), JSON.stringify({ owner: { ...remembered, seen: Date.now() } }));
  const dialing = await startNode(t, { ...swarm, nickname: 'dialing' }, dialingDir);
  const offeredToDialing = new Set();
  dialing.facade.on('changed', () => dialing.facade.state().network_models.forEach(model => offeredToDialing.add(model.model_id)));
  await stateWhen(owner, state => state.refused_peers > 0);
  await stateWhen(dialing, state => !peerRow(state, idOf(owner)));
  assert.deepEqual([...offeredToDialing], []);
  for (const outsider of [stranger, dialing]) assert.ok(!ownerSaw.has(idOf(outsider)), outsider === stranger ? 'the owner met the stranger' : 'the owner met the node dialing it');
  for (const member of [owner, friend]) assert.ok(!strangerSaw.has(idOf(member)), 'the stranger never met a member');
});

test('an invite holder joins and meets the members; a member the owner removes is served nothing more at once and learns it was removed', { timeout: TIMEOUT_MS }, async t => {
  const [engine, relay, dht] = await Promise.all([llamaServerOrStandIn(t), startRelay(t), startDht(t)]);
  const swarm = network(relay, dht);
  const { owner, friend, groupId } = await groupOfTwo(t, swarm, engine);
  const late = await startNode(t, { ...swarm, ...PRIVATE, nickname: 'late' });
  const { body: { invite } } = await request(owner, 'POST', '/api/groups/invite', { group_id: groupId, peer_id: idOf(late) });
  // An invite made for one peer lets no other in.
  assert.equal((await request(friend, 'POST', '/api/groups/join', { invite })).status, 200, 'the friend is a member already');
  const outsider = await startNode(t, { ...swarm, ...PRIVATE, nickname: 'outsider' });
  assert.equal((await request(outsider, 'POST', '/api/groups/join', { invite })).status, 400);
  assert.equal((await request(late, 'POST', '/api/groups/join', { invite })).status, 200);
  // The newcomer meets the friend too, which had the new roster passed on to it.
  await stateWhen(late, state => peerRow(state, idOf(owner)) && peerRow(state, idOf(friend)));
  await stateWhen(friend, state => state.groups[0].members.length === 3);
  await stateWhen(late, state => state.network_models.length > 0);
  assert.equal((await askPeers(late)).status, 200);

  await stateWhen(friend, state => state.network_models.length > 0);
  const before = await promptTokensRead(engine);
  assert.equal((await request(owner, 'POST', '/api/groups/remove', { group_id: groupId, peer_id: idOf(friend) })).status, 200);
  const cut = await askPeers(friend);
  assert.notEqual(cut.status, 200, JSON.stringify(cut.body));
  assert.equal(await promptTokensRead(engine), before);
  // The removed member read the roster that removed it and left the group; the others let it go.
  await stateWhen(friend, state => state.groups.length === 0 && state.peers.length === 0);
  await stateWhen(late, state => !peerRow(state, idOf(friend)) && state.groups[0].members.length === 2);
  assert.equal((await askPeers(late)).status, 200);
});

test('a node in both the public network and a group serves its group-only model to members and never to a public peer', { timeout: TIMEOUT_MS }, async t => {
  const [engine, relay, dht] = await Promise.all([llamaServerOrStandIn(t), startRelay(t), startDht(t)]);
  const swarm = network(relay, dht);
  const { owner, friend } = await groupOfTwo(t, swarm, engine, { public_network: true });
  const outsider = await joinAsPeer(t, relay.url);
  const findOwner = (): any => [...outsider.links].find((link: any) => link.remotePeerId === idOf(owner));
  await outsider.until(findOwner);
  const state = await stateWhen(owner, now => now.peers.length === 2);
  assert.equal(peerRow(state, idOf(friend)).groups.length, 1);
  assert.deepEqual(peerRow(state, outsider.identity.peerId).groups, []);

  // The public peer is offered nothing, and asking for the group's model by its id reaches no engine.
  await outsider.until(() => outsider.inbox.some(message => message.type === 'catalog'));
  assert.ok(outsider.inbox.filter(message => message.type === 'catalog').every(message => message.models.length === 0));
  const before = await promptTokensRead(engine);
  findOwner().send({ type: 'request', job_id: 'job-1', model_id: MODEL_ID, request: { kind: 'chat', messages: CHAT.messages, max_tokens: CHAT.max_tokens }, price: TOKEN_PRICE, nonce: Buffer.alloc(16, 1).toString('base64') });
  await outsider.until(() => outsider.inbox.some(message => message.type === 'response'));
  assert.equal(outsider.inbox.find(message => message.type === 'response').error, 'Model not served here');
  assert.equal(await promptTokensRead(engine), before);
  // The member is served, once the owner's catalog has reached it, and is never introduced to the public peer.
  await stateWhen(friend, now => now.network_models.some(model => model.model_id === MODEL_ID));
  assert.equal((await askPeers(friend)).status, 200);
  assert.ok(![...outsider.links].some((link: any) => link.remotePeerId === idOf(friend)));
});

test('a model whose license is not known reaches a group member and no stranger on the public network, until its owner overrides that', { timeout: TIMEOUT_MS }, async t => {
  const [engine, relay, dht] = await Promise.all([llamaServerOrStandIn(t), startRelay(t), startDht(t)]);
  const swarm = network(relay, dht);
  // The fixture declares no license. Its owner shares it publicly as well as with the group.
  const { owner, friend } = await groupOfTwo(t, swarm, engine, { public_network: true, shared_models: [engine.model] });
  const outsider = await joinAsPeer(t, relay.url);
  const findOwner = (): any => [...outsider.links].find((link: any) => link.remotePeerId === idOf(owner));
  await outsider.until(findOwner);
  const ownModel = state => state.engines.flatMap(listed => listed.models).find(model => model.model_id === MODEL_ID);
  const before = await stateWhen(owner, now => now.peers.length === 2 && ownModel(now)?.shared);
  assert.deepEqual([ownModel(before).share_requested, ownModel(before).shared_publicly, ownModel(before).public_override], [true, false, false]);

  // The member is offered it and served; the stranger is offered nothing.
  await stateWhen(friend, now => now.network_models.some(model => model.model_id === MODEL_ID));
  assert.equal((await askPeers(friend)).status, 200);
  await outsider.until(() => outsider.inbox.some(message => message.type === 'catalog'));
  const offeredToOutsider = () => outsider.inbox.filter(message => message.type === 'catalog').at(-1).models.map(model => model.model_id);
  assert.deepEqual(offeredToOutsider(), []);

  // The owner's override puts it on the public network, and taking it back takes it off.
  assert.equal((await request(owner, 'PUT', '/api/settings', { public_override: [engine.model] })).status, 200);
  await outsider.until(() => offeredToOutsider().includes(MODEL_ID));
  assert.equal(ownModel(owner.facade.state()).shared_publicly, true);
  assert.equal((await request(owner, 'PUT', '/api/settings', { public_override: [] })).status, 200);
  await outsider.until(() => offeredToOutsider().length === 0);
});
