// Private groups: invite-only networks of named peers, each a shared secret and a roster signed
// by its owner, kept in `groups.json`.
import { createHash, createHmac, hkdfSync, randomBytes } from 'node:crypto';
import { EventEmitter } from 'node:events';
import { readFile, rename, writeFile } from 'node:fs/promises';

import { importPeerKey } from '../../shared/protocol/identity.ts';
import { MAX_GROUP_MEMBERS, normalizeRoster } from '../../shared/protocol/protocol.ts';
import { MAX_NAME_LENGTH } from '../../shared/protocol/inference-request.ts';
import { UswarmError } from '../core/uswarm-error.ts';
import { log } from '../core/logger.ts';

// Private groups: invite-only networks of named peers that need no server.
//
// A group is a shared secret and a roster. The secret (random, 32 bytes) is how members find
// each other: the place they announce at and the key their announcements are sealed with both
// follow from it, so nobody without it can tell those announcements from noise or link them
// to the public network. The roster is the list of member peer ids, signed with the peer key
// of the node that created the group, its owner. Membership is the roster and nothing else:
// a peer is served as a member only if its authenticated peer id is on the newest roster this
// node holds, so knowing the secret lets nobody in.
//
// Only the owner adds or removes members, by signing a new roster with a higher version.
// Members pass the newest roster they hold to each other, and a member that reads a roster
// without itself leaves the group. An invite carries the group's name, its secret, the
// owner's public key and the roster, which already lists the peer it was made for; it holds
// no private key, so whoever holds it can neither sign for the owner nor join as anyone else.

// A group change refused by the group rules; the HTTP layer answers it with 400.
export class GroupError extends UswarmError {
  static status = 400;
  static code = 'group_refused' as const;
}

const INVITE_PREFIX = 'uswarm-invite:';
const ROSTER_CONTEXT = 'uswarm-group-roster-v1';
// Migration only: the earlier protocol's signing context and group-id domain, used strictly to
// verify authentic legacy rosters before re-signing owned groups under uswarm_v1.
const EARLIER_ROSTER_CONTEXT = 'sidecar-group-roster-v1';
const SIGN_ALGORITHM = { name: 'ECDSA', hash: 'SHA-256' };
const SECRET_BYTES = 32;
const TAG_BYTES = 16;
const KEY_BYTES = 32;
const IV_BYTES = 12;
const MAX_GROUPS = 16;
const MAX_GROUP_NAME_LENGTH = 48;
const OWNER_ONLY = 0o600;

const toBase64 = bytes => Buffer.from(bytes).toString('base64');
const fromBase64 = text => Buffer.from(text, 'base64');
const fromSecret = secret => Buffer.from(secret, 'base64url');

// Names the group to its members without saying anything of the secret.
const groupIdOf = secret => createHash('sha256').update('uswarm group id\n').update(fromSecret(secret)).digest('hex').slice(0, 32);
const earlierGroupIdOf = secret => createHash('sha256').update('sidecar group id\n').update(fromSecret(secret)).digest('hex').slice(0, 32);

// How long one rotating discovery tag epoch lasts (1 hour). Members subscribe to the current
// and previous epoch so clock skew across the boundary never misses an announcement.
const GROUP_TAG_EPOCH_MS = 60 * 60 * 1000;

// Where a group's members announce themselves and how they seal what they announce, as a
// discovery channel (src/server/network/discovery.ts). Sealing is AES-GCM under a key from the secret,
// with a fresh nonce each time, so two announcements of one address do not match. The discovery
// tag rotates every hour via HMAC(tagKey, epoch) so observers watching Nostr relays cannot track
// group membership over time.
export function groupChannel(secret) {
  const derive = (purpose, length) => Buffer.from(hkdfSync('sha256', fromSecret(secret), new Uint8Array(), purpose, length));
  const key = crypto.subtle.importKey('raw', derive('uswarm group announcement key', KEY_BYTES), 'AES-GCM', false, ['encrypt', 'decrypt']);
  const tagKey = derive('uswarm group tag', KEY_BYTES);
  const keyId = derive('uswarm group tag', TAG_BYTES).toString('hex');
  const tagForEpoch = (epoch: number) => createHmac('sha256', tagKey).update(`epoch:${epoch}`).digest('hex').slice(0, TAG_BYTES * 2);
  const currentEpoch = (now = Date.now()) => Math.floor(now / GROUP_TAG_EPOCH_MS);
  return {
    keyId,
    get tag() {
      return tagForEpoch(currentEpoch());
    },
    tags(now = Date.now()) {
      const epoch = currentEpoch(now);
      return [tagForEpoch(epoch), tagForEpoch(epoch - 1)];
    },
    async seal(text) {
      const iv = randomBytes(IV_BYTES);
      return toBase64(Buffer.concat([iv, Buffer.from(await crypto.subtle.encrypt({ name: 'AES-GCM', iv }, await key, Buffer.from(text)))]));
    },
    // Null for anything not sealed with this group's key.
    async open(content) {
      const sealed = fromBase64(content);
      try {
        return Buffer.from(await crypto.subtle.decrypt({ name: 'AES-GCM', iv: sealed.subarray(0, IV_BYTES) }, await key, sealed.subarray(IV_BYTES))).toString();
      } catch (e) {
        if (e instanceof DOMException) return null;
        throw e;
      }
    },
  };
}

const rosterBytes = ({ group_id, version, members }, context = ROSTER_CONTEXT) => Buffer.from([context, group_id, version, members.join(',')].join('\n'));

async function signedRoster(privateKey, group_id, version, members) {
  const signature = await crypto.subtle.sign(SIGN_ALGORITHM, privateKey, rosterBytes({ group_id, version, members }));
  return { group_id, version, members, signature: toBase64(signature) };
}

async function signedByOwner(roster, ownerKey, context = ROSTER_CONTEXT) {
  const owner = await importPeerKey(ownerKey);
  if (!owner || typeof roster?.signature !== 'string') return false;
  return crypto.subtle.verify(SIGN_ALGORITHM, owner.key, fromBase64(roster.signature), rosterBytes(roster, context));
}

// An invite's content as the wire would carry it, or null.
function readInvite(text) {
  if (typeof text !== 'string' || !text.startsWith(INVITE_PREFIX)) return null;
  let invite;
  try {
    invite = JSON.parse(Buffer.from(text.slice(INVITE_PREFIX.length).trim(), 'base64url').toString());
  } catch (e) {
    if (e instanceof SyntaxError) return null;
    throw e;
  }
  const { name, secret, owner_key: ownerKey } = invite ?? {};
  const roster = normalizeRoster(invite?.roster);
  const valid = roster && typeof name === 'string' && name.length <= MAX_GROUP_NAME_LENGTH && typeof secret === 'string'
    && fromSecret(secret).length === SECRET_BYTES && typeof ownerKey === 'string' && groupIdOf(secret) === roster.group_id;
  return valid ? { name, secret, owner_key: ownerKey, roster } : null;
}

// The groups this node is in, kept in `groups.json` in the data directory, readable by its
// owner only: it holds each group's secret. Emits `changed` after every change, and
// `removed` with (group id, peer id) when the owner removes a member.
export class Groups extends EventEmitter {
  #path;
  #identity;
  #groups; // group id -> { group_id, name, secret, owner_key, owner_id, roster, shared_models }
  #saving = Promise.resolve();
  #turn: Promise<unknown> = Promise.resolve();

  #serialized<T>(work: () => Promise<T>): Promise<T> {
    const running = this.#turn.catch(() => {}).then(work);
    this.#turn = running.catch(() => {});
    return running;
  }

  constructor(path, identity, groups) {
    super();
    this.#path = path;
    this.#identity = identity;
    this.#groups = groups;
  }

  static async open(path, identity) {
    let rawText = null;
    let stored = [];
    try {
      rawText = await readFile(path, 'utf8');
      stored = JSON.parse(rawText);
    } catch (e) {
      if (e.code !== 'ENOENT') throw e;
    }
    // A group made under the earlier protocol has an id and a roster signed under that protocol's
    // labels. Only a genuinely signed legacy group owned by this identity is re-signed under
    // uswarm_v1; valid joined legacy groups are left, and invalid/corrupted records are never
    // re-signed (the raw file is backed up beside groups.json before saving).
    const groups = new Map();
    let renewed = 0;
    let dropped = 0;
    let invalid = 0;
    for (const group of stored) {
      const secretValid = typeof group?.secret === 'string' && fromSecret(group.secret).length === SECRET_BYTES;
      const roster = normalizeRoster(group?.roster);
      if (secretValid && roster && groupIdOf(group.secret) === group.group_id && roster.group_id === group.group_id && (await signedByOwner(roster, group.owner_key))) {
        groups.set(group.group_id, group);
        continue;
      }
      const owner = typeof group?.owner_key === 'string' ? await importPeerKey(group.owner_key) : null;
      const legacyValid = secretValid && roster !== null && owner !== null
        && earlierGroupIdOf(group.secret) === group.group_id
        && roster.group_id === group.group_id
        && (await signedByOwner(roster, group.owner_key, EARLIER_ROSTER_CONTEXT));
      if (legacyValid && group.owner_id === identity.peerId && owner.peerId === identity.peerId) {
        const group_id = groupIdOf(group.secret);
        const signed = await signedRoster(identity.privateKey, group_id, roster.version + 1, roster.members);
        groups.set(group_id, { ...group, group_id, roster: signed });
        renewed++;
      } else if (legacyValid) {
        dropped++;
      } else {
        invalid++;
      }
    }
    const opened = new Groups(path, identity, groups);
    if (invalid && rawText !== null) {
      const backup = `${path}.invalid-backup-${Date.now()}`;
      await writeFile(backup, rawText, { mode: OWNER_ONLY });
      log.warn(`[groups] skipped ${invalid} invalid or corrupted group record(s) (not re-signed; original saved to ${backup})`);
    }
    if (renewed || dropped) {
      log.warn(`[groups] ${renewed} group(s) this node owns were signed again for the current protocol (send their members new invites), and ${dropped} joined under an earlier protocol were left (ask their owners for new invites)`);
    }
    if (renewed || dropped || invalid) await opened.#save();
    return opened;
  }

  // Each group as the page shows it. The secret stays here: it is in an invite and nowhere else.
  list() {
    return [...this.#groups.values()].map(({ group_id, name, owner_id, roster, shared_models }) => ({
      group_id, name, owner_id, owner: owner_id === this.#identity.peerId, version: roster.version, members: [...roster.members], shared_models: [...shared_models],
    }));
  }

  // The groups both this node and the peer are on the roster of.
  groupsOf(peerId) {
    return [...this.#groups.values()].filter(group => group.roster.members.includes(peerId)).map(group => group.group_id);
  }

  rosterOf(groupId) {
    return this.#group(groupId).roster;
  }

  sharedWith(groupId) {
    return this.#group(groupId).shared_models;
  }

  channels() {
    return [...this.#groups.values()].map(group => groupChannel(group.secret));
  }

  create(name) {
    return this.#serialized(async () => {
      const label = this.#name(name);
      if (this.#groups.size >= MAX_GROUPS) throw new GroupError(`A node can be in at most ${MAX_GROUPS} groups`);
      const secret = randomBytes(SECRET_BYTES).toString('base64url');
      const group_id = groupIdOf(secret);
      const roster = await signedRoster(this.#identity.privateKey, group_id, 1, [this.#identity.peerId]);
      await this.#store({ group_id, name: label, secret, owner_key: this.#identity.publicKey, owner_id: this.#identity.peerId, roster, shared_models: [] });
      return group_id;
    });
  }

  // Adds the peer to the roster unless it is on it, and returns the invite that lets it join.
  invite(groupId, peerId) {
    return this.#serialized(async () => {
      const group = this.#owned(groupId);
      if (typeof peerId !== 'string' || !/^[0-9a-f]{32}$/.test(peerId)) throw new GroupError('A peer ID is 32 hexadecimal characters');
      if (!group.roster.members.includes(peerId)) {
        if (group.roster.members.length >= MAX_GROUP_MEMBERS) throw new GroupError(`A group can have at most ${MAX_GROUP_MEMBERS} members`);
        await this.#resign(group, [...group.roster.members, peerId]);
      }
      const { name, secret, owner_key, roster } = this.#group(groupId);
      return INVITE_PREFIX + Buffer.from(JSON.stringify({ name, secret, owner_key, roster })).toString('base64url');
    });
  }

  remove(groupId, peerId) {
    return this.#serialized(async () => {
      const group = this.#owned(groupId);
      if (peerId === this.#identity.peerId) throw new GroupError('The owner cannot remove itself; leave the group instead');
      if (!group.roster.members.includes(peerId)) throw new GroupError('That peer is not a member');
      await this.#resign(group, group.roster.members.filter(member => member !== peerId));
      this.emit('removed', groupId, peerId);
    });
  }

  join(text) {
    return this.#serialized(async () => {
      if (typeof text !== 'string' || !text.trim()) throw new GroupError('Paste a µSwarm invite to join');
      const invite = readInvite(text);
      if (!invite || !(await signedByOwner(invite.roster, invite.owner_key))) throw new GroupError('This is not a µSwarm invite, or it was changed after it was made');
      if (!invite.roster.members.includes(this.#identity.peerId)) {
        throw new GroupError('This invite was made for another peer. Send your peer ID to whoever invited you and ask for a new one');
      }
      const groupId = invite.roster.group_id;
      if (this.#groups.has(groupId)) {
        await this.#adopt(invite.roster);
        return groupId;
      }
      if (this.#groups.size >= MAX_GROUPS) throw new GroupError(`A node can be in at most ${MAX_GROUPS} groups`);
      const owner = await importPeerKey(invite.owner_key);
      await this.#store({ ...invite, group_id: groupId, name: this.#name(invite.name), owner_id: owner.peerId, shared_models: [] });
      return groupId;
    });
  }

  leave(groupId) {
    return this.#serialized(async () => {
      this.#group(groupId);
      this.#groups.delete(groupId);
      await this.#save();
    });
  }

  share(groupId, names) {
    return this.#serialized(async () => {
      const group = this.#group(groupId);
      if (!Array.isArray(names) || !names.every(name => typeof name === 'string' && name.length <= MAX_NAME_LENGTH)) throw new GroupError('Name the models to share as a list');
      group.shared_models = [...new Set(names)];
      await this.#save();
    });
  }

  // Takes a roster a peer passed on if the group's owner signed it and it is newer than the one
  // held. A roster that leaves this node out means it was removed: it leaves the group. Resolves
  // to whether anything changed.
  adopt(roster) {
    return this.#serialized(() => this.#adopt(roster));
  }

  async #adopt(roster) {
    const group = this.#groups.get(roster.group_id);
    if (!group || roster.version <= group.roster.version || !(await signedByOwner(roster, group.owner_key))) return false;
    if (!roster.members.includes(this.#identity.peerId)) {
      log.warn(`[groups] removed from "${group.name}" by its owner`);
      this.#groups.delete(group.group_id);
    } else {
      group.roster = roster;
    }
    await this.#save();
    return true;
  }

  close() {
    return this.#turn.catch(() => {}).then(() => this.#saving.catch(() => {}));
  }

  #name(name) {
    const label = typeof name === 'string' ? name.trim() : '';
    if (!label || label.length > MAX_GROUP_NAME_LENGTH) throw new GroupError(`A group's name is 1 to ${MAX_GROUP_NAME_LENGTH} characters`);
    return label;
  }

  #group(groupId) {
    const group = this.#groups.get(groupId);
    if (!group) throw new GroupError('This node is not in that group');
    return group;
  }

  #owned(groupId) {
    const group = this.#group(groupId);
    if (group.owner_id !== this.#identity.peerId) throw new GroupError('Only the owner of a group changes who is in it');
    return group;
  }

  async #resign(group, members) {
    group.roster = await signedRoster(this.#identity.privateKey, group.group_id, group.roster.version + 1, members);
    await this.#save();
  }

  async #store(group) {
    this.#groups.set(group.group_id, group);
    await this.#save();
  }

  // Through a rename, so a crash never leaves half a file, and chained, so writes land in order.
  async #save() {
    const snapshot = JSON.stringify([...this.#groups.values()], null, 2);
    this.#saving = this.#saving.catch(() => {}).then(async () => {
      await writeFile(`${this.#path}.tmp`, snapshot, { mode: OWNER_ONLY, flush: true });
      await rename(`${this.#path}.tmp`, this.#path);
    });
    await this.#saving;
    this.emit('changed');
  }
}
