// The Groups tag: private groups. An invite holds the group's secret, so it is handed only to the
// page that asks for it.
import { readJson } from '../read-json.ts';
import type { Routes } from './route.ts';

export const groupsRoutes = (facade): Routes => ({
  'POST /api/groups': async request => {
    await facade.createGroup((await readJson(request)).name);
    return facade.state();
  },
  'POST /api/groups/invite': async request => {
    const { group_id: groupId, peer_id: peerId } = await readJson(request);
    return { invite: await facade.inviteToGroup(groupId, peerId) };
  },
  'POST /api/groups/remove': async request => {
    const { group_id: groupId, peer_id: peerId } = await readJson(request);
    await facade.removeFromGroup(groupId, peerId);
    return facade.state();
  },
  'POST /api/groups/join': async request => {
    await facade.joinGroup((await readJson(request)).invite);
    return facade.state();
  },
  'POST /api/groups/leave': async request => {
    await facade.leaveGroup((await readJson(request)).group_id);
    return facade.state();
  },
  'PUT /api/groups/models': async request => {
    const { group_id: groupId, shared_models: names } = await readJson(request);
    await facade.shareWithGroup(groupId, names);
    return facade.state();
  },
});
