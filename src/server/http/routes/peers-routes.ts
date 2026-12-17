// The Peers tag: reaching a peer by the address its owner handed on. Each body is read, which is
// what keeps another website from posting here.
import { readJson } from '../read-json.ts';
import type { Routes } from './route.ts';

export const peersRoutes = (facade): Routes => ({
  'POST /api/peers/add': async request => {
    const { address } = await readJson(request);
    return facade.addPeer(address);
  },
});
