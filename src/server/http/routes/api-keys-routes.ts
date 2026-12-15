// The API keys tag: keys for the keyed listener. A new key is in this answer and nowhere else, ever.
import { readJson } from '../read-json.ts';
import type { Routes } from './route.ts';

export const apiKeysRoutes = (facade): Routes => ({
  'POST /api/keys': async request => {
    const { name, limits } = await readJson(request);
    return facade.createApiKey(name, limits);
  },
  'POST /api/keys/revoke': async request => {
    await facade.revokeApiKey((await readJson(request)).id);
    return facade.state();
  },
});
