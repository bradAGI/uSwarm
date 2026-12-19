// The Settings tag: settings, the engines the node talks to, and pausing or resuming serving peers.
// A body that says nothing is still read: that is what keeps another website from posting here.
import { readJson } from '../read-json.ts';
import type { Routes } from './route.ts';

export const settingsRoutes = (facade): Routes => ({
  'PUT /api/settings': async request => {
    await facade.updateSettingsOverApi(await readJson(request));
    return facade.state();
  },
  'GET /api/settings/defaults': () => facade.defaultSettings(),
  'GET /api/engines': request => facade.detectEngines(request.socket.localPort),
  'POST /api/refresh': async request => {
    await readJson(request);
    await facade.refreshEngines();
    return facade.state();
  },
  'POST /api/sharing/toggle': async request => {
    await readJson(request);
    facade.toggleSharing();
    return facade.state();
  },
});
