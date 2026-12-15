// The Managed engine tag: an on-demand llama-server the node owns (download, start on a local
// GGUF, stop). Each body is read, which is what keeps another website from posting here.
import { HttpError } from '../http-error.ts';
import { readJson } from '../read-json.ts';
import type { Routes } from './route.ts';

export const managedEngineRoutes = (facade): Routes => ({
  'POST /api/managed-engine/install': async request => {
    await readJson(request);
    return facade.installManagedEngine();
  },
  'POST /api/managed-engine/start': async request => {
    const { model_path: modelPath } = await readJson(request);
    if (modelPath !== undefined && modelPath !== null && typeof modelPath !== 'string') {
      throw new HttpError(400, 'invalid_request', 'model_path must be a string');
    }
    return facade.startManagedEngine(modelPath ?? null);
  },
  'POST /api/managed-engine/stop': async request => {
    await readJson(request);
    return facade.stopManagedEngine();
  },
  'POST /api/managed-engine/cancel': async request => {
    await readJson(request);
    return facade.cancelManagedEngineInstall();
  },
  'POST /api/managed-engine/uninstall': async request => {
    await readJson(request);
    return facade.uninstallManagedEngine();
  },
});
