// The Managed engine tag: an on-demand llama-server the node owns (download, start on a local
// GGUF, stop). Each body is read, which is what keeps another website from posting here.
import { HttpError } from '../http-error.ts';
import { readJson } from '../read-json.ts';
import type { Routes } from './route.ts';
import { MAX_MANAGED_CTX_SIZE, MAX_MANAGED_GPU_LAYERS } from '../../config/settings-store.ts';

export const managedEngineRoutes = (facade): Routes => ({
  'POST /api/managed-engine/install': async request => {
    await readJson(request);
    return facade.installManagedEngine();
  },
  'POST /api/managed-engine/start': async request => {
    const { model_path: modelPath, ctx_size: ctxSize, gpu_layers: gpuLayers } = await readJson(request);
    if (modelPath !== undefined && modelPath !== null && typeof modelPath !== 'string') {
      throw new HttpError(400, 'invalid_request', 'model_path must be a string');
    }
    if (ctxSize !== undefined && !(Number.isInteger(ctxSize) && ctxSize >= 0 && ctxSize <= MAX_MANAGED_CTX_SIZE)) {
      throw new HttpError(400, 'invalid_request', `ctx_size must be a whole number of tokens up to ${MAX_MANAGED_CTX_SIZE}, or 0 for the model's own`);
    }
    if (gpuLayers !== undefined && !(Number.isInteger(gpuLayers) && gpuLayers >= -1 && gpuLayers <= MAX_MANAGED_GPU_LAYERS)) {
      throw new HttpError(400, 'invalid_request', `gpu_layers must be a whole number from -1 to ${MAX_MANAGED_GPU_LAYERS}`);
    }
    return facade.startManagedEngine(modelPath ?? null, {
      ...(ctxSize !== undefined && { ctxSize }),
      ...(gpuLayers !== undefined && { gpuLayers }),
    });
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
