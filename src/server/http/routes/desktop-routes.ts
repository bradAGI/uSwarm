// The Desktop tag: auto-updates, the native file picker, and links the operating system hands over.
import { HttpError } from '../http-error.ts';
import { readJson } from '../read-json.ts';
import type { Routes } from './route.ts';

export const desktopRoutes = (facade): Routes => ({
  'POST /api/updates/check': async request => {
    await readJson(request);
    return facade.checkForUpdates();
  },
  'POST /api/updates/install': async request => {
    await readJson(request);
    return facade.installUpdate();
  },
  'POST /api/dialog/pick': async request => {
    const body = await readJson(request);
    const kind = body.kind === 'file' ? 'file' : 'directory';
    const title = typeof body.title === 'string' ? body.title : '';
    const defaultPath = typeof body.default_path === 'string' ? body.default_path : '';
    const extensions = Array.isArray(body.extensions) ? body.extensions : [];
    return facade.pickPath({ kind, title, defaultPath, extensions });
  },
  'POST /api/external-link': async request => {
    const body = await readJson(request);
    if (typeof body.url !== 'string') throw new HttpError(400, 'invalid_request', 'url must be a string');
    return facade.receiveExternalLink(body.url);
  },
  'DELETE /api/external-link': (request, response, url) => facade.clearExternalLink(url.searchParams.get('id') || null),
});
