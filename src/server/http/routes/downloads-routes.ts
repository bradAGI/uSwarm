// The Downloads tag: direct P2P model file downloads over iroh QUIC, swarm-wide DHT/Nostr lookup,
// Hugging Face pulls and HTTPS web-seed fallback, search, and the models already on disk.
import { readJson } from '../read-json.ts';
import type { Routes } from './route.ts';

export const downloadsRoutes = (facade): Routes => ({
  'POST /api/models/download': async request => {
    const body = await readJson(request);
    return facade.downloadModel(body.model_id, { allowHfFallback: body.allow_hf_fallback === true });
  },
  'POST /api/models/download/cancel': async request => facade.cancelDownload((await readJson(request)).model_id),
  'POST /api/models/download/dismiss': async request => facade.dismissDownload((await readJson(request)).model_id),
  'POST /api/models/download/pause': async request => facade.pauseDownload((await readJson(request)).model_id),
  'POST /api/models/download/resume': async request => facade.resumeDownload((await readJson(request)).model_id),
  'POST /api/models/reveal': async request => facade.revealModel((await readJson(request)).model_id),
  'GET /api/models/card': (request, response, url) => facade.modelCard(url.searchParams.get('model_id') ?? ''),
  'POST /api/models/delete': async request => {
    const body = await readJson(request);
    return facade.deleteLocalModel({
      modelId: typeof body.model_id === 'string' ? body.model_id : null,
      path: typeof body.path === 'string' ? body.path : null,
    });
  },
  'POST /api/models/find': async request => facade.findModel((await readJson(request)).query),
  'GET /api/models/discover': (request, response, url) => {
    const source = url.searchParams.get('source') ?? 'all';
    const parsedLimit = Number.parseInt(url.searchParams.get('limit') ?? '50', 10) || 50;
    const offset = Math.max(0, Number.parseInt(url.searchParams.get('offset') ?? '0', 10) || 0);
    return facade.discoverModels({
      query: url.searchParams.get('q') ?? '',
      format: url.searchParams.get('format') ?? 'all',
      source,
      sort: url.searchParams.get('sort') ?? 'downloads',
      direction: url.searchParams.get('dir') === 'asc' ? 'asc' : 'desc',
      limit: Math.min(200, Math.max(1, parsedLimit)),
      offset,
    });
  },
  'GET /api/models/hf-files': (request, response, url) => {
    const repo = url.searchParams.get('repo') ?? '';
    const revision = url.searchParams.get('revision') ?? 'main';
    return facade.listHfFiles(repo, revision);
  },
  'POST /api/models/pull-hf': async request => {
    const body = await readJson(request);
    return facade.pullFromHuggingFace({
      repo: body.repo,
      revision: body.revision,
      file: body.file,
      autoStart: Boolean(body.auto_start),
      autoShare: Boolean(body.auto_share),
    });
  },
  'GET /api/local-models': () => facade.localModels(),
});
