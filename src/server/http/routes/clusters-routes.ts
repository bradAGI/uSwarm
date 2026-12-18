// The Clusters tag: running one model across the owner's own machines, as a llama.cpp RPC cluster
// or a GPU pipeline. Each body is read, which is what keeps another website from posting here.
import { HttpError } from '../http-error.ts';
import { readJson } from '../read-json.ts';
import { SECURITY_HEADERS } from '../send-json.ts';
import type { Routes } from './route.ts';

export const clustersRoutes = (facade): Routes => ({
  'POST /api/cluster/pairing': async request => {
    await readJson(request);
    return facade.openClusterPairing();
  },
  'POST /api/cluster/pair': async request => {
    const { peer_id: peerId, code } = await readJson(request);
    if (typeof peerId !== 'string' || typeof code !== 'string') throw new HttpError(400, 'invalid_request', 'peer_id and code must be strings');
    return facade.pairClusterMachine(peerId, code);
  },
  'POST /api/cluster/start': async request => {
    await readJson(request);
    return facade.startClusterEngine();
  },
  'POST /api/cluster/stop': async request => {
    await readJson(request);
    return facade.stopClusterEngine();
  },
  'POST /api/pipeline/start': async request => facade.startPipeline(await readJson(request)),
  'POST /api/pipeline/stop': async request => {
    await readJson(request);
    return facade.stopPipeline();
  },
  'POST /api/pipeline/env/install': async request => {
    await readJson(request);
    return facade.installPipelineEnv();
  },
  'POST /api/pipeline/env/uninstall': async request => {
    await readJson(request);
    return facade.uninstallPipelineEnv();
  },
  // The pool's whole log, offered as a text file to keep.
  'GET /api/pipeline/log': (request, response) => {
    const text = facade.pipelineLog();
    response.writeHead(200, {
      'Content-Type': 'text/plain; charset=utf-8',
      'Content-Disposition': 'attachment; filename="uswarm-gpu-pool-log.txt"',
      'Cache-Control': 'no-store',
      'X-Frame-Options': 'DENY',
      ...SECURITY_HEADERS,
    }).end(text);
  },
  'POST /api/pipeline/shards/clear': async request => {
    const body = await readJson(request);
    const repo = typeof body?.repo === 'string' ? body.repo : null;
    return facade.clearShardCache(repo);
  },
});
