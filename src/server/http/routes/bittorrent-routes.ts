// The BitTorrent tag: the magnet index synced over the Mainline DHT, and WebTorrent downloads that
// use Hugging Face as a web seed. `/api/pirateface/*` are the older names of `/api/bt-index/*`.
import { readJson } from '../read-json.ts';
import type { Routes } from './route.ts';

export function bittorrentRoutes(facade): Routes {
  const sync = async request => facade.syncPirateFace({ force: (await readJson(request)).force !== false });
  const download = async request => {
    const body = await readJson(request);
    return facade.downloadPirateFace({
      repo: typeof body.repo === 'string' ? body.repo : null,
      magnet: typeof body.magnet === 'string' ? body.magnet : null,
      filename: typeof body.filename === 'string' ? body.filename : null,
    });
  };
  return {
    'POST /api/bt-index/sync': sync,
    'POST /api/bt-index/download': download,
    'POST /api/pirateface/sync': sync,
    'POST /api/pirateface/download': download,
  };
}
