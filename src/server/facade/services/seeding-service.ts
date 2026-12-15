// What the owner set about seeding model files over BitTorrent: models not to seed, per-model
// speed limits, and the list of local models seeded.
import { join } from 'node:path';

import { mayShare } from '../../models/licenses.ts';
import { isUnseeded } from '../../models/is-unseeded.ts';

// What the owner set about seeding model files over BitTorrent: models not to seed, per-model
// speed limits, and the list of local models the BitTorrent engine (`torrentIndex`) seeds.
export class SeedingService {
  #settings;
  #registry;
  #library;
  #licenses;
  #torrentIndex;

  constructor({ settings, registry, library, licenses, torrentIndex }) {
    this.#settings = settings;
    this.#registry = registry;
    this.#library = library;
    this.#licenses = licenses;
    this.#torrentIndex = torrentIndex;
  }

  torrentLimitOf(model) {
    const map = this.#settings.get('torrent_limits') ?? {};
    const keys = [model?.name, model?.facts?.repository, model?.facts?.converted_from].filter(Boolean).map(v => String(v).toLowerCase());
    for (const [k, v] of Object.entries(map) as [string, any][]) {
      if (keys.includes(String(k).toLowerCase()) && v && typeof v === 'object') {
        return {
          upload_bps: v.upload_bps ?? null,
          download_bps: v.download_bps ?? null,
        };
      }
    }
    return { upload_bps: null, download_bps: null };
  }

  isModelUnseeded(model) {
    return isUnseeded(this.#settings.get('unseeded_models') ?? [], model);
  }

  syncBitTorrentSeeds() {
    if (!this.#torrentIndex) return;
    const baseDir = this.#library?.modelsDir?.() ?? null;
    const seen = new Set();
    const localModels = [];
    const add = m => {
      const repo = m.facts?.repository || m.facts?.converted_from || null;
      const path = m.facts?.source?.path || (baseDir && m.name ? join(baseDir, m.name) : null);
      if (!repo || !path) return;
      const key = `${repo.toLowerCase()}::${path}`;
      if (seen.has(key)) return;
      seen.add(key);
      localModels.push({
        name: m.name,
        repo,
        path,
        shareable: mayShare(this.#licenses(m)),
        unseeded: this.isModelUnseeded(m),
      });
    };
    for (const m of this.#library?.models() ?? []) add(m);
    for (const m of this.#registry.models()) add(m);
    this.#torrentIndex.syncSeeding(localModels).catch(() => {});
  }
}
