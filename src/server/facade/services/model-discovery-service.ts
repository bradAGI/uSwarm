// Search across where models can be had: peers on the µSwarm P2P network and Hugging Face.
import { searchHfModels } from '../../models/hf-download.ts';
import { isRepoId } from '../../models/hf-snapshot.ts';

export class ModelDiscoveryService {
  #registry;
  #network;
  #library;
  #hubUrl;

  constructor({ registry, network, library, hubUrl }) {
    this.#registry = registry;
    this.#network = network;
    this.#library = library;
    this.#hubUrl = hubUrl;
  }

  async discover({ query = '', format = 'all', source = 'all', sort = 'downloads', limit = 50, offset = 0, signal = null } = {}) {
    const cleanQuery = typeof query === 'string' ? query.trim() : '';
    const lowerQuery = cleanQuery.toLowerCase();
    const cleanSource = source === 'swarm' || source === 'hf' ? source : 'all';
    const cleanOffset = Math.max(0, Number(offset) || 0);
    const pageLimit = Math.min(200, Math.max(1, Number(limit) || 50));

    // Query Mainline DHT & dial matching swarm seeders in the background on every search.
    if (cleanQuery && cleanSource !== 'hf') {
      try {
        this.#network.findModel(cleanQuery);
      } catch {
        // Best-effort background lookup.
      }
    }

    const localRepos = new Set();
    const localIds = new Set();
    for (const m of [...this.#registry.models(), ...(this.#library?.models() ?? [])]) {
      localIds.add(m.model_id);
      for (const r of [m.facts?.repository, m.facts?.converted_from, m.name]) {
        if (typeof r === 'string' && isRepoId(r)) localRepos.add(r.toLowerCase());
      }
    }

    const swarmByRepo = new Map();
    const swarmExtras = [];
    const registerSwarm = (m, downloadable) => {
      const repo = [m.repository, m.converted_from, m.name].find(r => typeof r === 'string' && isRepoId(r)) ?? null;
      const peers = downloadable
        ? Math.max(1, (m.offers ?? []).filter(o => o.downloadable).length || (m.seeders ?? 0) || 1)
        : (m.peers ?? 0);
      if (repo) {
        const key = repo.toLowerCase();
        const prev = swarmByRepo.get(key);
        if (!prev || (!prev.swarm_downloadable && downloadable) || peers > prev.swarm_peers) {
          swarmByRepo.set(key, {
            repo,
            swarm_peers: peers,
            swarm_downloadable: downloadable,
            swarm_model_id: m.model_id,
            format: m.format || (m.fingerprint?.kind === 'hf-revision' ? 'mlx' : 'other'),
            license: m.license ?? null,
            file_bytes: m.file_bytes ?? null,
            name: m.declared_name ?? m.name ?? repo,
          });
        }
      } else if (downloadable) {
        swarmExtras.push({
          repo: null,
          name: m.declared_name ?? m.name ?? m.model_id.slice(0, 12),
          format: m.format || 'gguf',
          downloads: null,
          likes: null,
          gated: null,
          license: m.license ?? null,
          file_bytes: m.file_bytes ?? null,
          swarm_peers: peers,
          swarm_downloadable: true,
          swarm_model_id: m.model_id,
          local: localIds.has(m.model_id),
        });
      }
    };
    for (const m of this.#network.models()) registerSwarm(m, Boolean(m.downloadable));
    for (const m of this.#network.swarmModels()) registerSwarm(m, true);

    let hfItems = [];
    let hfError = null;
    if (cleanOffset === 0 && cleanSource !== 'swarm') {
      try {
        hfItems = await searchHfModels({
          query: cleanQuery,
          format,
          sort,
          limit: pageLimit,
          hubUrl: this.#hubUrl,
          signal,
        });
      } catch (e) {
        hfError = e.message;
      }
    }

    if (cleanSource !== 'hf' && hfItems.length) {
      for (const item of hfItems.slice(0, 5)) {
        try {
          this.#network.findModel(item.repo);
        } catch {
          // Best-effort background lookup.
        }
      }
    }

    const seenRepos = new Set();
    const results = [];

    const matchesFilter = item => {
      if (format && format !== 'all' && item.format !== format && !(format === 'safetensors' && item.format === 'mlx')) return false;
      if (!lowerQuery) return true;
      return (item.repo ?? '').toLowerCase().includes(lowerQuery)
        || (item.name ?? '').toLowerCase().includes(lowerQuery)
        || (item.swarm_model_id ?? '').toLowerCase().includes(lowerQuery);
    };

    if (cleanOffset === 0 && cleanSource !== 'hf') {
      for (const extra of swarmExtras) {
        if (matchesFilter(extra)) results.push(extra);
      }
    }

    const hfByRepo = new Map(hfItems.map(item => [item.repo.toLowerCase(), item]));
    if (cleanOffset === 0 && cleanSource !== 'hf') {
      for (const [key, sw] of swarmByRepo) {
        if (!sw.swarm_downloadable) continue;
        const hf = hfByRepo.get(key);
        const merged = {
          repo: hf?.repo ?? sw.repo,
          name: hf?.repo ?? sw.name,
          format: hf?.format ?? sw.format,
          downloads: hf?.downloads ?? null,
          likes: hf?.likes ?? null,
          gated: hf?.gated ?? null,
          license: hf?.license ?? sw.license,
          file_bytes: sw.file_bytes,
          last_modified: hf?.last_modified ?? null,
          pipeline_tag: hf?.pipeline_tag ?? null,
          swarm_peers: sw.swarm_peers,
          swarm_downloadable: true,
          swarm_model_id: sw.swarm_model_id,
          local: localRepos.has(key) || localIds.has(sw.swarm_model_id),
        };
        if (matchesFilter(merged)) {
          seenRepos.add(key);
          results.push(merged);
        }
      }
    }

    // If the user typed an exact org/repo id not yet in results, surface it directly for inspection.
    if (cleanOffset === 0 && cleanSource !== 'swarm' && cleanQuery.includes('/') && isRepoId(cleanQuery) && !seenRepos.has(lowerQuery) && !hfByRepo.has(lowerQuery)) {
      const sw = swarmByRepo.get(lowerQuery);
      seenRepos.add(lowerQuery);
      results.push({
        repo: cleanQuery,
        name: cleanQuery,
        format: sw?.format ?? (lowerQuery.includes('gguf') ? 'gguf' : lowerQuery.startsWith('mlx-community/') ? 'mlx' : 'safetensors'),
        downloads: null,
        likes: null,
        gated: null,
        license: sw?.license ?? null,
        file_bytes: sw?.file_bytes ?? null,
        last_modified: null,
        swarm_peers: sw?.swarm_peers ?? 0,
        swarm_downloadable: Boolean(sw?.swarm_downloadable),
        swarm_model_id: sw?.swarm_model_id ?? null,
        local: localRepos.has(lowerQuery),
      });
    }

    if (cleanOffset === 0 && cleanSource !== 'swarm') {
      for (const hf of hfItems) {
        const key = hf.repo.toLowerCase();
        if (seenRepos.has(key)) continue;
        seenRepos.add(key);
        const sw = swarmByRepo.get(key);
        results.push({
          ...hf,
          name: hf.repo,
          file_bytes: sw?.file_bytes ?? null,
          swarm_peers: sw?.swarm_peers ?? 0,
          swarm_downloadable: Boolean(sw?.swarm_downloadable),
          swarm_model_id: sw?.swarm_model_id ?? null,
          local: localRepos.has(key) || (sw?.swarm_model_id ? localIds.has(sw.swarm_model_id) : false),
        });
      }
    }

    return {
      items: results,
      total: results.length,
      has_more: false,
      offset: cleanOffset,
      next_offset: cleanOffset + results.length,
      limit: pageLimit,
      hf_error: hfError,
    };
  }
}
