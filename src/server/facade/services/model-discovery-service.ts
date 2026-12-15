// Search across where models can be had: peers on the swarm, the local BitTorrent magnet index
// with its live DHT counts, and Hugging Face.
import { searchHfModels } from '../../models/hf-download.ts';
import { isRepoId } from '../../models/hf-snapshot.ts';
import { parseRawMagnet } from '../../transfer/torrent/torrent-index.ts';
import { allowsLiveDht } from '../../transfer/torrent/allows-live-dht.ts';

// Search across where models can be had: the live Sidecar P2P swarm, the local PirateFace
// BitTorrent magnet index (`torrentIndex`) with its live DHT counts, and Hugging Face.
export class ModelDiscoveryService {
  #settings;
  #registry;
  #network;
  #library;
  #torrentIndex;
  #hubUrl;

  constructor({ settings, registry, network, library, torrentIndex, hubUrl }) {
    this.#settings = settings;
    this.#registry = registry;
    this.#network = network;
    this.#library = library;
    this.#torrentIndex = torrentIndex;
    this.#hubUrl = hubUrl;
  }

  // Discovers available models across the live Sidecar P2P swarm, the local PirateFace BitTorrent
  // magnet index (~139k models), and Hugging Face — plus direct raw `magnet:?` link paste support.
  async discover({ query = '', format = 'all', source = 'all', sort = 'downloads', direction = 'desc', limit = 50, offset = 0, signal = null } = {}) {
    const cleanQuery = typeof query === 'string' ? query.trim() : '';
    const lowerQuery = cleanQuery.toLowerCase();
    const cleanSource = source === 'swarm' || source === 'hf' || source === 'pirateface' ? source : 'all';
    const cleanDir = direction === 'asc' ? 'asc' : 'desc';
    const globalSwarmSort = sort === 'seeders' || sort === 'leechers';
    const cleanOffset = Math.max(0, Number(offset) || 0);
    const pageLimit = Math.min(200, Math.max(1, Number(limit) || (cleanSource === 'pirateface' ? 100 : 50)));

    // Direct raw magnet:? paste support (just like uTorrent).
    const rawMagnet = parseRawMagnet(cleanQuery);
    if (rawMagnet) {
      const dht = this.#torrentIndex?.getDhtCount(rawMagnet.infohash) ?? null;
      if (this.#torrentIndex && allowsLiveDht(this.#settings, this.#torrentIndex)) {
        this.#torrentIndex.queueDhtScrape([rawMagnet.infohash]);
      }
      return {
        items: [{
          repo: null,
          name: rawMagnet.name,
          format: 'gguf',
          downloads: null,
          likes: null,
          gated: false,
          license: null,
          file_bytes: null,
          last_modified: null,
          swarm_peers: 0,
          swarm_downloadable: false,
          swarm_model_id: null,
          local: false,
          pirateface: {
            infohash: rawMagnet.infohash,
            magnet: rawMagnet.magnet,
            commit: null,
            build: null,
            seeders: dht?.seeders ?? null,
            leechers: dht?.leechers ?? null,
            raw_magnet: true,
          },
          seeders: dht?.seeders ?? null,
          leechers: dht?.leechers ?? null,
          dht_pending: Boolean(this.#torrentIndex?.isDhtPending(rawMagnet.infohash)),
        }],
        hf_error: null,
        pirateface: this.#torrentIndex?.indexStatus() ?? null,
      };
    }

    // Seamlessly query Mainline DHT & dial matching swarm seeders in the background on every search.
    if (cleanQuery && cleanSource !== 'hf' && cleanSource !== 'pirateface') {
      try {
        this.#network.findModel(cleanQuery);
      } catch {
        // Best-effort background lookup.
      }
    }

    const pfAttach = repo => {
      if (!repo || !this.#torrentIndex) return null;
      const entry = this.#torrentIndex.getEntry(repo);
      if (!entry) return null;
      const dht = this.#torrentIndex.getStoredDhtCount(entry.infohash);
      return {
        infohash: entry.infohash,
        magnet: entry.magnet,
        commit: entry.commit ?? null,
        build: entry.build ?? null,
        seeders: dht?.seeders ?? null,
        leechers: dht?.leechers ?? null,
      };
    };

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
          gated: false,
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
    const hfSort = globalSwarmSort ? 'downloads' : sort;
    // When sorting globally by Seeds or Leechers across the BitTorrent index, pull the top-seeded
    // models across ALL 138,887 entries directly instead of letting unseeded HF results crowd page 1.
    const skipHfPrefix = globalSwarmSort && cleanSource === 'pirateface';
    if (cleanOffset === 0 && cleanSource !== 'swarm' && !skipHfPrefix) {
      try {
        hfItems = await searchHfModels({
          query: cleanQuery,
          format,
          sort: hfSort,
          limit: cleanSource === 'pirateface' ? Math.max(pageLimit, 60) : pageLimit,
          hubUrl: this.#hubUrl,
          signal,
        });
      } catch (e) {
        if (cleanSource !== 'pirateface') hfError = e.message;
      }
    }

    // Quietly probe DHT for the top matching HF repositories so P2P seeders appear seamlessly.
    if (cleanSource !== 'hf' && cleanSource !== 'pirateface' && hfItems.length) {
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

    // Prepend any matching live Sidecar P2P swarm models so P2P-seeded models are always surfaced first.
    const matchesFilter = item => {
      if (format && format !== 'all' && item.format !== format && !(format === 'safetensors' && item.format === 'mlx')) return false;
      if (!lowerQuery) return true;
      return (item.repo ?? '').toLowerCase().includes(lowerQuery)
        || (item.name ?? '').toLowerCase().includes(lowerQuery)
        || (item.swarm_model_id ?? '').toLowerCase().includes(lowerQuery);
    };

    if (cleanOffset === 0 && cleanSource !== 'hf' && cleanSource !== 'pirateface') {
      for (const extra of swarmExtras) {
        if (matchesFilter(extra)) results.push(extra);
      }
    }

    const hfByRepo = new Map(hfItems.map(item => [item.repo.toLowerCase(), item]));
    if (cleanOffset === 0 && cleanSource !== 'hf' && cleanSource !== 'pirateface') {
      for (const [key, sw] of swarmByRepo) {
        if (!sw.swarm_downloadable) continue;
        const hf = hfByRepo.get(key);
        const merged = {
          repo: hf?.repo ?? sw.repo,
          name: hf?.repo ?? sw.name,
          format: hf?.format ?? sw.format,
          downloads: hf?.downloads ?? null,
          likes: hf?.likes ?? null,
          gated: hf?.gated ?? false,
          license: hf?.license ?? sw.license,
          file_bytes: sw.file_bytes,
          last_modified: hf?.last_modified ?? null,
          swarm_peers: sw.swarm_peers,
          swarm_downloadable: true,
          swarm_model_id: sw.swarm_model_id,
          local: localRepos.has(key) || localIds.has(sw.swarm_model_id),
          pirateface: pfAttach(hf?.repo ?? sw.repo),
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
      const pf = pfAttach(cleanQuery);
      if (cleanSource !== 'pirateface' || pf) {
        seenRepos.add(lowerQuery);
        results.push({
          repo: cleanQuery,
          name: cleanQuery,
          format: sw?.format ?? (lowerQuery.includes('gguf') ? 'gguf' : lowerQuery.startsWith('mlx-community/') ? 'mlx' : 'safetensors'),
          downloads: null,
          likes: null,
          gated: false,
          license: sw?.license ?? null,
          file_bytes: sw?.file_bytes ?? null,
          last_modified: null,
          swarm_peers: sw?.swarm_peers ?? 0,
          swarm_downloadable: Boolean(sw?.swarm_downloadable),
          swarm_model_id: sw?.swarm_model_id ?? null,
          local: localRepos.has(lowerQuery),
          pirateface: pf,
        });
      }
    }

    if (cleanOffset === 0 && cleanSource !== 'swarm') {
      for (const hf of hfItems) {
        const key = hf.repo.toLowerCase();
        if (seenRepos.has(key)) continue;
        const pf = pfAttach(hf.repo);
        // When filtering to BitTorrent-only, surface only popular models that are verified in the local 139K BitTorrent index.
        if (cleanSource === 'pirateface' && !pf) continue;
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
          pirateface: pf,
        });
      }
    }

    // Paginate through ALL matching entries in the local 139K BitTorrent magnet index.
    // When sorting by Seeds or Leechers, searchPage ranks globally across ALL 138,887 entries first!
    let totalMatches = results.length;
    let hasMore = false;
    let nextOffset = cleanOffset;
    if (this.#torrentIndex && (cleanSource === 'pirateface' || cleanSource === 'all')) {
      const needed = cleanOffset === 0 && !globalSwarmSort ? Math.max(0, pageLimit - results.length) : pageLimit;
      const page = this.#torrentIndex.searchPage({
        query: cleanQuery,
        format,
        sort: globalSwarmSort ? sort : null,
        direction: cleanDir,
        limit: Math.max(needed + 40, pageLimit),
        offset: cleanOffset,
      });
      totalMatches = Math.max(results.length, page.total);
      let consumed = 0;
      if (needed > 0) {
        for (const item of page.items) {
          consumed++;
          const key = item.repo.toLowerCase();
          if (seenRepos.has(key)) continue;
          seenRepos.add(key);
          const sw = swarmByRepo.get(key);
          results.push({
            ...item,
            swarm_peers: sw?.swarm_peers ?? 0,
            swarm_downloadable: Boolean(sw?.swarm_downloadable),
            swarm_model_id: sw?.swarm_model_id ?? null,
            local: localRepos.has(key) || (sw?.swarm_model_id ? localIds.has(sw.swarm_model_id) : false),
          });
          if (!globalSwarmSort && results.length >= pageLimit) break;
          if (globalSwarmSort && consumed >= pageLimit) break;
        }
      }
      nextOffset = cleanOffset + consumed;
      hasMore = nextOffset < page.total;
    }

    // Queue 100% P2P Mainline BitTorrent DHT (BEP-33) scrapes in the background for ALL
    // returned BitTorrent infohashes — zero HTTP calls to pirateface.co, non-blocking, and
    // streamed live into the UI via SSE `/api/events` as DHT nodes reply.
    if (this.#torrentIndex && allowsLiveDht(this.#settings, this.#torrentIndex)) {
      const hashes = results
        .map(item => item.pirateface?.infohash)
        .filter(Boolean);
      if (hashes.length > 0) {
        this.#torrentIndex.queueDhtScrape(hashes, cleanOffset === 0 ? { replace: true } : { append: true });
      }
    }

    for (const item of results) {
      const hash = item.pirateface?.infohash ?? null;
      const dht = hash ? this.#torrentIndex?.getStoredDhtCount(hash) : null;
      if (dht && item.pirateface) {
        item.pirateface.seeders = dht.seeders;
        item.pirateface.leechers = dht.leechers;
      }
      const btSeeders = typeof item.pirateface?.seeders === 'number' ? item.pirateface.seeders : null;
      const btLeechers = typeof item.pirateface?.leechers === 'number' ? item.pirateface.leechers : null;
      const swarmPeers = item.swarm_downloadable ? (item.swarm_peers || 0) : 0;
      item.seeders = (btSeeders !== null || swarmPeers > 0) ? (btSeeders ?? 0) + swarmPeers : null;
      item.leechers = btLeechers;
      item.dht_pending = Boolean(hash && this.#torrentIndex?.isDhtPending(hash));
    }

    if (globalSwarmSort) {
      const field = sort;
      const secondary = field === 'seeders' ? 'leechers' : 'seeders';
      const dir = cleanDir === 'asc' ? 1 : -1;
      results.sort((a, b) => {
        const av = typeof a[field] === 'number' ? a[field] : null;
        const bv = typeof b[field] === 'number' ? b[field] : null;
        if (av === null && bv === null) return (b.downloads ?? 0) - (a.downloads ?? 0);
        if (av === null) return 1;
        if (bv === null) return -1;
        if (av !== bv) return (av - bv) * dir;
        const as = typeof a[secondary] === 'number' ? a[secondary] : -1;
        const bs = typeof b[secondary] === 'number' ? b[secondary] : -1;
        if (as !== bs) return (as - bs) * dir;
        return (b.downloads ?? 0) - (a.downloads ?? 0);
      });
      if (cleanOffset === 0 && results.length > pageLimit) results.length = pageLimit;
    }

    return {
      items: results,
      total: totalMatches,
      has_more: hasMore,
      offset: cleanOffset,
      next_offset: nextOffset,
      limit: pageLimit,
      hf_error: hfError,
      pirateface: this.#torrentIndex?.indexStatus() ?? null,
    };
  }
}
