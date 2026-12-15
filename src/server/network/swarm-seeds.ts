// Models seeded across the public swarm, as Nostr seed announcements tell of them, and the dials
// and DHT lookups that reach their seeders.
import { licenseTermsOf } from './network-catalog.ts';

// The most publishers whose seed listings are kept at once; the oldest is dropped past it.
const MAX_SEED_PUBLISHERS = 128;

// Models seeded across the public swarm, as Nostr seed announcements tell of them, peers this
// node is not connected to included, and the dialing and DHT lookups that reach their seeders.
// `swarm()` is the swarm this node is in, or null while it is in none; `changed` is called when
// the listings change.
export class SwarmSeeds {
  #swarm;
  #changed;
  // Swarm-wide seed listings received from Nostr relays, keyed by publisher pubkey.
  #listings = new Map(); // pubkey -> { addr, models, expires_at }

  constructor({ swarm, changed }) {
    this.#swarm = swarm;
    this.#changed = changed;
  }

  record(listing) {
    const now = Date.now();
    for (const [k, v] of this.#listings) if (v.expires_at <= now) this.#listings.delete(k);
    this.#listings.delete(listing.pubkey);
    if (listing.models.length) {
      this.#listings.set(listing.pubkey, listing);
      if (this.#listings.size > MAX_SEED_PUBLISHERS) this.#listings.delete(this.#listings.keys().next().value);
    }
    this.#changed();
  }

  // Models discovered across the public Sidecar swarm via Nostr seed announcements (including unconnected peers).
  models() {
    const now = Date.now();
    const byId = new Map();
    for (const [pubkey, entry] of this.#listings) {
      if (entry.expires_at <= now) {
        this.#listings.delete(pubkey);
        continue;
      }
      for (const model of entry.models) {
        let agg = byId.get(model.model_id);
        if (!agg) {
          agg = { ...model, verified: true, downloadable: true, seeders: 0, tickets: [], license_terms: licenseTermsOf(model.license) };
          byId.set(model.model_id, agg);
        }
        agg.seeders++;
        if (agg.tickets.length < 8 && !agg.tickets.includes(entry.addr)) agg.tickets.push(entry.addr);
      }
    }
    return [...byId.values()].sort((a, b) => b.seeders - a.seeders || (a.model_id < b.model_id ? -1 : 1));
  }

  // Dials any known Nostr seeders for `modelId` and triggers an on-demand Mainline DHT lookup.
  dialSeedersFor(modelId) {
    let dialed = 0;
    const entry = this.models().find(m => m.model_id === modelId);
    for (const ticket of entry?.tickets ?? []) {
      if (this.#swarm()?.dialAddress(ticket, 'swarm')) dialed++;
    }
    const dhtQueried = Boolean(this.#swarm()?.lookupModel(modelId));
    if (entry?.repository) this.#swarm()?.lookupModel(entry.repository);
    return { dialed, dht_queried: dhtQueried };
  }

  // Searches the Mainline DHT for `query` (exact model_id or repo/name) and dials any matching Nostr swarm seeders.
  findModel(query) {
    const cleaned = typeof query === 'string' ? query.trim() : '';
    if (!cleaned) return { dialed: 0, dht_queried: false };
    const lower = cleaned.toLowerCase();
    let dialed = 0;
    for (const model of this.models()) {
      const hay = [model.model_id, model.name, model.repository, model.converted_from, model.declared_name].filter(Boolean).join(' ').toLowerCase();
      if (!hay.includes(lower)) continue;
      for (const ticket of model.tickets) {
        if (this.#swarm()?.dialAddress(ticket, 'swarm')) dialed++;
      }
    }
    const dhtQueried = Boolean(this.#swarm()?.lookupModel(cleaned));
    return { dialed, dht_queried: dhtQueried };
  }
}
