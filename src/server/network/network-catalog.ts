// The network's models as peers' catalogs describe them: each entry checked against its own id,
// and a model shown by what most of its providers claim.
import { cheaperFirst, farAboveTypical, median, typicalPrice } from '../../shared/economy/pricing.ts';
import { CAPABILITIES } from '../../shared/protocol/protocol.ts';
import { SAMPLING_PARAMETERS } from '../../shared/protocol/inference-request.ts';
import { firstTokenMs, successRate, tokensPerSecond } from '../../shared/economy/provider-score.ts';
import { termsOf } from '../models/license-terms.ts';

// The facts of a model that travel in a catalog entry.
export const ADVERTISED_FACTS = ['parameters', 'bits_per_weight', 'quantization', 'format', 'converted_from', 'source_stated', 'repository', 'file_bytes', 'active_bytes', 'context_length', 'declared_name'];
// Ollama pulls a model by the name it lists it under, so for a model read through Ollama that name is how others get it.
export const OLLAMA_SOURCE = 'ollama';

// What a license id a catalog names allows: its name, sharing and paid serving, all unknown for an id nobody has read.
export function licenseTermsOf(key) {
  const { license, sharing, paid_serving } = termsOf({ id: key });
  return { license, sharing, paid_serving };
}

// What most of the peers serving a model say of it, for a model this node does not hold:
// the middle figure, or the commonest wording, a claim of several parts counted by all of them.
// Null when none of them says.
function commonClaim(claims) {
  const made = claims.filter(claim => claim !== null);
  if (!made.length) return null;
  if (typeof made[0] === 'number') return median(made);
  const uses = new Map();
  for (const claim of made) {
    const key = typeof claim === 'object' ? JSON.stringify(claim) : claim;
    uses.set(key, { claim, count: (uses.get(key)?.count ?? 0) + 1 });
  }
  return [...uses].sort(([a, usesA], [b, usesB]) => usesB.count - usesA.count || (a < b ? -1 : 1))[0][1].claim;
}

// What observations (src/shared/economy/provider-score.ts) say of how a peer answered: the share it answered,
// how fast it wrote and how long it took to start, each null before it was asked.
export function recordOf(seen) {
  return { success_rate: successRate(seen), tokens_per_second: tokensPerSecond(seen), first_token_ms: firstTokenMs(seen) };
}

// Models peers serve, one per exact model, most widely served first: how many peers
// serve it, the lowest and the typical price among them (`cheaperFirst` and `typicalPrice`
// in src/shared/economy/pricing.ts), and every peer's own offer, cheapest first, with that peer's standing
// here and how it answered this node for that model (`recordOf`). What is said of the model itself (its names, size, license and fingerprint) is what
// those peers claim, never something this node checked. `sessions` holds one session per peer.
// One exact model peers serve, as `networkModels` lists it. The facts are its providers' commonest claim.
export interface NetworkModel {
  model_id: string;
  fingerprint: { kind: string; value: string } | null;
  verified: boolean;
  name: string | null;
  parameters?: any;
  bits_per_weight?: any;
  quantization?: any;
  format?: any;
  converted_from?: any;
  source_stated?: any;
  repository?: any;
  file_bytes?: any;
  active_bytes?: any;
  context_length?: any;
  declared_name?: any;
  license?: any;
  ollama_tag?: string | null;
  license_terms: { license: any; sharing: any; paid_serving: any };
  answered: number;
  capabilities: string[];
  sampling: string[];
  downloadable: boolean;
  peers: number;
  price: { input: number; output: number };
  typical_price: { input: number; output: number } | null;
  offers: any[];
}

export function networkModels(sessions, { accounting, memory, spotChecks }): NetworkModel[] {
  const byId = new Map();
  for (const session of sessions) {
    for (const model of session.models) {
      if (!byId.has(model.model_id)) byId.set(model.model_id, []);
      byId.get(model.model_id).push({ session, model });
    }
  }
  return [...byId.values()].map((served): NetworkModel => {
    const [{ model: { model_id, fingerprint, verified } }] = served;
    const claimed = field => commonClaim(served.map(({ model }) => model[field]));
    const prices = served.map(({ model }) => model.price);
    const typical = typicalPrice(prices);
    return {
      model_id,
      fingerprint,
      verified,
      name: claimed('name'),
      ...Object.fromEntries([...ADVERTISED_FACTS, 'license', 'ollama_tag'].map(field => [field, claimed(field)])),
      // What the license its peers name allows, read from the terms this node knows by that license's id.
      license_terms: licenseTermsOf(claimed('license')),
      // Answers to requests for it on the receipts this node holds: how much it is used, as far as this node can tell.
      answered: accounting.answered(model_id),
      // What at least one of them says it does with the model.
      capabilities: CAPABILITIES.filter(capability => served.some(({ model }) => model.capabilities.includes(capability))),
      // What every one of them says its engine honors: any of them may answer, and each engine reads its own.
      sampling: SAMPLING_PARAMETERS.filter(field => served.every(({ model }) => model.sampling.includes(field))),
      downloadable: served.some(({ model }) => model.downloadable && Boolean(model.fingerprint?.kind)),
      peers: served.length,
      price: [...prices].sort(cheaperFirst)[0],
      typical_price: typical,
      offers: served.map(({ session, model }) => ({
        peer_id: session.remotePeerId,
        nickname: session.nickname,
        price: model.price,
        loaded: model.loaded,
        downloadable: Boolean(model.downloadable && model.fingerprint?.kind),
        far_above_typical: farAboveTypical(model.price, typical),
        standing: accounting.account(session.remotePeerId).standing,
        ...recordOf(memory.observations(session.remotePeerId, model_id)),
        checks: spotChecks.of(session.remotePeerId, model_id),
      })).sort((a, b) => cheaperFirst(a.price, b.price)),
    };
  }).sort((a, b) => b.peers - a.peers || (a.model_id < b.model_id ? -1 : 1));
}
