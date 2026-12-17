// What this node offers peers of its own models and at what price: who is offered which model,
// the catalog sent to each, and the price demand moves.
import { basePrice, boundedMultiplier, postedPrice, samePrice, steppedMultiplier, suggestedPrice } from '../../shared/economy/pricing.ts';
import { CAPABILITIES } from '../../shared/protocol/protocol.ts';
import { SERVICES } from '../../shared/models/model-status.ts';
import { publicName, thinks } from '../engines/engine-registry.ts';
import { licenseKey } from '../models/license-terms.ts';
import { mayShare, maySharePublicly } from '../models/licenses.ts';
import { isUnseeded } from '../models/is-unseeded.ts';
import { ADVERTISED_FACTS, OLLAMA_SOURCE } from './network-catalog.ts';

// What this node offers peers of its own models, and at what price: which models each peer is
// offered (publicly shared ones while this node is public, and those shared with each group the
// two have in common), what peers may do with them, the files it seeds, the catalog it sends,
// and the price demand moves. It holds no connection: a session is read only for its peer id.
export class ModelOffers {
  #settings;
  #registry;
  #licenses;
  #groups;
  #library;
  #facts;
  #memory;
  #loaded;
  #isRemoteBridge;

  constructor({ settings, registry, licenses, groups, library, facts, memory, loaded, isRemoteBridge = (_url: string) => false }) {
    this.#settings = settings;
    this.#registry = registry;
    this.#licenses = licenses;
    this.#groups = groups;
    this.#library = library;
    this.#facts = facts;
    this.#memory = memory;
    this.#loaded = loaded;
    this.#isRemoteBridge = isRemoteBridge;
  }

  // Whether the owner offers a local model to anyone, publicly or in a group, and its license lets it go there. Models start private.
  wouldOffer(model) {
    return mayShare(this.#licenses(model)) && (this.#sharedPublicly(model) || this.#groups.list().some(group => group.shared_models.includes(model.name)));
  }

  // Whether peers may use a local model: its owner shares it, its license lets them, and it has
  // shown it can do something a peer could ask of it.
  offers(model) {
    return this.wouldOffer(model) && this.#servesSomething(model);
  }

  // What peers are offered a local model for: what it showed it can do, but images only when
  // the owner takes them from peers, since the content check cannot see them, and `thinking`
  // when it reasons as its engine states it or as it showed (`thinks`). Only a model that was asked is offered anything.
  capabilitiesOffered(model) {
    const takesImages = this.#settings.get('peer_images');
    const can = capability => (capability === 'thinking' ? thinks(model) === true : model.capabilities?.[capability] === true);
    return model.capabilities ? CAPABILITIES.filter(capability => can(capability) && (capability !== 'images' || takesImages)) : [];
  }

  // Whether strangers on the public network are offered a local model, as `offers` says for anyone.
  offersPublicly(model) {
    return this.#sharedPublicly(model) && this.#servesSomething(model);
  }

  // Whether a model showed it can do something a peer could ask of it.
  #servesSomething(model) {
    return this.capabilitiesOffered(model).some(capability => SERVICES.includes(capability));
  }

  // A model shared publicly reaches nobody while this node is out of the public network, and
  // strangers only when its license allows that or its owner overrides it (`maySharePublicly`).
  #sharedPublicly(model) {
    return this.#settings.get('public_network') && this.#settings.get('shared_models').includes(model.name)
      && maySharePublicly(this.#licenses(model), this.#settings.get('public_override').includes(model.name));
  }

  // What this node asks for one of its models right now, as `{ input, output }` in credits per million tokens.
  price(model) {
    return postedPrice(basePrice(model.facts.active_bytes, this.#settings.get('model_base_prices')[model.name]), this.#multiplier(model.model_id));
  }

  #multiplier(modelId) {
    const floor = this.#settings.get('price_floor');
    return boundedMultiplier(this.#memory.multiplier(modelId) ?? floor, floor, this.#settings.get('price_ceiling'));
  }

  // Moves a model's price with demand: `busy` when a request met full slots, otherwise it was
  // served. Says whether the price moved, in which case peers are to be sent a new catalog.
  stepDemand(model, busy) {
    const before = this.price(model);
    this.#memory.priced(model.model_id,
      steppedMultiplier(this.#multiplier(model.model_id), busy, this.#settings.get('price_floor'), this.#settings.get('price_ceiling')));
    return !samePrice(this.price(model), before);
  }

  // What this node offers to the peer of a session, each with the engine behind it, one per
  // exact model: the models shared publicly, while this node is public, and those shared with
  // each group the two have in common. The groups are read from the rosters this node holds now,
  // not from the session: a roster changes in memory before it is saved and the sessions are
  // brought up to date, and a member removed in that moment must already be refused.
  offered(session) {
    const inGroups = new Set(this.#groups.groupsOf(session.remotePeerId).flatMap(groupId => this.#groups.sharedWith(groupId)));
    const byId = new Map();
    for (const entry of this.#registry.entries()) {
      if (this.#isRemoteBridge(entry.url)) continue;
      const { model } = entry;
      const toThisPeer = this.#sharedPublicly(model) || inGroups.has(model.name);
      const serves = this.#servesSomething(model);
      if (toThisPeer && mayShare(this.#licenses(model)) && serves && !byId.has(model.model_id)) byId.set(model.model_id, entry);
    }
    return [...byId.values()];
  }

  // Answers from the catalog, so a peer is never served a model it was not offered.
  findOffered(modelId, session) {
    return this.offered(session).find(({ model }) => model.model_id === modelId || model.former_id === modelId) ?? null;
  }

  isUnseeded(model) {
    return isUnseeded(this.#settings.get('unseeded_models') ?? [], model);
  }

  // Whether a disk-only model in `models_dir` is seeded publicly (license allows, or owner override).
  seedsPublicly(model) {
    if (!this.#settings.get('share_model_files') || !this.#settings.get('seed_models_dir')) return false;
    if (this.isUnseeded(model)) return false;
    if (!this.#settings.get('public_network')) return false;
    const license = this.#licenses(model);
    if (!mayShare(license)) return false;
    return maySharePublicly(license, this.#settings.get('public_override').includes(model.name));
  }

  // Whether a disk-only model in `models_dir` is seeded to at least one peer (publicly or via groups).
  seeds(model) {
    if (!this.#settings.get('share_model_files') || !this.#settings.get('seed_models_dir')) return false;
    if (this.isUnseeded(model)) return false;
    const license = this.#licenses(model);
    if (!mayShare(license)) return false;
    return this.seedsPublicly(model) || this.#groups.list().some(group => group.shared_models.includes(model.name));
  }

  // Disk-only `models_dir` models offered for P2P download to `session` (not already served by an engine).
  seededModels(session) {
    if (!this.#library || !this.#settings.get('share_model_files') || !this.#settings.get('seed_models_dir')) return [];
    const servedIds = new Set(this.offered(session).map(({ model }) => model.model_id));
    const inGroups = new Set(this.#groups.groupsOf(session.remotePeerId).flatMap(groupId => this.#groups.sharedWith(groupId)));
    const out = [];
    for (const model of this.#library.models()) {
      if (servedIds.has(model.model_id) || !model.verified || this.isUnseeded(model)) continue;
      if (!this.transferSourceOf(model)) continue;
      const toThisPeer = this.seedsPublicly(model) || inGroups.has(model.name);
      if (toThisPeer && mayShare(this.#licenses(model))) out.push(model);
    }
    return out;
  }

  transferSourceOf(model) {
    return this.#facts?.transferSourceOf(model?.fingerprint) ?? this.#registry.transferSourceOf(model);
  }

  // Compact list of all publicly downloadable models (engines + `models_dir` library) advertised on Nostr & DHT.
  publicSeedSummary() {
    if (!this.#settings.get('public_network') || !this.#settings.get('share_model_files')) return [];
    const byId = new Map();
    const add = model => {
      if (!model.verified || byId.has(model.model_id) || !this.transferSourceOf(model)) return;
      byId.set(model.model_id, {
        model_id: model.model_id,
        name: publicName(model.name),
        fingerprint: model.fingerprint,
        format: model.facts.format,
        file_bytes: model.facts.file_bytes,
        quantization: model.facts.quantization,
        converted_from: model.facts.converted_from,
        repository: model.facts.repository,
        declared_name: model.facts.declared_name,
        license: licenseKey(model.facts.license),
      });
    };
    for (const { model } of this.#registry.entries()) {
      if (this.offersPublicly(model) && !this.isUnseeded(model)) add(model);
    }
    if (this.#library && this.#settings.get('seed_models_dir')) {
      for (const model of this.#library.models()) {
        if (this.seedsPublicly(model)) add(model);
      }
    }
    return [...byId.values()];
  }

  // The entries of the catalog the peer of `session` is sent: the models engines here serve it,
  // then the files it may only download.
  catalogModels(session) {
    const sharingFiles = this.#settings.get('share_model_files');
    const engineModels = this.offered(session).map(({ model }) => ({
      model_id: model.model_id,
      name: publicName(model.name),
      price: this.price(model),
      fingerprint: model.fingerprint,
      ...Object.fromEntries(ADVERTISED_FACTS.map(field => [field, model.facts[field]])),
      license: licenseKey(model.facts.license),
      loaded: this.#loaded.of(model),
      ollama_tag: model.facts.source === OLLAMA_SOURCE ? model.name : null,
      capabilities: this.capabilitiesOffered(model),
      sampling: model.sampling ?? [],
      downloadable: Boolean(sharingFiles && !this.isUnseeded(model) && this.transferSourceOf(model)),
    }));
    const seededOnly = this.seededModels(session).map(model => ({
      model_id: model.model_id,
      name: publicName(model.name),
      price: suggestedPrice(model.facts.active_bytes),
      fingerprint: model.fingerprint,
      ...Object.fromEntries(ADVERTISED_FACTS.map(field => [field, model.facts[field]])),
      license: licenseKey(model.facts.license),
      loaded: null,
      ollama_tag: null,
      capabilities: [],
      sampling: [],
      downloadable: true,
    }));
    return [...engineModels, ...seededOnly];
  }
}
