// Puts together the state the page draws (`GET /api/state` and every `/api/events` push) from
// what each part of the node knows, changing nothing.
import { readFileSync } from 'node:fs';

import { localListings, networkListings } from '../../../shared/models/listings.ts';
import { farAboveTypical, suggestedPrice } from '../../../shared/economy/pricing.ts';
import { ROUTE_SORTS } from '../../../shared/economy/provider-score.ts';
import { betterSupportedCopy, fetchOf } from '../../../shared/models/standard-copy.ts';
import { MAX_UNSIGNED_IN_A_ROW } from '../../economy/accounting.ts';
import { isUnseeded } from '../../models/is-unseeded.ts';
import { mayShare } from '../../models/licenses.ts';
import type { LocalModelState, NodeState } from '../../../shared/protocol/node-state.ts';
import type { EngineModel } from '../../engines/engine-registry.ts';
import { thinks } from '../../engines/engine-registry.ts';

const APP_VERSION = JSON.parse(readFileSync(new URL('../../../../package.json', import.meta.url), 'utf8')).version;

// What a copy of a model calls itself, for telling the owner about another copy of that name.
const labelOf = ({ declared_name, name }: { declared_name?: string | null; name: string | null }) => declared_name ?? name;

// Puts together the state the page draws (`GET /api/state` and every `/api/events` push) from
// what each part of the node knows. It changes nothing. `activity`, `seeding`, `modelLibrary` and
// `links` are the node's services of those names (src/server/facade/services/).
export class StateAssembler {
  #identity;
  #settings;
  #accounting;
  #registry;
  #network;
  #moderator;
  #licenses;
  #sharing;
  #cluster;
  #pipeline;
  #groups;
  #shell;
  #loaded;
  #apiKeys;
  #keyListener;
  #transfers;
  #library;
  #managedEngine;
  #modelsDisk;
  #activity;
  #modelLibrary;
  #links;

  constructor({
    identity, settings, accounting, registry, network, moderator, licenses, sharing, cluster, pipeline, groups, shell, loaded, apiKeys, keyListener,
    transfers, library, managedEngine, modelsDisk = null, activity, modelLibrary, links,
  }) {
    this.#identity = identity;
    this.#settings = settings;
    this.#accounting = accounting;
    this.#registry = registry;
    this.#network = network;
    this.#moderator = moderator;
    this.#licenses = licenses;
    this.#sharing = sharing;
    this.#cluster = cluster;
    this.#pipeline = pipeline;
    this.#groups = groups;
    this.#shell = shell;
    this.#loaded = loaded;
    this.#apiKeys = apiKeys;
    this.#keyListener = keyListener;
    this.#transfers = transfers;
    this.#library = library;
    this.#managedEngine = managedEngine;
    this.#modelsDisk = modelsDisk;
    this.#activity = activity;
    this.#modelLibrary = modelLibrary;
    this.#links = links;
  }

  state(): NodeState {
    const local = new Set(this.#registry.models().map(model => model.model_id));
    const { engine_keys: keys, hf_token: hfToken, ...settings } = this.#settings.all();
    const onNetwork = this.#network.models();
    const networkModels = onNetwork.filter(model => !local.has(model.model_id));
    const connectedDownloadable = new Set(onNetwork.filter(m => m.downloadable).map(m => m.model_id));
    const swarmModels = this.#network.swarmModels()
      .filter(m => !local.has(m.model_id) && !connectedDownloadable.has(m.model_id))
      .map(({ tickets, ...model }) => model);
    const unseededList = this.#settings.get('unseeded_models') ?? [];
    const seededModels = (this.#library?.models() ?? [])
      .filter(model => !local.has(model.model_id))
      .map(model => {
        const license = this.#licenses(model);
        const localPath = this.#modelLibrary.managedPathOf(model);
        return {
          ...model,
          license,
          shareable: mayShare(license),
          public_override: this.#settings.get('public_override').includes(model.name),
          seeding: this.#network.seeds(model),
          seeding_publicly: this.#network.seedsPublicly(model),
          seeding_disabled: isUnseeded(unseededList, model),
          can_seed_files: Boolean(mayShare(license)),
          local_path: localPath,
          deletable: Boolean(localPath),
        };
      });
    const peers = this.#network.peers();
    return {
      peer_id: this.#identity.peerId,
      settings,
      // Whether a Hugging Face token is set; the token itself never leaves the node.
      has_hf_token: Boolean(hfToken),
      models_disk: this.#modelsDisk?.state() ?? null,
      engines: this.#registry.status().map(engine => ({
        ...engine,
        // Whether the engine has a key of its own; the key itself never leaves the node.
        has_key: Object.hasOwn(keys, engine.url),
        models: engine.models.map(model => this.#localModel(model, onNetwork)),
        // The helper machines a cluster engine spreads its model across; null for any other engine.
        cluster: this.#cluster.engineAt(engine.url) ?? this.#pipeline?.engineAt(engine.url) ?? null,
      })),
      // A model an engine here serves is never listed as a network model.
      network_models: networkModels,
      // The same models as listings of their copies (src/shared/models/listings.ts).
      network_listings: networkListings(networkModels),
      local_listings: localListings(this.#registry.models().map(model => this.#localModel(model, onNetwork))),
      peers,
      groups: this.#groups.list().map(group => ({
        ...group,
        members: group.members.map(peerId => ({
          peer_id: peerId,
          nickname: peers.find(peer => peer.peer_id === peerId)?.nickname ?? '',
          connected: peers.some(peer => peer.peer_id === peerId),
          is_self: peerId === this.#identity.peerId,
        })),
      })),
      // Connections closed because their peer was not admitted: blocked, or in none of this node's groups while it is out of the public network.
      refused_peers: this.#network.refused,
      // Peers met before that are not connected now (`PeerNetwork.seenPeers`).
      seen_peers: this.#network.seenPeers(),
      // This node's own iroh address, which a peer's owner can add it by; null until it has joined.
      swarm_address: this.#network.address(),
      totals: this.#accounting.totals(),
      receipts_held: this.#accounting.receiptsHeld,
      // The rule the page explains: this many receipts in a row left unsigned and a peer is no longer served.
      unsigned_receipt_limit: MAX_UNSIGNED_IN_A_ROW,
      // The routes a request can ask for by `provider.sort`; without one the order is balanced.
      route_sorts: ROUTE_SORTS,
      leaderboard: this.#network.leaderboard(),
      activity: this.#activity.state(),
      wanted: this.#wanted(onNetwork),
      moderation: { error: this.#moderationError(settings.moderation_model), refusals: this.#moderator.refusals() },
      sharing: this.#sharing.state(),
      transfers: this.#network.activeTransfers(),
      downloads: [...(this.#transfers?.list() ?? [])],
      pending_link: this.#links.pending,
      models_dir: this.#transfers?.modelsDir() ?? null,
      seeded_models: seededModels,
      swarm_models: swarmModels,
      managed_engine: this.#managedEngine?.state() ?? null,
      cluster: this.#cluster.state(),
      pipeline: this.#pipeline?.state() ?? null,
      // The keyed API: where it listens, and every key with its limits and what it used; never a key itself.
      api_keys: { listener: this.#keyListener.state(), keys: this.#apiKeys.list() },
      // What the desktop app around this node offers; null for a node on its own.
      version: this.#shell?.version ?? APP_VERSION,
      shell: this.#shell && {
        version: this.#shell.version,
        can_start_at_login: Boolean(this.#shell.setLoginItem),
        can_reveal_path: Boolean(this.#shell.revealPath),
        updates: this.#shell.updates(),
      },
    };
  }

  // A model of this device as the page shows it. Everything said of the model itself is
  // what this node read of its own copy; `onNetwork` adds only what peers do: how many
  // serve the same exact model (`peers`), what they typically ask (`typical_price`, null
  // when none serves it), and whether many serve another copy that goes by the same name
  // (`better_supported`). `share_requested` is the owner's choice and `shared` whether
  // peers are offered the model: not when its license forbids sharing (`shareable`) or it
  // showed it can do nothing a peer could ask of it (`capabilities`, null until it was asked).
  // `shared_publicly` is whether strangers on the public network are, which also needs a license
  // known to allow sharing or the owner's `public_override`. `thinking` is whether it reasons
  // apart from its answer (`thinks`), null while nothing has said, and `sampling` the sampling
  // fields its engine honors.
  #localModel({ former_id, ...model }: EngineModel, onNetwork): LocalModelState {
    const license = this.#licenses(model);
    const price = this.#network.price(model);
    const served = onNetwork.find(other => other.model_id === model.model_id);
    const typicalPrice = served?.typical_price ?? null;
    const supportersOf = offers => offers.map(({ peer_id, standing }) => ({ peer_id, standing }));
    const localPath = this.#modelLibrary.managedPathOf(model);
    const sourcePath = localPath || model.facts?.source?.path || null;
    return {
      ...model,
      thinking: thinks(model),
      loaded: this.#loaded.of(model),
      share_requested: this.#settings.get('shared_models').includes(model.name),
      shared: this.#network.offers(model),
      shared_publicly: this.#network.offersPublicly(model),
      public_override: this.#settings.get('public_override').includes(model.name),
      seeding_disabled: isUnseeded(this.#settings.get('unseeded_models') ?? [], model),
      can_seed_files: Boolean(mayShare(license) && sourcePath),
      local_path: localPath,
      deletable: Boolean(localPath),
      price,
      // What the price would start from without an owner's price of its own (`settings.model_base_prices`).
      suggested_price: suggestedPrice(model.facts.active_bytes),
      typical_price: typicalPrice,
      far_above_typical: farAboveTypical(price, typicalPrice),
      peers: served?.peers ?? 0,
      better_supported: betterSupportedCopy(
        { model_id: model.model_id, label: labelOf({ ...model.facts, name: model.name }), supporters: supportersOf(served?.offers ?? []) },
        onNetwork.map(other => ({ ...other, label: labelOf(other), supporters: supportersOf(other.offers) })),
      ),
      license,
      shareable: mayShare(license),
    };
  }

  // Models asked for that nobody served, other than those this node offers, with what is known
  // of where to get each: an Ollama tag a peer gave, or the Hugging Face repository and
  // revision its fingerprint names. Peers serving it now fill in what the demand left out.
  #wanted(onNetwork) {
    const offered = new Set(this.#registry.models().filter(model => this.#network.offers(model)).map(model => model.model_id));
    return this.#network.wanted().filter(model => !offered.has(model.model_id)).map(model => {
      const served = onNetwork.find(other => other.model_id === model.model_id);
      const fingerprint = model.fingerprint ?? served?.fingerprint ?? null;
      return {
        ...model,
        name: model.name ?? served?.name ?? null,
        fingerprint,
        ollama_tag: model.ollama_tag ?? served?.ollama_tag ?? null,
        fetch: fingerprint && fetchOf(fingerprint),
        served_by: served?.peers ?? 0,
      };
    });
  }

  // Why every peer request is being refused, when the moderation model cannot be asked at all.
  #moderationError(model) {
    return model && !this.#registry.find(model)
      ? `No engine serves the moderation model "${model}", so every peer request is refused until one does`
      : null;
  }
}
