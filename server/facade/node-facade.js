import { EventEmitter } from 'node:events';
import { readFileSync } from 'node:fs';
import { readdir, realpath, rm } from 'node:fs/promises';
import { basename, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { isDeepStrictEqual } from 'node:util';

const APP_VERSION = JSON.parse(readFileSync(new URL('../../package.json', import.meta.url), 'utf8')).version;

import { ACTIVITY_PERIODS, activityRows, dayOf, periodStart } from '../../lib/economy/activity.js';
import { asCopy, isListingId, listingIdOf, listingOf, localListings, meetsPrecision, networkListings } from '../../lib/models/listings.js';
import { farAboveTypical, suggestedPrice } from '../../lib/economy/pricing.js';
import { billedRequest, worstCaseTokens } from '../../lib/economy/credits.js';
import { CREDIT_DECIMALS, fromBaseUnits } from '../../lib/economy/money.js';
import { DEFAULT_ROUTE, Reply, imageCount } from '../../lib/protocol/protocol.js';
import { ROUTE_SORTS, replySpeed } from '../../lib/economy/provider-score.js';
import { betterSupportedCopy, fetchOf } from '../../lib/models/standard-copy.js';
import { MAX_UNSIGNED_IN_A_ROW } from '../economy/accounting.js';
import { EngineError, modelIdOf } from '../engines/engine-registry.js';
import { listHfRepoFiles, searchHfModels, validateRevision } from '../models/hf-download.js';
import { HUB_URL } from '../models/hf-hub.js';
import { isRepoId } from '../models/hf-snapshot.js';
import { LOOKING_UP, allowsSharing, maySell, mayShare } from '../models/licenses.js';
import { TransferError } from '../transfer/model-transfers.js';
import { parseRawMagnet } from '../transfer/torrent-index.js';
import { discoverLocalModels, pickNativePath } from '../system/path-picker.js';
import { csvField } from '../payments/payments.js';
import { PeerDeclinedContentError, PeerError, PeerExcludedError, PeerIncapableError, PeerShortOfCreditError, PeerUnavailableError } from '../network/peer-network.js';
import { InvalidSettingsError } from '../config/settings-store.js';

export const CHAT_MODES = ['auto', 'local', 'p2p'];

// A chat that could not be answered, with the HTTP status that says why and any `details` a client can act on.
export class ChatError extends Error {
  constructor(status, message, details = {}) {
    super(message);
    this.status = status;
    this.details = details;
  }
}

// Answers a chat that every peer serving the model declined after its content check: the
// request was well formed, and these peers will not process what it says.
const CONTENT_REFUSED_STATUS = 422;
// Answers a request that needs what no peer serving the model does with it (tools, images,
// embeddings...): the client asked for something this model cannot give it here.
const INCAPABLE_STATUS = 400;
// Says that every peer serving the model refused for lack of credit; `retry_max_tokens` beside
// it is the longest reply the credit they told of would hold, or null when it holds none.
export const INSUFFICIENT_CREDIT = 'insufficient_credit';

// Answers a request whose own choice of peers, price limit or least bits per weight leaves no
// provider of the model: as OpenRouter answers when no endpoint matches what was asked.
const EXCLUDED_STATUS = 404;
// Answers a request through an API key whose content this node declined to process.
const CONTENT_DECLINED = 'This node declined the request after checking its content';
// Answers a request through an API key that carries images while this node takes none from peers.
const IMAGES_DECLINED = 'This node takes no images through an API key: its content check cannot read them';

// A request's route held to a key's price limit as well, part by part (`max_price_per_million`, or null for none).
function cappedRoute(route, cap) {
  if (cap === null) return route;
  const within = part => Math.min(route.max_price?.[part] ?? cap, cap);
  return { ...route, max_price: { input: within('input'), output: within('output') } };
}

// Settings the swarm is joined with; it is joined afresh when one changes.
const NETWORK_SETTINGS = ['nostr_relays', 'dht_bootstrap', 'iroh_relays', 'privacy_relay_only'];

const sameList = (a, b) => a.length === b.length && a.every((value, i) => value === b[i]);
const sameMap = (a, b) => sameList(Object.keys(a), Object.keys(b)) && Object.keys(a).every(key => a[key] === b[key]);

// A model asked for by its id rather than by a name.
const MODEL_ID = /^[0-9a-f]{64}$/;
// The activity rows, in the order the export writes them.
// Credit served and used is in credits, as a person reads it in a spreadsheet; what payments moved, in
// whole tokens of the payment token. Both are exact decimal text.
const ACTIVITY_COLUMNS = ['day', 'peer_id', 'model_id', 'served_credits', 'used_credits', 'received_usd', 'paid_usd'];

// What a copy of a model calls itself, for telling the owner about another copy of that name.
const labelOf = ({ declared_name, name }) => declared_name ?? name;
// An RPC URL as the page may see it: enough to recognize, never the path, the query or the
// front of the host name, any of which can be an API key.
function maskedUrl(url) {
  if (!url) return '';
  const { protocol, hostname } = new URL(url);
  return `${protocol}//…${hostname.split('.').slice(-2).join('.')}`;
}

// The whole node behind one interface: engines on this device, the peer
// network, settings and credits. Emits `changed` when its state does.
export class NodeFacade extends EventEmitter {
  #identity;
  #settings;
  #accounting;
  #registry;
  #network;
  #moderator;
  #licenses;
  #starter;
  #sharing;
  #cashier;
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
  #pirateface;
  #hubUrl;
  // The activity rows as last worked out, for the day they were worked out on; dropped when the books change.
  #activity = null;
  #updating = Promise.resolve();
  #autoStartDownloads = new Map();
  #pendingLink = null;

  constructor({ identity, settings, accounting, registry, network, moderator, licenses, starter, sharing, cashier, cluster, pipeline = null, groups, loaded, apiKeys, keyListener, transfers = null, library = null, managedEngine = null, pirateface = null, hubUrl = HUB_URL, shell }) {
    super();
    this.#identity = identity;
    this.#settings = settings;
    this.#accounting = accounting;
    this.#registry = registry;
    this.#network = network;
    this.#moderator = moderator;
    this.#licenses = licenses;
    this.#starter = starter;
    this.#sharing = sharing;
    this.#cashier = cashier;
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
    this.#pirateface = pirateface;
    this.#hubUrl = hubUrl;
    transfers?.on('changed', () => this.emit('changed'));
    pirateface?.on('changed', () => this.emit('changed'));
    managedEngine?.on('changed', () => this.emit('changed'));
    managedEngine?.on('engines', this.#managedEngineChanged);
    apiKeys.on('changed', () => this.emit('changed'));
    const booksChanged = () => {
      this.#activity = null;
      this.emit('changed');
    };
    accounting.on('changed', booksChanged);
    network.on('changed', () => this.emit('changed'));
    for (const event of ['changed', 'sold']) cashier.on(event, booksChanged);
    // Peers are told which models answer at once, so they can prefer this node for those.
    loaded.on('changed', () => {
      this.#network.republish();
      this.emit('changed');
    });
    cluster.on('changed', () => this.emit('changed'));
    // The cluster's engine is listed like any other once it runs, and dropped once it stops.
    cluster.on('engines', this.#clusterEnginesChanged);
    pipeline?.on('changed', () => this.emit('changed'));
    pipeline?.on('engines', this.#pipelineEnginesChanged);
    sharing.on('changed', () => this.emit('changed'));
    registry.on('due', () => this.#askCapabilities());
  }

  #clusterEnginesChanged = () => this.refreshEngines().catch(e => console.error('[cluster] could not list the engines again:', e));
  #pipelineEnginesChanged = () => this.refreshEngines().catch(e => console.error('[pipeline] could not list the engines again:', e));
  #managedEngineChanged = () => this.refreshEngines().catch(e => console.error('[managed-engine] could not list the engines again:', e));

  get peerId() {
    return this.#identity.peerId;
  }

  state() {
    const local = new Set(this.#registry.models().map(model => model.model_id));
    const { engine_keys: keys, ...settings } = this.#settings.all();
    const onNetwork = this.#network.models();
    const networkModels = onNetwork.filter(model => !local.has(model.model_id));
    const connectedDownloadable = new Set(onNetwork.filter(m => m.downloadable).map(m => m.model_id));
    const swarmModels = this.#network.swarmModels()
      .filter(m => !local.has(m.model_id) && !connectedDownloadable.has(m.model_id))
      .map(({ tickets, ...model }) => model);
    const seededModels = (this.#library?.models() ?? [])
      .filter(model => !local.has(model.model_id))
      .map(model => {
        const license = this.#licenses(model);
        const localPath = this.#managedPathOf(model);
        const repo = model.facts?.repository || model.facts?.converted_from || null;
        return {
          ...model,
          license,
          shareable: mayShare(license),
          public_override: this.#settings.get('public_override').includes(model.name),
          seeding: this.#network.seeds(model),
          seeding_publicly: this.#network.seedsPublicly(model),
          seeding_disabled: this.#isModelUnseeded(model),
          torrent_limit: this.#torrentLimitOf(model),
          bt_seed: this.#pirateface?.seedStatusFor(repo, localPath || model.facts?.source?.path) ?? null,
          can_seed_files: Boolean(mayShare(license)),
          local_path: localPath,
          deletable: Boolean(localPath),
        };
      });
    const peers = this.#network.peers();
    return {
      peer_id: this.#identity.peerId,
      // The page never gets the RPC URL back whole: it can carry a key.
      settings: { ...settings, payment_rpc_url: maskedUrl(settings.payment_rpc_url) },
      payments: this.#cashier.state(),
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
      // The same models as listings of their copies (lib/listings.js).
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
      // Connections from peers that are in none of this node's groups, closed while it is out of the public network.
      refused_peers: this.#network.refused,
      totals: this.#accounting.totals(),
      receipts_held: this.#accounting.receiptsHeld,
      // The rule the page explains: this many receipts in a row left unsigned and a peer is no longer served.
      unsigned_receipt_limit: MAX_UNSIGNED_IN_A_ROW,
      // The routes a request can ask for by `provider.sort`; without one the order is balanced.
      route_sorts: ROUTE_SORTS,
      leaderboard: this.#network.leaderboard(),
      activity: this.#activityState(),
      wanted: this.#wanted(onNetwork),
      moderation: { error: this.#moderationError(settings.moderation_model), refusals: this.#moderator.refusals() },
      sharing: this.#sharing.state(),
      transfers: this.#network.activeTransfers(),
      downloads: [...(this.#transfers?.list() ?? []), ...(this.#pirateface?.listDownloads() ?? [])],
      pirateface: this.#pirateface?.indexStatus() ?? null,
      pirateface_counts: this.#pirateface?.dhtCountsSnapshot() ?? null,
      pending_link: this.#pendingLink,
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
  // known to allow sharing or the owner's `public_override`.
  // `sellable` says whether the model may be served for payment.
  #localModel({ former_id, ...model }, onNetwork) {
    const license = this.#licenses(model);
    const price = this.#network.price(model);
    const served = onNetwork.find(other => other.model_id === model.model_id);
    const typicalPrice = served?.typical_price ?? null;
    const supportersOf = offers => offers.map(({ peer_id, standing }) => ({ peer_id, standing }));
    const localPath = this.#managedPathOf(model);
    const repo = model.facts?.repository || model.facts?.converted_from || null;
    const sourcePath = localPath || model.facts?.source?.path || null;
    const btSeed = this.#pirateface?.seedStatusFor(repo, sourcePath) ?? null;
    return {
      ...model,
      loaded: this.#loaded.of(model),
      share_requested: this.#settings.get('shared_models').includes(model.name),
      shared: this.#network.offers(model),
      shared_publicly: this.#network.offersPublicly(model),
      public_override: this.#settings.get('public_override').includes(model.name),
      seeding_disabled: this.#isModelUnseeded(model),
      torrent_limit: this.#torrentLimitOf(model),
      bt_seed: btSeed,
      can_seed_files: Boolean(mayShare(license) && (sourcePath || btSeed || (repo && this.#pirateface?.getEntry?.(repo)))),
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
      sellable: maySell(license),
    };
  }

  // What this node earned and spent over the longest period the page offers, as rows by day,
  // peer and model (lib/activity.js). `today` is the day the rows end on; `ledger` is the ledger's
  // total and `receipted` the part of it on receipts held, which is all the rows can show.
  #activityState() {
    const now = Date.now();
    const today = dayOf(now);
    if (this.#activity?.today !== today) {
      const receipts = this.#accounting.ownReceipts();
      const selfId = this.#identity.peerId;
      const sum = side => receipts.filter(receipt => receipt[side] === selfId).reduce((total, receipt) => total + receipt.credits, 0);
      this.#activity = {
        today,
        rows: activityRows({ selfId, receipts, payments: this.#cashier.entries(), since: periodStart(Math.max(...ACTIVITY_PERIODS), now) }),
        ledger: this.#accounting.totals(),
        receipted: { served: sum('provider'), used: sum('consumer') },
      };
    }
    return this.#activity;
  }

  // The activity of the `days` days up to today as CSV, one row per day, peer and model.
  activityCsv(days) {
    const { rows } = this.#activityState();
    const from = dayOf(periodStart(days, Date.now()));
    const lines = rows.filter(row => row.day >= from)
      .map(row => ({ ...row, served_credits: fromBaseUnits(row.served, CREDIT_DECIMALS), used_credits: fromBaseUnits(row.used, CREDIT_DECIMALS) }))
      .map(row => ACTIVITY_COLUMNS.map(column => csvField(row[column])).join(','));
    return `${[ACTIVITY_COLUMNS.join(','), ...lines].join('\n')}\n`;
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

  // The owner's switch between sharing and not, which outranks the sharing rules.
  toggleSharing() {
    this.#sharing.toggle();
  }

  // The desktop app calls this when what it reports about the machine or its updater has changed.
  shellChanged() {
    this.#sharing.refresh();
    this.emit('changed');
  }

  // Triggers a desktop app update check from the UI or local API.
  checkForUpdates() {
    if (!this.#shell?.checkForUpdates || this.#shell.updates().status === 'disabled') {
      throw new ChatError(409, 'Auto-updates are only available in the packaged desktop app');
    }
    this.#shell.checkForUpdates();
    return this.state();
  }

  // Restarts the desktop app to apply a verified, downloaded update.
  installUpdate() {
    if (!this.#shell?.installUpdate) {
      throw new ChatError(409, 'Auto-updates are only available in the packaged desktop app');
    }
    if (this.#shell.updates().status !== 'ready') {
      throw new ChatError(409, 'No downloaded update is ready to install');
    }
    this.#shell.installUpdate();
    return { ok: true };
  }

  detectEngines(ownPort) {
    return this.#registry.detect(ownPort);
  }

  async pickPath({ kind = 'directory', title = '', defaultPath = '', extensions = [] } = {}) {
    return pickNativePath({ shell: this.#shell, kind, title, defaultPath, extensions });
  }

  async localModels() {
    return discoverLocalModels({ modelsDir: this.#transfers?.modelsDir() ?? null });
  }

  // Asks the engines again what they serve, and tells peers.
  async refreshEngines() {
    await this.#registry.refresh(
      [...this.#settings.get('engines'), ...this.#cluster.engineUrls(), ...(this.#pipeline?.engineUrls() ?? []), ...(this.#managedEngine?.engineUrls() ?? [])],
      { sizes: this.#settings.get('model_sizes'), sources: this.#settings.get('model_sources'), quantizations: this.#settings.get('model_quantizations') },
    );
    await this.#loaded.check();
    await this.#library?.scan();
    // Does something only at the first listing after an upgrade from a version in which every model was shared.
    await this.#settings.carryOverSharing(this.#registry.models().map(model => model.name));
    // A model whose own or base license is still being looked up is noted once all answers are in.
    const isLookingUp = license => license.provenance.status === LOOKING_UP
      || (license.base_check?.bases.some(base => base.provenance?.status === LOOKING_UP) ?? false);
    const known = this.#registry.models().map(model => ({ model, license: this.#licenses(model) })).filter(({ license }) => !isLookingUp(license));
    await this.#settings.noteListed(known.map(({ model, license }) => ({ name: model.name, allowed: allowsSharing(license) })));
    this.#modelsChanged();
  }

  // Tells peers and the page what this node now serves, and finds out whether the models
  // about to be shared can chat. Asking a model can take as long as loading it, so
  // nothing waits for the answers: a model is offered once its answer is in.
  #modelsChanged() {
    this.#network.republish();
    this.emit('changed');
    this.#askCapabilities();
  }

  #askCapabilities() {
    this.#registry.askCapabilities(model => this.#network.wouldOffer(model)).then(async learned => {
      if (!learned) return;
      // Answering loaded the model, so whether it is loaded is asked again.
      await this.#loaded.check();
    await this.#library?.scan();
      this.#network.republish();
      this.emit('changed');
    }).catch(e => console.error('[models] asking model capabilities failed:', e));
  }

  updateSettings(patch) {
    const running = this.#updating.catch(() => {}).then(() => this.#updateSettings(patch));
    this.#updating = running.catch(() => {});
    return running;
  }

  async #updateSettings(patch) {
    const before = this.#settings.all();
    const objections = await this.#cashier.objections(this.#settings.preview(patch));
    if (Object.keys(objections).length) throw new InvalidSettingsError(objections);
    // Only a change that names the address moves the listener, so one that cannot have its address
    // never holds up an unrelated setting; naming the same address again tries it once more.
    if (Object.hasOwn(patch, 'api_listen')) await this.#listenForKeys(patch.api_listen, before.api_listen);
    await this.#settings.update(patch);
    await this.#cashier.sync();
    const after = this.#settings.all();
    if (NETWORK_SETTINGS.some(key => !isDeepStrictEqual(before[key], after[key]))) {
      await this.#network.stop();
      await this.#network.start();
    } else if (before.public_network !== after.public_network) {
      await this.#network.reconsider();
    }
    // Sharing a model again is the owner's way of having it asked once more what it can do.
    await this.#registry.askAgain(after.shared_models.filter(name => !before.shared_models.includes(name)));
    // Lookups that were turned on start when the models are described again, a new key is used
    // once the engine is asked again, and a stated size, source or quantization, or a mapped folder, is taken when the models are described.
    const described = ['model_sizes', 'model_sources', 'model_quantizations', 'engine_keys', 'engine_paths'].some(key => !isDeepStrictEqual(before[key], after[key]));
    if (before.models_dir !== after.models_dir) {
      await this.#library?.scan();
      await this.#managedEngine?.refresh();
    }
    if (described || !sameList(before.engines, after.engines) || before.license_lookup !== after.license_lookup) await this.refreshEngines();
    else this.#modelsChanged();
    if (before.start_at_login !== after.start_at_login) this.#shell?.setLoginItem?.(after.start_at_login);
    if (!before.auto_update && after.auto_update) this.#shell?.checkForUpdates?.();
    await this.#cluster.settingsChanged();
    await this.#pipeline?.settingsChanged();
    if (
      before.pipeline_public_helper !== after.pipeline_public_helper
      || before.pipeline_helper !== after.pipeline_helper
      || before.pipeline_max_vram_gb !== after.pipeline_max_vram_gb
      || before.pipeline_max_shard_cache_gb !== after.pipeline_max_shard_cache_gb
      || !isDeepStrictEqual(before.unseeded_models, after.unseeded_models)
      || before.share_model_files !== after.share_model_files
      || before.seed_models_dir !== after.seed_models_dir
      || !isDeepStrictEqual(before.public_override, after.public_override)
    ) this.#network.republish();
    if (
      !isDeepStrictEqual(before.unseeded_models, after.unseeded_models)
      || before.share_model_files !== after.share_model_files
      || before.seed_models_dir !== after.seed_models_dir
      || before.privacy_relay_only !== after.privacy_relay_only
      || before.public_network !== after.public_network
      || !sameList(before.dht_bootstrap, after.dht_bootstrap)
    ) this.syncBitTorrentSeeds();
    if (before.privacy_relay_only !== after.privacy_relay_only || !sameList(before.dht_bootstrap, after.dht_bootstrap)) {
      if (after.privacy_relay_only || after.dht_bootstrap.length === 0) this.#pirateface?.stopBackgroundCrawl();
      else this.#pirateface?.startBackgroundCrawl();
    }
    if (!isDeepStrictEqual(before.torrent_limits, after.torrent_limits)) {
      this.#pirateface?.syncTorrentLimits();
    }
    this.#sharing.refresh();
    this.emit('changed');
  }

  #torrentLimitOf(model) {
    const map = this.#settings.get('torrent_limits') ?? {};
    const keys = [model?.name, model?.facts?.repository, model?.facts?.converted_from].filter(Boolean).map(v => String(v).toLowerCase());
    for (const [k, v] of Object.entries(map)) {
      if (keys.includes(String(k).toLowerCase()) && v && typeof v === 'object') {
        return {
          upload_bps: v.upload_bps ?? null,
          download_bps: v.download_bps ?? null,
        };
      }
    }
    return { upload_bps: null, download_bps: null };
  }

  #isModelUnseeded(model) {
    const list = this.#settings.get('unseeded_models') ?? [];
    if (!list.length || !model) return false;
    const keys = [model.name, model.facts?.repository, model.facts?.converted_from].filter(Boolean);
    const lower = new Set(list.map(v => String(v).toLowerCase()));
    return keys.some(k => list.includes(k) || lower.has(String(k).toLowerCase()));
  }

  syncBitTorrentSeeds() {
    if (!this.#pirateface) return;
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
        unseeded: this.#isModelUnseeded(m),
      });
    };
    for (const m of this.#library?.models() ?? []) add(m);
    for (const m of this.#registry.models()) add(m);
    this.#pirateface.syncSeeding(localModels).catch(() => {});
  }

  // Moves the keyed API to `address` before the setting is saved, so an address that cannot be
  // had is refused as a setting, and the listener goes back to where it was, if it still can.
  async #listenForKeys(address, before) {
    try {
      await this.#keyListener.listen(address);
    } catch (e) {
      if (e.syscall !== 'listen') throw e;
      await this.#keyListener.listen(before).catch(restoring => {
        if (restoring.syscall !== 'listen') throw restoring;
        // The listener's state says so too, for the page.
        console.error(`[api keys] the keyed API is not listening: ${restoring.message}`);
      });
      throw new InvalidSettingsError({ api_listen: `Could not listen there: ${e.message}` });
    }
  }

  // Private groups (server/groups.js). Each change takes effect at once, for peers already
  // connected too; the page is told through `changed`, which the network passes on.
  createGroup(name) {
    return this.#groups.create(name);
  }

  // The invite that lets `peerId` join, which adds it to the group first.
  inviteToGroup(groupId, peerId) {
    return this.#groups.invite(groupId, peerId);
  }

  removeFromGroup(groupId, peerId) {
    return this.#groups.remove(groupId, peerId);
  }

  joinGroup(invite) {
    return this.#groups.join(invite);
  }

  leaveGroup(groupId) {
    return this.#groups.leave(groupId);
  }

  // The models offered to the group's members, by name as the engines report them. A model newly offered is asked whether it can chat.
  async shareWithGroup(groupId, names) {
    await this.#groups.share(groupId, names);
    this.#modelsChanged();
  }

  // Answers a request (lib/protocol.js) from an engine on this device when one serves the
  // model, else from a peer. `model` is a model id or name; without one, the first local model
  // answers. A name that several exact models go by means the one here, else the one the most
  // peers serve. `route` is what the client asked of its providers (lib/protocol.js
  // `routePreferences`): when the model finds nobody to answer, each of its `models` is tried in
  // turn, and the rest of it chooses among peers. `onDelta(delta, modelName)` is called with each
  // piece of the reply as it is generated, and aborting `signal` stops the generation. Resolves
  // to { reply, usage, finish_reason, truncated, model, model_id, source, peer, nickname, price,
  // credits, first_token_ms, tokens_per_second }, where `reply` is the Reply and `model` the
  // model that answered. A reply that failed after some of it had been handed over resolves
  // with `truncated` set and no `usage`; one that failed before rejects, with the failure of the
  // last model tried.
  // `mayPay` false keeps the request from buying credit from peers, whatever the owner allows.
  async infer({ model, request, mode, route = DEFAULT_ROUTE, mayPay = true, onDelta, signal }) {
    // A client that names fallbacks and no model starts with the first of them, as OpenRouter does.
    const asked = model === undefined && route.models.length ? route.models : [model, ...route.models.filter(name => name !== model)];
    let failure = null;
    for (const name of asked) {
      try {
        return await this.#inferModel({ model: name, request, mode, route, mayPay, onDelta, signal });
      } catch (e) {
        // A model gives way to the next only when nothing of a reply reached the client, which is
        // the only way #inferModel fails; a client that has left is waiting for none.
        if (!(e instanceof ChatError) || signal?.aborted) throw e;
        failure = e;
      }
    }
    throw failure;
  }

  async #inferModel({ model, request, mode, route, mayPay, onDelta, signal }) {
    const onNetwork = this.#network.models();
    const { locals, remotes } = this.#copiesOf(model, onNetwork);
    if (model === undefined && !locals.length) throw new ChatError(400, 'Name a model: no engine on this device serves one');
    // A copy here that is less precise than the request asks for is passed over, as a peer's would be.
    const local = locals.find(({ model: own }) => meetsPrecision(own.facts, route));
    const streamAs = name => ({ signal, onDelta: delta => onDelta?.(delta, name) });
    try {
      if (local && mode !== 'p2p') {
        const result = await this.#inferLocally(local, request, streamAs(local.model.name));
        return { ...result, model: local.model.name, model_id: local.model.model_id, source: 'local', peer: null, nickname: null, price: null, credits: 0 };
      }
      if (mode === 'local') throw new ChatError(404, `No engine on this device serves "${model}"`);
      if (!remotes.length) {
        // A listing is not a model anyone could serve as such, so nobody is told it was wanted.
        if (MODEL_ID.test(model)) this.#network.wantedHere(model);
        else if (!isListingId(model)) this.#network.wantedHere(modelIdOf(null, model), model);
        throw new ChatError(404, `No engine or peer serves "${model}"`);
      }
      try {
        const result = await this.#network.infer(remotes.map(remote => remote.model_id), request, { route, mayPay, ...streamAs(remotes.length > 1 ? model : remotes[0].name) });
        return { ...result, model: remotes.find(remote => remote.model_id === result.model_id).name, source: 'p2p' };
      } catch (e) {
        // Nobody served it: that is demand, unless the content was declined, no peer could do what
        // was asked, the request's own rules left no peer to ask, the asker left, the model is held
        // here, or what was asked for is a listing and not a model.
        const demand = e instanceof PeerError && !(e instanceof PeerDeclinedContentError) && !(e instanceof PeerIncapableError) && !(e instanceof PeerExcludedError);
        if (demand && !signal?.aborted && !locals.length && remotes.length === 1) this.#network.wantedHere(remotes[0].model_id);
        throw e;
      }
    } catch (e) {
      if (e instanceof PeerDeclinedContentError) throw new ChatError(CONTENT_REFUSED_STATUS, e.message);
      if (e instanceof PeerIncapableError) throw new ChatError(INCAPABLE_STATUS, e.message);
      if (e instanceof PeerExcludedError) throw new ChatError(EXCLUDED_STATUS, e.message);
      if (e instanceof PeerUnavailableError) throw new ChatError(503, e.message);
      if (e instanceof PeerShortOfCreditError) throw new ChatError(502, e.message, { code: INSUFFICIENT_CREDIT, retry_max_tokens: e.retryMaxTokens });
      if (e instanceof EngineError || e instanceof PeerError) throw new ChatError(502, e.message);
      throw e;
    }
  }

  // What a request's `model` names: the engines here that serve it (`locals`, registry entries)
  // and the models to ask peers for (`remotes`, each { model_id, name }). Without a model it is
  // the first model here; a listing (lib/listings.js) is every copy here and on the network; an
  // id or a name is the one exact model it names, here first, else the one the most peers serve
  // under that name.
  #copiesOf(model, onNetwork) {
    if (model === undefined) {
      const first = this.#registry.entries().slice(0, 1);
      return { locals: first, remotes: first.map(entry => entry.model) };
    }
    if (isListingId(model)) {
      const inListing = copy => listingOf(copy).listing_id === listingIdOf(model);
      const locals = this.#registry.entries().filter(({ model: own }) => inListing(asCopy(own)));
      const held = new Set(locals.map(entry => entry.model.model_id));
      return { locals, remotes: [...locals.map(entry => entry.model), ...onNetwork.filter(other => inListing(other) && !held.has(other.model_id))] };
    }
    const local = this.#registry.find(model);
    const remote = local?.model ?? onNetwork.find(other => other.model_id === model) ?? onNetwork.find(other => other.name === model);
    return { locals: local ? [local] : [], remotes: remote ? [remote] : [] };
  }

  // An engine that fails midway leaves a reply that is cut short, not one to throw away. It is
  // timed as a peer's is (server/peers.js): the wait for its first piece, then the speed of the
  // rest by the tokens the engine counts.
  async #inferLocally({ engine, model }, request, { onDelta, signal }) {
    const reply = new Reply();
    const askedAt = performance.now();
    let firstAt = null;
    const timing = (tokens = 0) => ({
      first_token_ms: firstAt === null ? null : Math.round(firstAt - askedAt),
      tokens_per_second: replySpeed(tokens, performance.now() - (firstAt ?? performance.now())),
    });
    try {
      const { usage, finish_reason } = await engine.infer(model.name, request, {
        signal,
        onDelta: delta => {
          firstAt ??= performance.now();
          reply.add(delta);
          onDelta(delta);
        },
      });
      return { reply, usage, finish_reason, truncated: false, ...timing(usage?.completion_tokens) };
    } catch (e) {
      if (!(e instanceof EngineError) || reply.empty) throw e;
      console.warn('[engine] reply cut short:', e.message);
      return { reply, usage: null, finish_reason: null, truncated: true, ...timing() };
    }
  }

  // The owner's key `secret` is, as `ApiKeys.authenticate` gives it. Throws ApiKeyError (401) for any other.
  apiKey(secret) {
    return this.#apiKeys.authenticate(secret);
  }

  // Lets one request through `key` in, within its limits, before anything of it is read. Throws ApiKeyError (429) when over one.
  admitKey(key) {
    this.#apiKeys.admit(key);
  }

  admitKeyRate(key) {
    this.#apiKeys.admitRate(key);
  }

  // The models a key may use, built directly without recomputing the full UI state snapshot.
  modelsFor(key) {
    const allowed = model => !key.limits.models || key.limits.models.includes(model.name);
    const localIds = new Set(this.#registry.models().map(model => model.model_id));
    const engines = this.#registry.status().map(engine => ({ ...engine, models: engine.models.filter(allowed) }));
    const networkModels = this.#network.models().filter(model => !localIds.has(model.model_id) && allowed(model));
    return { engines, network_models: networkModels };
  }

  // Answers a request through an API key as `infer` answers the owner's, local engines first and
  // then peers, within the key's limits: only the models it names, no reply past the tokens its
  // day has left, no peer above its price. A key holder is a stranger, so what it sends is checked
  // as a peer's is before any engine reads it, images refused unless `peer_images` takes them, and
  // its request never buys credit with the owner's money. What it used is counted against the key, as both sides of a peer request bill it.
  async inferForKey(key, { model, request, mode, route, onDelta, signal }) {
    this.#apiKeys.assertModels(key, [model, ...route.models]);
    if (imageCount(request) && !this.#settings.get('peer_images')) throw new ChatError(INCAPABLE_STATUS, IMAGES_DECLINED);
    // Reserve prompt + worst-case reply tokens before moderation so concurrent calls cannot bypass
    // `tokens_per_day` or flood a local moderation model.
    const worst = worstCaseTokens(request);
    const { left, release } = this.#apiKeys.reserveTokens(key, { prompt: worst.prompt, reply: request.max_tokens ?? 0 });
    const asked = left !== null && request.max_tokens && request.max_tokens > left ? { ...request, max_tokens: left } : request;
    try {
      if (!(await this.#moderator.check(asked, { signal })).allowed) {
        // The moderator has counted the refusal by category; nothing of the request is logged or kept.
        this.emit('changed');
        throw new ChatError(CONTENT_REFUSED_STATUS, CONTENT_DECLINED);
      }
      const result = await this.infer({ model, request: asked, mode: mode === 'p2p' ? 'auto' : mode, route: cappedRoute(route, key.limits.max_price_per_million), mayPay: false, onDelta, signal });
      const billed = billedRequest(asked, result.reply, result.usage ? { usage: result.usage } : { error: 'cut short' });
      this.#apiKeys.used(key.id, { prompt_tokens: billed.prompt, completion_tokens: billed.reply, credits: result.credits });
      return result;
    } finally {
      release();
    }
  }

  // Makes an API key. Resolves to { id, key }: the only time the key is ever shown.
  createApiKey(name, limits) {
    return this.#apiKeys.create({ name, limits });
  }

  revokeApiKey(id) {
    return this.#apiKeys.revoke(id);
  }

  // The wallet and what the payment journal adds up to. Asks the RPC server for the balance.
  walletStatus() {
    return this.#cashier.status();
  }

  payments() {
    return this.#cashier.entries();
  }

  // Every payment as CSV, for the owner's tax records.
  paymentsCsv() {
    return this.#cashier.csv();
  }

  // Records that the owner accepted the payments disclosure of `version`.
  async acceptPaymentDisclosure(version) {
    await this.#cashier.acceptDisclosure(version);
    this.emit('changed');
  }

  // What a wallet at `address` signs to be the one this node is paid at.
  walletBindingStatement(address) {
    return this.#cashier.bindingStatement(address);
  }

  // The wallet's key. Whoever is shown it can spend the wallet.
  walletRecoveryKey() {
    return this.#cashier.recoveryKey();
  }

  // Sends USDC from this node's own wallet to `to` (amount in base units).
  withdrawFromWallet({ to, amount }) {
    return this.#cashier.withdraw({ to, amount });
  }

  starterStatus() {
    return this.#starter.status();
  }

  async startStarterEngine() {
    await this.#starter.start();
    return this.#starter.status();
  }

  // Downloads a starter model and, once it is there, serves it: its engine joins the
  // node's engines unless it is one of them already, and the model is offered to peers
  // if the owner asked for that with `share`. Resolves to 'ready' or 'canceled'.
  async pullStarterModel(name, { share, onProgress, signal }) {
    const outcome = await this.#starter.pull(name, { onProgress, signal });
    if (outcome !== 'ready') return outcome;
    const { engines, shared_models: shared } = this.#settings.all();
    const engineUrl = this.#starter.engineUrl;
    const known = engines.includes(engineUrl);
    const patch = {
      ...(!known && { engines: [...engines, engineUrl] }),
      ...(share && !shared.includes(name) && { shared_models: [...shared, name] }),
    };
    if (Object.keys(patch).length) await this.updateSettings(patch);
    // A new engine was asked what it serves when it was added; a known one has not been asked since the download.
    if (known) await this.refreshEngines();
    return outcome;
  }

  cancelStarterPull() {
    this.#starter.cancel();
  }

  // Starts a verified multi-peer P2P download of a network model file over iroh QUIC.
  // When `allowHfFallback` is true and no Sidecar peer is sharing the files yet, falls back to
  // pulling the Hugging Face repository directly over HTTPS and seeding it to the swarm.
  async downloadModel(modelId, { allowHfFallback = false } = {}) {
    if (!this.#transfers) throw new TransferError(409, 'P2P model downloads are not enabled');
    if (typeof modelId !== 'string' || !MODEL_ID.test(modelId)) {
      throw new TransferError(400, 'model_id must be a 64-character hexadecimal model id');
    }
    let model = this.#network.models().find(candidate => candidate.model_id === modelId);
    const swarmCandidate = this.#network.swarmModels().find(candidate => candidate.model_id === modelId);
    if (!model && !swarmCandidate) throw new TransferError(404, 'No peer on the swarm advertises this model');

    // If no currently connected peer shares this model file yet, dial discovered swarm seeders / query DHT on demand.
    if (!this.#network.downloadPeers(modelId).length) {
      const { dialed, dht_queried: dhtQueried } = this.#network.dialSeedersFor(modelId);
      if (dialed > 0 || dhtQueried) {
        await this.#waitForDownloadPeer(modelId, 10_000);
        model = this.#network.models().find(candidate => candidate.model_id === modelId) ?? model;
      }
    }

    const chosen = model ?? swarmCandidate;
    if (!this.#network.downloadPeers(modelId).length && allowHfFallback) {
      let hfRepo = null;
      let hfRev = 'main';
      if (chosen.fingerprint?.kind === 'hf-revision' && typeof chosen.fingerprint.value === 'string') {
        const at = chosen.fingerprint.value.lastIndexOf('@');
        if (at > 0) {
          hfRepo = chosen.fingerprint.value.slice(0, at);
          hfRev = chosen.fingerprint.value.slice(at + 1);
        }
      } else if (isRepoId(chosen.repository)) {
        hfRepo = chosen.repository;
      }
      if (hfRepo) {
        await this.#transfers.startHfDownload({
          id: modelId,
          repo: hfRepo,
          revision: hfRev,
          hubUrl: this.#hubUrl,
          name: chosen.repository ?? chosen.declared_name ?? chosen.name,
        });
        return this.state();
      }
    }

    if (!chosen.fingerprint?.kind) {
      throw new TransferError(400, 'Only verified models (.gguf, split .gguf, .rad, .safetensors, MLX snapshots, or LoRA adapters) can be downloaded P2P');
    }
    this.#transfers.startDownload({
      modelId: chosen.model_id,
      name: chosen.repository ?? chosen.declared_name ?? chosen.converted_from ?? chosen.name,
      format: chosen.format,
      fingerprint: chosen.fingerprint,
      fileBytes: chosen.file_bytes,
      getPeers: () => this.#network.downloadPeers(modelId),
    });
    return this.state();
  }

  // Lists safe downloadable files in a Hugging Face repository for inspection / quantization selection,
  // enriched with live PirateFace BitTorrent availability when listed.
  async listHfFiles(repo, revision = 'main', { signal } = {}) {
    const [hf, pf] = await Promise.all([
      listHfRepoFiles(repo, { revision, hubUrl: this.#hubUrl, signal }),
      this.#pirateface ? this.#pirateface.lookupRepo(repo).catch(() => null) : Promise.resolve(null),
    ]);
    if (pf?.infohash && this.#allowLiveDht()) {
      this.#pirateface.queueDhtScrape([pf.infohash]);
    }
    return { ...hf, pirateface: pf };
  }

  receiveExternalLink(rawUrl) {
    const clean = typeof rawUrl === 'string' ? rawUrl.trim() : '';
    if (!clean || clean.length > 8192) throw new TransferError(400, 'Invalid link');
    const magnet = parseRawMagnet(clean);
    if (magnet) {
      if (this.#pirateface && this.#allowLiveDht()) {
        this.#pirateface.queueDhtScrape([magnet.infohash]);
      }
      this.#pendingLink = {
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
        kind: 'magnet',
        uri: magnet.magnet,
        infohash: magnet.infohash,
        name: magnet.name,
        received_at: Date.now(),
      };
      this.emit('changed');
      return this.#pendingLink;
    }
    if (/^uswarm:\/\//i.test(clean)) {
      let parsed;
      try {
        parsed = new URL(clean);
      } catch {
        throw new TransferError(400, 'Invalid uswarm:// link');
      }
      const rawRepo = `${parsed.hostname}${parsed.pathname}`.replace(/^model\//i, '').replace(/^\/+|\/+$/g, '');
      if (isRepoId(rawRepo)) {
        this.#pendingLink = {
          id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
          kind: 'model',
          uri: clean,
          repo: rawRepo,
          name: rawRepo,
          received_at: Date.now(),
        };
        this.emit('changed');
        return this.#pendingLink;
      }
    }
    throw new TransferError(400, 'Unsupported link — expected a magnet:? or uswarm://model/<org>/<repo> URI');
  }

  clearExternalLink(id = null) {
    if (!this.#pendingLink) return this.state();
    if (!id || this.#pendingLink.id === id) {
      this.#pendingLink = null;
      this.emit('changed');
    }
    return this.state();
  }

  // Discovers available models across the live Sidecar P2P swarm, the local PirateFace BitTorrent
  // magnet index (~139k models), and Hugging Face — plus direct raw `magnet:?` link paste support.
  async discoverModels({ query = '', format = 'all', source = 'all', sort = 'downloads', direction = 'desc', limit = 50, offset = 0, signal = null } = {}) {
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
      const dht = this.#pirateface?.getDhtCount(rawMagnet.infohash) ?? null;
      if (this.#pirateface && this.#allowLiveDht()) {
        this.#pirateface.queueDhtScrape([rawMagnet.infohash]);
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
          dht_pending: Boolean(this.#pirateface?.isDhtPending(rawMagnet.infohash)),
        }],
        hf_error: null,
        pirateface: this.#pirateface?.indexStatus() ?? null,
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
      if (!repo || !this.#pirateface) return null;
      const entry = this.#pirateface.getEntry(repo);
      if (!entry) return null;
      const dht = this.#pirateface.getStoredDhtCount(entry.infohash);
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
    if (this.#pirateface && (cleanSource === 'pirateface' || cleanSource === 'all')) {
      const needed = cleanOffset === 0 && !globalSwarmSort ? Math.max(0, pageLimit - results.length) : pageLimit;
      const page = this.#pirateface.searchPage({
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
    if (this.#pirateface && this.#allowLiveDht()) {
      const hashes = results
        .map(item => item.pirateface?.infohash)
        .filter(Boolean);
      if (hashes.length > 0) {
        this.#pirateface.queueDhtScrape(hashes, cleanOffset === 0 ? { replace: true } : { append: true });
      }
    }

    for (const item of results) {
      const hash = item.pirateface?.infohash ?? null;
      const dht = hash ? this.#pirateface?.getStoredDhtCount(hash) : null;
      if (dht && item.pirateface) {
        item.pirateface.seeders = dht.seeders;
        item.pirateface.leechers = dht.leechers;
      }
      const btSeeders = typeof item.pirateface?.seeders === 'number' ? item.pirateface.seeders : null;
      const btLeechers = typeof item.pirateface?.leechers === 'number' ? item.pirateface.leechers : null;
      const swarmPeers = item.swarm_downloadable ? (item.swarm_peers || 0) : 0;
      item.seeders = (btSeeders !== null || swarmPeers > 0) ? (btSeeders ?? 0) + swarmPeers : null;
      item.leechers = btLeechers;
      item.dht_pending = Boolean(hash && this.#pirateface?.isDhtPending(hash));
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
      pirateface: this.#pirateface?.indexStatus() ?? null,
    };
  }

  #allowLiveDht() {
    return Boolean(this.#pirateface)
      && !this.#settings.get('privacy_relay_only')
      && (this.#settings.get('dht_bootstrap')?.length ?? 0) > 0;
  }

  // Swarm-first Hugging Face pull: downloads over iroh QUIC P2P if a Sidecar peer already seeds this
  // repository/revision, otherwise pulls directly from Hugging Face over HTTPS into `models_dir`
  // (where ModelLibrary immediately hashes and seeds it P2P to the swarm).
  async pullFromHuggingFace({ repo, revision = 'main', file = null, autoStart = false, autoShare = false } = {}) {
    if (!this.#transfers) throw new TransferError(409, 'Model downloads are not enabled');
    if (typeof repo !== 'string' || !isRepoId(repo.trim())) {
      throw new TransferError(400, 'Enter a Hugging Face repository id like org/model-name');
    }
    const cleanRepo = repo.trim();
    const cleanRev = validateRevision(revision);
    const cleanFile = typeof file === 'string' && file.trim() ? file.trim() : null;

    // Try Sidecar P2P swarm first whenever pulling a full bundle (or exact hf-revision).
    if (!cleanFile) {
      const lowerRepo = cleanRepo.toLowerCase();
      const exactRev = cleanRev !== 'main' ? `${lowerRepo}@${cleanRev}` : null;
      const matches = candidate => (exactRev
        ? candidate.fingerprint?.kind === 'hf-revision' && candidate.fingerprint.value === exactRev
        : candidate.repository?.toLowerCase() === lowerRepo);
      const connectedMatch = this.#network.models().find(m => m.downloadable && matches(m));
      const swarmMatch = connectedMatch ?? this.#network.swarmModels().find(matches);
      if (swarmMatch) {
        if (!this.#network.downloadPeers(swarmMatch.model_id).length) {
          const { dialed, dht_queried: dhtQueried } = this.#network.dialSeedersFor(swarmMatch.model_id);
          if (dialed > 0 || dhtQueried) await this.#waitForDownloadPeer(swarmMatch.model_id, 4_000);
        }
        if (this.#network.downloadPeers(swarmMatch.model_id).length && swarmMatch.fingerprint?.kind) {
          if (autoStart) this.#autoStartDownloads.set(swarmMatch.model_id, { share: Boolean(autoShare) });
          this.#transfers.startDownload({
            modelId: swarmMatch.model_id,
            name: swarmMatch.repository ?? swarmMatch.declared_name ?? cleanRepo,
            format: swarmMatch.format,
            fingerprint: swarmMatch.fingerprint,
            fileBytes: swarmMatch.file_bytes,
            getPeers: () => this.#network.downloadPeers(swarmMatch.model_id),
          });
          return { source: 'p2p', model_id: swarmMatch.model_id, state: this.state() };
        }
      }
    }

    // Hybrid Public Default: when not in Relay-only privacy mode and the model is in PirateFace's
    // BitTorrent magnet index, pull via BitTorrent + direct Hugging Face HTTP web-seed (BEP-19)
    // so downloads swarm from BOTH BitTorrent peers and Hugging Face CDN, then auto-seed back!
    if (this.#pirateface && !this.#settings.get('privacy_relay_only') && cleanRev === 'main' && this.#pirateface.getEntry(cleanRepo)) {
      try {
        const dl = await this.#pirateface.download({ repo: cleanRepo, filename: cleanFile });
        if (autoStart && dl?.model_id) this.#autoStartDownloads.set(dl.model_id, { share: Boolean(autoShare) });
        return { source: 'pirateface', model_id: dl.model_id, state: this.state() };
      } catch {
        // Fall through to direct Hugging Face HTTPS if magnet lookup fails.
      }
    }

    const id = `hf:${cleanRepo.toLowerCase()}@${cleanRev}${cleanFile ? `/${cleanFile}` : ''}`;
    if (autoStart) this.#autoStartDownloads.set(id, { share: Boolean(autoShare) });
    await this.#transfers.startHfDownload({
      id,
      repo: cleanRepo,
      revision: cleanRev,
      file: cleanFile,
      hubUrl: this.#hubUrl,
    });
    return { source: 'huggingface', model_id: id, state: this.state() };
  }

  // Called when a download finishes: if the user asked for "Download & Run" on a GGUF, installs
  // llama-server if needed, starts the downloaded model, and shares it if its license allows.
  async onDownloadCompleted(dl) {
    const opts = this.#autoStartDownloads.get(dl?.model_id);
    if (!opts) return;
    this.#autoStartDownloads.delete(dl.model_id);
    if (!this.#managedEngine || typeof dl?.path !== 'string' || !dl.path.toLowerCase().endsWith('.gguf')) return;
    try {
      await this.#managedEngine.refresh();
      if (!this.#managedEngine.state().installed) {
        await this.#managedEngine.install();
      }
      await this.startManagedEngine(dl.path);
      if (opts.share) {
        const runningUrl = this.#managedEngine.state().url;
        const models = this.#registry.models().filter(m => m.engine === runningUrl);
        const allow = models.filter(m => allowsSharing(this.#licenses(m))).map(m => m.name);
        if (allow.length) {
          const shared = [...new Set([...this.#settings.get('shared_models'), ...allow])];
          await this.updateSettings({ shared_models: shared });
        }
      }
    } catch (err) {
      console.error('[managed-engine] auto-start after download failed:', err?.message || err);
    }
  }

  #waitForDownloadPeer(modelId, timeoutMs) {
    if (this.#network.downloadPeers(modelId).length) return Promise.resolve(true);
    return new Promise(resolve => {
      const done = found => {
        clearTimeout(timer);
        this.#network.off('changed', check);
        resolve(found);
      };
      const check = () => {
        if (this.#network.downloadPeers(modelId).length) done(true);
      };
      const timer = setTimeout(() => done(false), timeoutMs);
      timer.unref();
      this.#network.on('changed', check);
      check();
    });
  }

  findModel(query) {
    if (typeof query !== 'string' || !query.trim() || query.trim().length > 128) {
      throw new TransferError(400, 'Enter a model id or repository name to search for on the swarm');
    }
    const result = this.#network.findModel(query.trim());
    return { ...result, state: this.state() };
  }

  // Returns the top-level file/folder inside `models_dir` that owns `model`'s weights, or null
  // for models served from external engines/folders outside Sidecar's managed `models_dir`.
  #managedPathOf(model) {
    const modelsDir = this.#library?.modelsDir() ?? this.#transfers?.modelsDir() ?? null;
    if (!modelsDir || !model) return null;
    const root = resolve(modelsDir);
    const managed = this.#managedEngine?.state();
    const libEntry = model.model_id ? this.#library?.find(model.model_id) : null;
    const candidates = [
      typeof model.facts?.source === 'object' ? model.facts.source?.path : null,
      typeof model.facts?.source === 'object' ? model.facts.source?.paths?.[0] : null,
      model.facts?.path,
      typeof model.name === 'string' && isAbsolute(model.name) ? model.name : null,
      managed?.url && model.engine === managed.url ? managed.model_path : null,
      libEntry?.name ? join(root, libEntry.name) : null,
      model.seeded_only && model.name ? join(root, model.name) : null,
    ].filter(p => typeof p === 'string' && p.trim());
    for (const raw of candidates) {
      const abs = resolve(raw);
      const rel = relative(root, abs);
      if (!rel || rel.startsWith('..') || isAbsolute(rel)) continue;
      const top = rel.split(sep)[0];
      if (!top || top.startsWith('.')) continue;
      return join(root, top);
    }
    return null;
  }

  // Permanently deletes a downloaded/local model file or folder strictly inside `models_dir`.
  // Stops the built-in engine if it is serving that file, stops BitTorrent seeding, dismisses
  // matching download records, removes sibling split-GGUF shards if any, and rescans the library.
  async deleteLocalModel({ modelId = null, path = null } = {}) {
    const modelsDir = this.#library?.modelsDir() ?? this.#transfers?.modelsDir() ?? null;
    if (!modelsDir) throw new TransferError(409, 'Models folder is not configured');

    let candidatePath = typeof path === 'string' && path.trim() ? path.trim() : null;
    if (!candidatePath && typeof modelId === 'string' && modelId.trim()) {
      const id = modelId.trim();
      const found = this.#registry.models().find(m => m.model_id === id)
        ?? this.#library?.find(id)
        ?? null;
      if (found) candidatePath = this.#managedPathOf(found);
      if (!candidatePath) {
        const dl = [...(this.#transfers?.list() ?? []), ...(this.#pirateface?.listDownloads() ?? [])]
          .find(d => d.model_id === id && d.path);
        if (dl?.path) candidatePath = dl.path;
      }
    }
    if (!candidatePath) {
      throw new TransferError(400, 'Only models saved inside Sidecar\'s models folder can be deleted here');
    }

    let realRoot;
    let realTarget;
    try {
      realRoot = await realpath(modelsDir);
      realTarget = await realpath(candidatePath);
    } catch {
      throw new TransferError(404, 'Model files were not found on disk');
    }

    const rel = relative(realRoot, realTarget);
    if (!rel || rel.startsWith('..') || isAbsolute(rel)) {
      throw new TransferError(403, 'Refused to delete files outside Sidecar\'s models folder');
    }
    const topSeg = rel.split(sep)[0];
    if (!topSeg || topSeg.startsWith('.')) {
      throw new TransferError(403, 'Refused to delete internal folder');
    }
    const deleteTarget = join(realRoot, topSeg);

    // Stop built-in llama-server first if it has this model file open.
    const runningPath = this.#managedEngine?.state()?.model_path;
    if (runningPath) {
      try {
        const realRunning = await realpath(runningPath);
        if (realRunning === deleteTarget || realRunning.startsWith(`${deleteTarget}${sep}`)) {
          await this.#managedEngine.stop();
        }
      } catch {
        if (resolve(runningPath) === deleteTarget || resolve(runningPath).startsWith(`${deleteTarget}${sep}`)) {
          await this.#managedEngine.stop();
        }
      }
    }

    this.#pirateface?.stopSeedByPath?.(deleteTarget);

    for (const dl of this.#transfers?.list() ?? []) {
      const dlPath = dl.path ? resolve(dl.path) : '';
      if ((modelId && dl.model_id === modelId) || dlPath === deleteTarget || dlPath.startsWith(`${deleteTarget}${sep}`)) {
        this.#transfers.dismiss(dl.model_id);
      }
    }

    // If deleting a split-GGUF shard sitting directly in models_dir, remove all sibling shards too.
    const shardMatch = /^(.+)-\d{5}-of-(\d{5})\.gguf$/i.exec(topSeg);
    if (shardMatch) {
      const prefix = shardMatch[1];
      const total = shardMatch[2];
      try {
        const siblings = await readdir(realRoot);
        const re = new RegExp(`^${prefix.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}-\\d{5}-of-${total}\\.gguf$`, 'i');
        for (const name of siblings) {
          if (re.test(name)) await rm(join(realRoot, name), { force: true });
        }
      } catch {}
    }

    await rm(deleteTarget, { recursive: true, force: true });

    await Promise.allSettled([
      this.#library?.scan(),
      this.#managedEngine?.refresh(),
      this.refreshEngines(),
    ]);
    this.emit('changed');
    return { deleted: basename(deleteTarget), path: deleteTarget, state: this.state() };
  }

  async syncPirateFace({ force = true } = {}) {
    if (!this.#pirateface) throw new TransferError(409, 'PirateFace BitTorrent engine is not enabled');
    const status = await this.#pirateface.syncIndex({ force });
    return { pirateface: status, state: this.state() };
  }

  async downloadPirateFace({ repo = null, magnet = null, filename = null } = {}) {
    if (!this.#pirateface) throw new TransferError(409, 'PirateFace BitTorrent engine is not enabled');
    try {
      const download = await this.#pirateface.download({ repo, magnet, filename });
      return { source: 'pirateface', download, state: this.state() };
    } catch (err) {
      throw new TransferError(400, err?.message || String(err));
    }
  }

  async cancelDownload(modelId) {
    if (typeof modelId !== 'string') throw new TransferError(400, 'model_id must be a string');
    if (modelId.startsWith('pf:') && this.#pirateface) {
      this.#pirateface.cancel(modelId);
      return this.state();
    }
    if (!this.#transfers) throw new TransferError(409, 'P2P model downloads are not enabled');
    await this.#transfers.cancel(modelId);
    return this.state();
  }

  dismissDownload(modelId) {
    if (typeof modelId !== 'string') throw new TransferError(400, 'model_id must be a string');
    if (modelId.startsWith('pf:') && this.#pirateface) {
      this.#pirateface.dismiss(modelId);
      return this.state();
    }
    if (!this.#transfers) throw new TransferError(409, 'P2P model downloads are not enabled');
    this.#transfers.dismiss(modelId);
    return this.state();
  }

  // Shows a code for the owner to type on another of their machines, which pairs the two.
  openClusterPairing() {
    this.#cluster.openPairing();
    return this.state();
  }

  // Pairs with the connected peer `peerId` by the code its page shows.
  async pairClusterMachine(peerId, code) {
    await this.#cluster.pair(peerId, code);
    return this.state();
  }

  async startClusterEngine() {
    await this.#cluster.startEngine();
    return this.state();
  }

  async stopClusterEngine() {
    await this.#cluster.stopEngine();
    return this.state();
  }

  async startPipeline(opts = {}) {
    if (!this.#pipeline) throw new ChatError(409, 'Pipeline cluster is not enabled');
    await this.#pipeline.start(opts);
    await this.refreshEngines();
    return this.state();
  }

  async stopPipeline() {
    if (!this.#pipeline) throw new ChatError(409, 'Pipeline cluster is not enabled');
    await this.#pipeline.stop();
    await this.refreshEngines();
    return this.state();
  }

  async installPipelineEnv() {
    if (!this.#pipeline) throw new ChatError(409, 'Pipeline cluster is not enabled');
    await this.#pipeline.installEnv();
    return this.state();
  }

  async uninstallPipelineEnv() {
    if (!this.#pipeline) throw new ChatError(409, 'Pipeline cluster is not enabled');
    await this.#pipeline.uninstallEnv();
    return this.state();
  }

  // On-demand managed llama-server engine (server/managed-engine.js).
  async installManagedEngine() {
    if (!this.#managedEngine) throw new ChatError(409, 'Managed inference engine is not enabled');
    await this.#managedEngine.install();
    return this.state();
  }

  async startManagedEngine(modelPath = null) {
    if (!this.#managedEngine) throw new ChatError(409, 'Managed inference engine is not enabled');
    await this.#managedEngine.start(modelPath);
    await this.refreshEngines();
    return this.state();
  }

  async stopManagedEngine() {
    if (!this.#managedEngine) throw new ChatError(409, 'Managed inference engine is not enabled');
    await this.#managedEngine.stop();
    await this.refreshEngines();
    return this.state();
  }

  cancelManagedEngineInstall() {
    if (!this.#managedEngine) throw new ChatError(409, 'Managed inference engine is not enabled');
    this.#managedEngine.cancelInstall();
    return this.state();
  }

  async uninstallManagedEngine() {
    if (!this.#managedEngine) throw new ChatError(409, 'Managed inference engine is not enabled');
    await this.#managedEngine.uninstall();
    await this.refreshEngines();
    return this.state();
  }

  async stop() {
    // First, so no key holder's request starts while the rest stops.
    await this.#keyListener.close();
    this.#registry.close();
    this.#loaded.close();
    this.#sharing.stop();
    // Before the network: the helpers are told to stop while they can still be reached. The
    // engines are not listed again on the way out.
    this.#cluster.off('engines', this.#clusterEnginesChanged);
    this.#pipeline?.off('engines', this.#pipelineEnginesChanged);
    this.#managedEngine?.off('engines', this.#managedEngineChanged);
    await this.#cluster.stop();
    await this.#pipeline?.stopAll();
    await this.#managedEngine?.stop();
    await this.#starter.stop();
    await this.#network.stop();
  }
}
