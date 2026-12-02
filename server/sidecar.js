import { EventEmitter } from 'node:events';

import { ACTIVITY_PERIODS, activityRows, dayOf, periodStart } from '../lib/activity.js';
import { asCopy, isListingId, listingIdOf, listingOf, localListings, meetsPrecision, networkListings } from '../lib/listings.js';
import { farAboveTypical, suggestedPrice } from '../lib/pricing.js';
import { billedRequest } from '../lib/credits.js';
import { CREDIT_DECIMALS, fromBaseUnits } from '../lib/money.js';
import { DEFAULT_ROUTE, Reply, imageCount } from '../lib/protocol.js';
import { ROUTE_SORTS, replySpeed } from '../lib/provider-score.js';
import { betterSupportedCopy, fetchOf } from '../lib/standard-copy.js';
import { MAX_UNSIGNED_IN_A_ROW } from './accounting.js';
import { EngineError, modelIdOf } from './engines.js';
import { LOOKING_UP, allowsSharing, maySell, mayShare } from './licenses.js';
import { csvField } from './payments.js';
import { PeerDeclinedContent, PeerError, PeerExcluded, PeerIncapable, PeerShortOfCredit, PeerUnavailable } from './peers.js';
import { InvalidSettings } from './settings.js';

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
const NETWORK_SETTINGS = ['nostr_relays', 'dht_bootstrap', 'iroh_relays'];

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
export class Sidecar extends EventEmitter {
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
  #groups;
  #shell;
  #loaded;
  #apiKeys;
  #keyListener;
  // The activity rows as last worked out, for the day they were worked out on; dropped when the books change.
  #activity = null;

  constructor({ identity, settings, accounting, registry, network, moderator, licenses, starter, sharing, cashier, cluster, groups, loaded, apiKeys, keyListener, shell }) {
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
    this.#groups = groups;
    this.#shell = shell;
    this.#loaded = loaded;
    this.#apiKeys = apiKeys;
    this.#keyListener = keyListener;
    apiKeys.on('changed', () => this.emit('changed'));
    const booksChanged = () => {
      this.#activity = null;
      this.emit('changed');
    };
    network.on('changed', booksChanged);
    for (const event of ['changed', 'sold']) cashier.on(event, booksChanged);
    // Peers are told which models answer at once, so they can prefer this node for those.
    loaded.on('changed', () => {
      this.#network.republish();
      this.emit('changed');
    });
    cluster.on('changed', () => this.emit('changed'));
    // The cluster's engine is listed like any other once it runs, and dropped once it stops.
    cluster.on('engines', this.#clusterEnginesChanged);
    sharing.on('changed', () => this.emit('changed'));
    registry.on('due', () => this.#askCapabilities());
  }

  #clusterEnginesChanged = () => this.refreshEngines().catch(e => console.error('[cluster] could not list the engines again:', e));

  get peerId() {
    return this.#identity.peerId;
  }

  state() {
    const local = new Set(this.#registry.models().map(model => model.model_id));
    const { engine_keys: keys, ...settings } = this.#settings.all();
    const onNetwork = this.#network.models();
    const networkModels = onNetwork.filter(model => !local.has(model.model_id));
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
        cluster: this.#cluster.engineAt(engine.url),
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
      cluster: this.#cluster.state(),
      // The keyed API: where it listens, and every key with its limits and what it used; never a key itself.
      api_keys: { listener: this.#keyListener.state(), keys: this.#apiKeys.list() },
      // What the desktop app around this node offers; null for a node on its own.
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
    return {
      ...model,
      loaded: this.#loaded.of(model),
      share_requested: this.#settings.get('shared_models').includes(model.name),
      shared: this.#network.offers(model),
      shared_publicly: this.#network.offersPublicly(model),
      public_override: this.#settings.get('public_override').includes(model.name),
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

  detectEngines(ownPort) {
    return this.#registry.detect(ownPort);
  }

  // Asks the engines again what they serve, and tells peers.
  async refreshEngines() {
    await this.#registry.refresh(
      [...this.#settings.get('engines'), ...this.#cluster.engineUrls()],
      { sizes: this.#settings.get('model_sizes'), sources: this.#settings.get('model_sources'), quantizations: this.#settings.get('model_quantizations') },
    );
    await this.#loaded.check();
    // Does something only at the first listing after an upgrade from a version in which every model was shared.
    await this.#settings.carryOverSharing(this.#registry.models().map(model => model.name));
    // A model whose license is still being looked up is noted once the answer is in, which lists the engines again.
    const known = this.#registry.models().map(model => ({ model, license: this.#licenses(model) })).filter(({ license }) => license.provenance.status !== LOOKING_UP);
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
      this.#network.republish();
      this.emit('changed');
    });
  }

  async updateSettings(patch) {
    const before = this.#settings.all();
    const objections = await this.#cashier.objections(this.#settings.preview(patch));
    if (Object.keys(objections).length) throw new InvalidSettings(objections);
    // Only a change that names the address moves the listener, so one that cannot have its address
    // never holds up an unrelated setting; naming the same address again tries it once more.
    if (Object.hasOwn(patch, 'api_listen')) await this.#listenForKeys(patch.api_listen, before.api_listen);
    await this.#settings.update(patch);
    await this.#cashier.sync();
    const after = this.#settings.all();
    if (NETWORK_SETTINGS.some(key => !sameList(before[key], after[key]))) {
      await this.#network.stop();
      await this.#network.start();
    } else if (before.public_network !== after.public_network) {
      await this.#network.reconsider();
    }
    // Sharing a model again is the owner's way of having it asked once more what it can do.
    await this.#registry.askAgain(after.shared_models.filter(name => !before.shared_models.includes(name)));
    // Lookups that were turned on start when the models are described again, a new key is used
    // once the engine is asked again, and a stated size, source or quantization, or a mapped folder, is taken when the models are described.
    const described = ['model_sizes', 'model_sources', 'model_quantizations', 'engine_keys', 'engine_paths'].some(key => !sameMap(before[key], after[key]));
    if (described || !sameList(before.engines, after.engines) || before.license_lookup !== after.license_lookup) await this.refreshEngines();
    else this.#modelsChanged();
    if (before.start_at_login !== after.start_at_login) this.#shell?.setLoginItem?.(after.start_at_login);
    await this.#cluster.settingsChanged();
    this.#sharing.refresh();
    this.emit('changed');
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
      throw new InvalidSettings({ api_listen: `Could not listen there: ${e.message}` });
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
        const demand = e instanceof PeerError && !(e instanceof PeerDeclinedContent) && !(e instanceof PeerIncapable) && !(e instanceof PeerExcluded);
        if (demand && !signal?.aborted && !locals.length && remotes.length === 1) this.#network.wantedHere(remotes[0].model_id);
        throw e;
      }
    } catch (e) {
      if (e instanceof PeerDeclinedContent) throw new ChatError(CONTENT_REFUSED_STATUS, e.message);
      if (e instanceof PeerIncapable) throw new ChatError(INCAPABLE_STATUS, e.message);
      if (e instanceof PeerExcluded) throw new ChatError(EXCLUDED_STATUS, e.message);
      if (e instanceof PeerUnavailable) throw new ChatError(503, e.message);
      if (e instanceof PeerShortOfCredit) throw new ChatError(502, e.message, { code: INSUFFICIENT_CREDIT, retry_max_tokens: e.retryMaxTokens });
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

  // The models a key may use, as the model lists read them from the state.
  modelsFor(key) {
    const { engines, network_models: networkModels } = this.state();
    const allowed = model => !key.limits.models || key.limits.models.includes(model.name);
    return { engines: engines.map(engine => ({ ...engine, models: engine.models.filter(allowed) })), network_models: networkModels.filter(allowed) };
  }

  // Answers a request through an API key as `infer` answers the owner's, local engines first and
  // then peers, within the key's limits: only the models it names, no reply past the tokens its
  // day has left, no peer above its price. A key holder is a stranger, so what it sends is checked
  // as a peer's is before any engine reads it, images refused unless `peer_images` takes them, and
  // its request never buys credit with the owner's money. What it used is counted against the key, as both sides of a peer request bill it.
  async inferForKey(key, { model, request, mode, route, onDelta, signal }) {
    this.#apiKeys.assertModels(key, [model, ...route.models]);
    if (imageCount(request) && !this.#settings.get('peer_images')) throw new ChatError(INCAPABLE_STATUS, IMAGES_DECLINED);
    if (!(await this.#moderator.check(request)).allowed) {
      // The moderator has counted the refusal by category; nothing of the request is logged or kept.
      this.emit('changed');
      throw new ChatError(CONTENT_REFUSED_STATUS, CONTENT_DECLINED);
    }
    const left = this.#apiKeys.replyTokensLeft(key);
    const asked = left !== null && request.max_tokens > left ? { ...request, max_tokens: left } : request;
    const result = await this.infer({ model, request: asked, mode, route: cappedRoute(route, key.limits.max_price_per_million), mayPay: false, onDelta, signal });
    const billed = billedRequest(asked, result.reply, result.usage ? { usage: result.usage } : { error: 'cut short' });
    this.#apiKeys.used(key.id, { prompt_tokens: billed.prompt, completion_tokens: billed.reply, credits: result.credits });
    return result;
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

  async stop() {
    // First, so no key holder's request starts while the rest stops.
    await this.#keyListener.close();
    this.#registry.close();
    this.#loaded.close();
    this.#sharing.stop();
    // Before the network: the helpers are told to stop while they can still be reached. The
    // engines are not listed again on the way out.
    this.#cluster.off('engines', this.#clusterEnginesChanged);
    await this.#cluster.stop();
    await this.#starter.stop();
    await this.#network.stop();
  }
}
