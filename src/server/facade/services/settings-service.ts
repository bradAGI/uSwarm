// Changing the owner's settings, one change at a time, and applying each to the parts of the
// node it concerns.
import { isDeepStrictEqual } from 'node:util';

import { InvalidSettingsError } from '../../config/settings-store.ts';
import { log } from '../../core/logger.ts';

// Settings the swarm is joined with; it is joined afresh when one changes.
const NETWORK_SETTINGS = ['nostr_relays', 'dht_bootstrap', 'iroh_relays', 'privacy_relay_only'];

const sameList = (a, b) => a.length === b.length && a.every((value, i) => value === b[i]);

// Changes the owner's settings one change at a time, and applies each to the parts of the node
// it concerns: the keyed API's address before it is saved, then the cashier, the swarm, the
// engines and models, the desktop shell, the cluster and pipeline, what peers are told and what
// is seeded. `refreshEngines`, `modelsChanged` and `syncBitTorrentSeeds` are the node's own;
// `changed` tells the page.
export class SettingsService {
  #settings;
  #cashier;
  #keyListener;
  #network;
  #registry;
  #library;
  #managedEngine;
  #cluster;
  #pipeline;
  #torrentIndex;
  #sharing;
  #shell;
  #refreshEngines;
  #modelsChanged;
  #syncBitTorrentSeeds;
  #changed;
  #updating = Promise.resolve();

  constructor({
    settings, cashier, keyListener, network, registry, library, managedEngine, cluster, pipeline, torrentIndex, sharing, shell, refreshEngines, modelsChanged,
    syncBitTorrentSeeds, changed,
  }) {
    this.#settings = settings;
    this.#cashier = cashier;
    this.#keyListener = keyListener;
    this.#network = network;
    this.#registry = registry;
    this.#library = library;
    this.#managedEngine = managedEngine;
    this.#cluster = cluster;
    this.#pipeline = pipeline;
    this.#torrentIndex = torrentIndex;
    this.#sharing = sharing;
    this.#shell = shell;
    this.#refreshEngines = refreshEngines;
    this.#modelsChanged = modelsChanged;
    this.#syncBitTorrentSeeds = syncBitTorrentSeeds;
    this.#changed = changed;
  }

  update(patch) {
    const running = this.#updating.catch(() => {}).then(() => this.#update(patch));
    this.#updating = running.catch(() => {});
    return running;
  }

  async #update(patch) {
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
    if (described || !sameList(before.engines, after.engines) || before.license_lookup !== after.license_lookup) await this.#refreshEngines();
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
    ) this.#syncBitTorrentSeeds();
    if (before.privacy_relay_only !== after.privacy_relay_only || !sameList(before.dht_bootstrap, after.dht_bootstrap)) {
      if (after.privacy_relay_only || after.dht_bootstrap.length === 0) this.#torrentIndex?.stopBackgroundCrawl();
      else this.#torrentIndex?.startBackgroundCrawl();
    }
    if (!isDeepStrictEqual(before.torrent_limits, after.torrent_limits)) {
      this.#torrentIndex?.syncTorrentLimits();
    }
    this.#sharing.refresh();
    this.#changed();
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
        log.error(`[api keys] the keyed API is not listening: ${restoring.message}`);
      });
      throw new InvalidSettingsError({ api_listen: `Could not listen there: ${e.message}` });
    }
  }
}
