// Changing the owner's settings, one change at a time, and applying each to the parts of the
// node it concerns.
import { isDeepStrictEqual } from 'node:util';

import { InvalidSettingsError } from '../../config/settings-store.ts';
import { log } from '../../core/logger.ts';

// Settings the swarm is joined with; it is joined afresh when one changes.
const NETWORK_SETTINGS = ['nostr_relays', 'dht_bootstrap', 'iroh_relays', 'privacy_relay_only'];

const sameList = (a, b) => a.length === b.length && a.every((value, i) => value === b[i]);

// Changes the owner's settings one change at a time, and applies each to the parts of the node
// it concerns: the keyed API's address before it is saved, then the swarm, the
// engines and models, the desktop shell, the cluster and pipeline, and what peers are told.
// `refreshEngines` and `modelsChanged` are the node's own; `changed` tells the page.
export class SettingsService {
  #settings;
  #keyListener;
  #network;
  #registry;
  #library;
  #managedEngine;
  #cluster;
  #pipeline;
  #sharing;
  #shell;
  #refreshEngines;
  #modelsChanged;
  #changed;
  #updating = Promise.resolve();

  constructor({
    settings, keyListener, network, registry, library, managedEngine, cluster, pipeline, sharing, shell, refreshEngines, modelsChanged, changed,
  }) {
    this.#settings = settings;
    this.#keyListener = keyListener;
    this.#network = network;
    this.#registry = registry;
    this.#library = library;
    this.#managedEngine = managedEngine;
    this.#cluster = cluster;
    this.#pipeline = pipeline;
    this.#sharing = sharing;
    this.#shell = shell;
    this.#refreshEngines = refreshEngines;
    this.#modelsChanged = modelsChanged;
    this.#changed = changed;
  }

  // A change asked over the HTTP API, which anything on this machine can reach without a token,
  // may not grant trust or name a program to run: `own_machines` only shortens (a machine joins
  // by pairing, `Pairing` in src/server/cluster/cluster.ts), and `pipeline_python` is cleared,
  // kept, or set to a program the owner chose in the native picker (`wasPicked`).
  assertOwnerMaySet(patch, { wasPicked }: { wasPicked: (path: string) => boolean }) {
    const errors: Record<string, string> = {};
    if (Array.isArray(patch?.own_machines)) {
      const now = this.#settings.get('own_machines');
      if (patch.own_machines.some(id => !now.includes(id))) {
        errors.own_machines = 'A machine joins My Devices only by pairing with the code it shows; here the list can only be shortened';
      }
    }
    const python = patch?.pipeline_python;
    if (typeof python === 'string' && python !== '' && python !== this.#settings.get('pipeline_python') && !wasPicked(python)) {
      errors.pipeline_python = 'Choose the Python program with the file picker, or set it in settings.json while the node is stopped';
    }
    if (Object.keys(errors).length) throw new InvalidSettingsError(errors);
  }

  update(patch) {
    const running = this.#updating.catch(() => {}).then(() => this.#update(patch));
    this.#updating = running.catch(() => {});
    return running;
  }

  async #update(patch) {
    const before = this.#settings.all();
    this.#settings.preview(patch);
    // Only a change that names the address moves the listener, so one that cannot have its address
    // never holds up an unrelated setting; naming the same address again tries it once more.
    if (Object.hasOwn(patch, 'api_listen')) await this.#listenForKeys(patch.api_listen, before.api_listen);
    await this.#settings.update(patch);
    const after = this.#settings.all();
    if (NETWORK_SETTINGS.some(key => !isDeepStrictEqual(before[key], after[key]))) {
      await this.#network.stop();
      await this.#network.start();
    } else if (before.public_network !== after.public_network || !isDeepStrictEqual(before.blocked_peers, after.blocked_peers)) {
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
      || before.pipeline_own_helper !== after.pipeline_own_helper
      || before.pipeline_helper !== after.pipeline_helper
      || before.pipeline_helper_cached_only !== after.pipeline_helper_cached_only
      || !isDeepStrictEqual(before.pipeline_helper_models, after.pipeline_helper_models)
      || before.pipeline_max_vram_gb !== after.pipeline_max_vram_gb
      || before.pipeline_gpu_devices !== after.pipeline_gpu_devices
      || JSON.stringify(before.pipeline_gpu_configs) !== JSON.stringify(after.pipeline_gpu_configs)
      || before.pipeline_max_shard_cache_gb !== after.pipeline_max_shard_cache_gb
      || !isDeepStrictEqual(before.unseeded_models, after.unseeded_models)
      || before.share_model_files !== after.share_model_files
      || before.seed_models_dir !== after.seed_models_dir
      || !isDeepStrictEqual(before.public_override, after.public_override)
    ) this.#network.republish();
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
