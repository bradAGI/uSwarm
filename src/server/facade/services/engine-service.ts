// The engines this node lists and the models they serve: listing them again, telling peers and
// the page, and asking models about to be shared what they can do.
import { LOOKING_UP, allowsSharing } from '../../models/licenses.ts';
import { log } from '../../core/logger.ts';

// The engines this node lists and the models they serve: listing them again (the owner's
// engines with those the cluster, the pipeline and the managed engine run), telling peers and the
// page, and asking models about to be shared what they can do. `changed` tells the page.
export class EngineService {
  #settings;
  #registry;
  #network;
  #licenses;
  #loaded;
  #library;
  #cluster;
  #pipeline;
  #managedEngine;
  #changed;

  constructor({ settings, registry, network, licenses, loaded, library, cluster, pipeline, managedEngine, changed }) {
    this.#settings = settings;
    this.#registry = registry;
    this.#network = network;
    this.#licenses = licenses;
    this.#loaded = loaded;
    this.#library = library;
    this.#cluster = cluster;
    this.#pipeline = pipeline;
    this.#managedEngine = managedEngine;
    this.#changed = changed;
  }

  detect(ownPort) {
    return this.#registry.detect(ownPort);
  }

  // Asks the engines again what they serve, and tells peers.
  async refresh() {
    await this.#registry.refresh(
      [...this.#settings.get('engines'), ...this.#cluster.engineUrls(), ...(this.#pipeline?.engineUrls() ?? []), ...(this.#managedEngine?.engineUrls() ?? [])],
      { sizes: this.#settings.get('model_sizes'), sources: this.#settings.get('model_sources'), quantizations: this.#settings.get('model_quantizations') },
    );
    await this.#loaded.check();
    await this.#library?.scan();
    // Exclude remote GPU Pool co-op bridges from auto-sharing and carry-over: those forward to a
    // remote pool head and must never be re-shared as local models.
    const ownModels = this.#registry.entries()
      .filter(({ url }) => this.#pipeline?.engineAt(url)?.mode !== 'pipeline-coop')
      .map(({ model }) => model);
    // Does something only at the first listing after an upgrade from a version in which every model was shared.
    await this.#settings.carryOverSharing(ownModels.map(model => model.name));
    // A model whose own or base license is still being looked up is noted once all answers are in.
    const isLookingUp = license => license.provenance.status === LOOKING_UP
      || (license.base_check?.bases.some(base => base.provenance?.status === LOOKING_UP) ?? false);
    const known = ownModels.map(model => ({ model, license: this.#licenses(model) })).filter(({ license }) => !isLookingUp(license));
    await this.#settings.noteListed(known.map(({ model, license }) => ({ name: model.name, allowed: allowsSharing(license) })));
    this.modelsChanged();
  }

  // Tells peers and the page what this node now serves, and finds out whether the models
  // about to be shared can chat. Asking a model can take as long as loading it, so
  // nothing waits for the answers: a model is offered once its answer is in.
  modelsChanged() {
    this.#network.republish();
    this.#changed();
    this.askCapabilities();
  }

  askCapabilities() {
    this.#registry.askCapabilities(model => this.#network.wouldOffer(model)).then(async learned => {
      if (!learned) return;
      // Answering loaded the model, so whether it is loaded is asked again.
      await this.#loaded.check();
      await this.#library?.scan();
      this.#network.republish();
      this.#changed();
    }).catch(e => log.error('[models] asking model capabilities failed:', e));
  }
}
