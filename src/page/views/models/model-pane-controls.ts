// The Models view's details pane: its tabs, and the controls its tabs draw (downloads, seeding,
// prices and the facts an owner states). Wired once, on the pane.
import { cancelModelDownload, dismissModelDownload, downloadModel, pauseModelDownload, resumeModelDownload } from '../../store/actions/models.ts';
import { startManagedEngine } from '../../store/actions/settings.ts';
import { allModels } from '../../store/selectors.ts';
import { getState, update } from '../../store/store.ts';
import { copyText, wireCopyButtons } from '../../components/copy-button.ts';
import { $ } from '../../components/dom.ts';
import { wireTablistKeys } from '../../components/tabs.ts';
import { managedEngineAction } from '../settings/engines.ts';
import { escalateModelToPool } from '../gpu-pool/pool-controls.ts';
import { AS_SOME_CREDITS } from '../settings/setting-readers.ts';
import { modelsPaneControl } from '../shell/sidebar.ts';
import { BYTES_PER_GB, PRICE_PARTS } from './model-facts.ts';
import { numberIn, setPerModel, typedPrice } from './model-entries.ts';
import { leastBits, selectedRow } from './model-pane.ts';
import { loadModel, revealRow, typedRunOption, unloadModel } from './model-loading.ts';
import { modelDownloadAction, renderModelSelection, renderModelsAlert, restrictSharing, saveSharing, setModelSeeding } from './models-view.ts';

// Wires the pane's tabs and controls; mountModelsView calls it once.
export function mountModelPane() {
  $('model-tabs').addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    const tab = e.target.closest<HTMLElement>('[data-tab]');
    if (!tab) return;
    update({ modelTab: tab.dataset.tab });
    modelsPaneControl.expand();
    renderModelSelection();
  });
  wireTablistKeys($('model-tabs'), tab => {
    update({ modelTab: tab.dataset.tab });
    modelsPaneControl.expand();
    renderModelSelection();
  });

  $('model-pane').addEventListener('change', (e: Event & { target: HTMLInputElement }) => {
    const seedBox = e.target.closest<HTMLInputElement>('[data-toggle-seed]');
    if (seedBox) {
      const name = seedBox.dataset.toggleSeed;
      const model = allModels().find(m => m.local && m.name === name);
      if (model) return setModelSeeding(seedBox, model, seedBox.checked);
      return;
    }
    const override = e.target.closest<HTMLInputElement>('[data-public-override]');
    if (override) {
      const name = override.dataset.publicOverride;
      const others = getState().node.settings.public_override.filter(other => other !== name);
      return saveSharing(override, { public_override: override.checked ? [...others, name] : others });
    }
    if (e.target.id === 'model-api-route') {
      update({ apiRoute: e.target.value || null });
      renderModelSelection();
      $('model-api-route')?.focus();
      return;
    }
    if (e.target.id !== 'least-bits') return;
    if (e.target.value) leastBits.set(e.target.dataset.listing, Number(e.target.value));
    else leastBits.delete(e.target.dataset.listing);
    renderModelSelection();
  });

  wireCopyButtons($('model-inspector-head'));
  // The inspector's own chat action does what the toolbar's does.
  $('model-inspector-actions').addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    if (e.target.closest('[data-inspector-chat]')) $('chat-selected').click();
  });
  $('model-pane').addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    const splitRepo = e.target.closest<HTMLElement>('[data-split-in-pool]')?.dataset.splitInPool;
    if (splitRepo) return void escalateModelToPool(splitRepo);
    const copy = e.target.closest<HTMLElement>('[data-copy]');
    if (copy) return copyText(copy, copy.dataset.copy);
    const load = e.target.closest<HTMLElement>('[data-model-load]');
    if (load) {
      return loadModel(selectedRow(), load, renderModelsAlert, {
        ...(typedRunOption($('model-load-ctx') as HTMLInputElement) !== undefined && { ctx_size: typedRunOption($('model-load-ctx') as HTMLInputElement) }),
        ...(typedRunOption($('model-load-ngl') as HTMLInputElement) !== undefined && { gpu_layers: typedRunOption($('model-load-ngl') as HTMLInputElement) }),
      });
    }
    const unload = e.target.closest<HTMLElement>('[data-model-unload]');
    if (unload) return unloadModel(unload, renderModelsAlert);
    if (e.target.closest('[data-model-reveal]')) return revealRow(selectedRow(), renderModelsAlert);
    const startManaged = e.target.closest<HTMLElement>('[data-managed-start]');
    if (startManaged) return managedEngineAction(startManagedEngine, { model_path: startManaged.dataset.managedStart }, startManaged);
    const startDl = e.target.closest<HTMLElement>('[data-download-model]');
    if (startDl) return modelDownloadAction(downloadModel, startDl.dataset.downloadModel, startDl);
    const startHf = e.target.closest<HTMLElement>('[data-download-hf]');
    if (startHf) return modelDownloadAction(downloadModel, startHf.dataset.downloadHf, startHf, { allow_hf_fallback: true });
    const cancelDl = e.target.closest<HTMLElement>('[data-download-cancel]');
    if (cancelDl) return modelDownloadAction(cancelModelDownload, cancelDl.dataset.downloadCancel, cancelDl);
    const pauseDl = e.target.closest<HTMLElement>('[data-download-pause]');
    if (pauseDl) return modelDownloadAction(pauseModelDownload, pauseDl.dataset.downloadPause, pauseDl);
    const resumeDl = e.target.closest<HTMLElement>('[data-download-resume]');
    if (resumeDl) return modelDownloadAction(resumeModelDownload, resumeDl.dataset.downloadResume, resumeDl);
    const dlSeed = e.target.closest<HTMLElement>('[data-dl-toggle-seed]');
    if (dlSeed) {
      const key = dlSeed.dataset.dlToggleSeed;
      const enable = dlSeed.dataset.dlSeedEnable === '1';
      const match = allModels().find(m => m.local && (m.name === key || m.repository === key || m.converted_from === key));
      return setModelSeeding(dlSeed, match ?? { name: key }, enable);
    }
    const dismissDl = e.target.closest<HTMLElement>('[data-download-dismiss]');
    if (dismissDl) return modelDownloadAction(dismissModelDownload, dismissDl.dataset.downloadDismiss, dismissDl);
    const price = e.target.closest<HTMLElement>('[data-set-price]');
    if (price) {
      const fields = PRICE_PARTS.map(([part]) => $(`model-price-${part}`));
      return setPerModel(price, 'model_base_prices', fields, price.dataset.setPrice, typedPrice(fields), AS_SOME_CREDITS.invalid);
    }
    const unshare = e.target.closest<HTMLElement>('[data-unshare]');
    if (unshare) return restrictSharing(unshare, [unshare.dataset.unshare], 'off');
    const quantization = e.target.closest<HTMLElement>('[data-set-quantization]');
    if (quantization) return setPerModel(quantization, 'model_quantizations', [$('model-quantization')], quantization.dataset.setQuantization, ($('model-quantization') as HTMLSelectElement).value || undefined);
    const source = e.target.closest<HTMLElement>('[data-set-source]');
    if (source) return setPerModel(source, 'model_sources', [$('model-source')], source.dataset.setSource, ($('model-source') as HTMLInputElement).value.trim() || undefined);
    const size = e.target.closest<HTMLElement>('[data-set-size]');
    if (size) {
      const field = $('model-size') as HTMLInputElement;
      if (field.validity.badInput) {
        field.setAttribute('aria-invalid', 'true');
        const container = size.closest('dd');
        container?.querySelectorAll('.saved-pill, .inline-err').forEach(el => el.remove());
        const errEl = document.createElement('span');
        errEl.className = 'inline-err';
        errEl.textContent = 'Enter a number of gigabytes';
        size.insertAdjacentElement('afterend', errEl);
        return;
      }
      const gigabytes = numberIn(field);
      return setPerModel(size, 'model_sizes', [field], size.dataset.setSize, gigabytes === undefined ? undefined : Math.round(gigabytes * BYTES_PER_GB));
    }
  });
}
