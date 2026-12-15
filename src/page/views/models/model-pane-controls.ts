// The Models view's details pane: its tabs, and the controls its tabs draw (downloads, seeding,
// speed caps, prices and the facts an owner states). Wired once, on the pane.
import { cancelModelDownload, dismissModelDownload, downloadModel } from '../../store/actions/models.ts';
import { startManagedEngine } from '../../store/actions/settings.ts';
import { allModels } from '../../store/selectors.ts';
import { getState, update } from '../../store/store.ts';
import { copyText } from '../../components/copy-button.ts';
import { $ } from '../../components/dom.ts';
import { wireTablistKeys } from '../../components/tabs.ts';
import { managedEngineAction } from '../settings/engines.ts';
import { AS_SOME_CREDITS } from '../settings/setting-readers.ts';
import { modelsPaneControl } from '../shell/sidebar.ts';
import { BYTES_PER_GB, PRICE_PARTS } from './model-facts.ts';
import { numberIn, setPerModel, typedPrice } from './model-entries.ts';
import { leastBits } from './model-pane.ts';
import { modelDownloadAction, renderModels, renderModelSelection, saveSharing, shareModels } from './models-view.ts';
import { parseMbpsToBps, promptTorrentLimits, saveTorrentLimit, setModelSeeding } from './torrent-limits.ts';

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

  $('model-pane').addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    const copy = e.target.closest<HTMLElement>('[data-copy]');
    if (copy) return copyText(copy, copy.dataset.copy);
    const startManaged = e.target.closest<HTMLElement>('[data-managed-start]');
    if (startManaged) return managedEngineAction(startManagedEngine, { model_path: startManaged.dataset.managedStart }, startManaged);
    const startDl = e.target.closest<HTMLElement>('[data-download-model]');
    if (startDl) return modelDownloadAction(downloadModel, startDl.dataset.downloadModel, startDl);
    const startHf = e.target.closest<HTMLElement>('[data-download-hf]');
    if (startHf) return modelDownloadAction(downloadModel, startHf.dataset.downloadHf, startHf, { allow_hf_fallback: true });
    const cancelDl = e.target.closest<HTMLElement>('[data-download-cancel]');
    if (cancelDl) return modelDownloadAction(cancelModelDownload, cancelDl.dataset.downloadCancel, cancelDl);
    const dlLimit = e.target.closest<HTMLElement>('[data-dl-speed-limit]');
    if (dlLimit) {
      return promptTorrentLimits(
        dlLimit,
        dlLimit.dataset.dlSpeedLimit,
        Number(dlLimit.dataset.dlCurDl) || null,
        Number(dlLimit.dataset.dlCurUl) || null,
      );
    }
    const dlSeed = e.target.closest<HTMLElement>('[data-dl-toggle-seed]');
    if (dlSeed) {
      const key = dlSeed.dataset.dlToggleSeed;
      const enable = dlSeed.dataset.dlSeedEnable === '1';
      const match = allModels().find(m => m.local && (m.name === key || m.repository === key || m.converted_from === key));
      return setModelSeeding(dlSeed, match ?? { name: key }, enable);
    }
    const dismissDl = e.target.closest<HTMLElement>('[data-download-dismiss]');
    if (dismissDl) return modelDownloadAction(dismissModelDownload, dismissDl.dataset.downloadDismiss, dismissDl);
    const setLimit = e.target.closest<HTMLElement>('[data-set-torrent-limit]');
    if (setLimit) {
      const dlBps = parseMbpsToBps(($('torrent-dl-limit') as HTMLInputElement)?.value);
      const ulBps = parseMbpsToBps(($('torrent-ul-limit') as HTMLInputElement)?.value);
      if (Number.isNaN(dlBps) || Number.isNaN(ulBps)) {
        update({ modelsError: 'Torrent speed caps must be non-negative numbers in MB/s (or blank for Unlimited).' });
        renderModels();
        return;
      }
      return saveTorrentLimit(setLimit, setLimit.dataset.setTorrentLimit, { download_bps: dlBps, upload_bps: ulBps });
    }
    const clearLimit = e.target.closest<HTMLElement>('[data-clear-torrent-limit]');
    if (clearLimit) {
      return saveTorrentLimit(clearLimit, clearLimit.dataset.clearTorrentLimit, { download_bps: null, upload_bps: null });
    }
    const price = e.target.closest<HTMLElement>('[data-set-price]');
    if (price) {
      const fields = PRICE_PARTS.map(([part]) => $(`model-price-${part}`));
      return setPerModel(price, 'model_base_prices', fields, price.dataset.setPrice, typedPrice(fields), AS_SOME_CREDITS.invalid);
    }
    const unshare = e.target.closest<HTMLElement>('[data-unshare]');
    if (unshare) return shareModels(unshare, getState().node.settings.shared_models.filter(name => name !== unshare.dataset.unshare));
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
    const button = e.target.closest<HTMLElement>('[data-share-all]');
    if (!button) return;
    const engine = getState().node.engines.find(listed => listed.url === button.dataset.shareAll);
    const shareable = engine.models.filter(model => model.shareable).map(model => model.name);
    shareModels(button, [...new Set([...getState().node.settings.shared_models, ...shareable])]);
  });
}
