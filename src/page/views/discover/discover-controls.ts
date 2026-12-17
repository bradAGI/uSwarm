// Discover's controls: search, filters, sorting, tabs, the list and the detail pane.
import { cancelModelDownload, dismissModelDownload, findModels, pauseModelDownload, resumeModelDownload } from '../../store/actions/models.ts';
import { startManagedEngine } from '../../store/actions/settings.ts';
import { nextSort } from '../../shared/ui/table-sort.ts';
import { receiveNodeState } from '../../store/actions/node.ts';
import { allModels } from '../../store/selectors.ts';
import { DISCOVER_VIEW_KEY, storage } from '../../store/storage.ts';
import { getState, update } from '../../store/store.ts';
import { escalateModelToPool, openLiveChatModel } from '../gpu-pool/pool-controls.ts';
import { copyText } from '../../components/copy-button.ts';
import { wireTablistKeys } from '../../components/tabs.ts';
import { $ } from '../../components/dom.ts';
import { wireTableSorts } from '../../components/data-table.ts';
import { modelDownloadAction, setModelSeeding } from '../models/models-view.ts';
import { findOnDht, renderWanted } from '../models/wanted.ts';
import { managedEngineAction } from '../settings/engines.ts';
import { showSettingsSection } from '../settings/settings-form.ts';
import { discoverPaneControl, switchView } from '../shell/sidebar.ts';
import { renderDiscoverDetail } from './discover-detail.ts';
import {
  discoverKeyOf, inspectDiscoverRepo, loadDiscover, loadMoreDiscover, openDiscover, probeDhtQuietly,
  renderDiscover, renderDiscoverAlert, selectedDiscoverItem, sortedDiscoverItems, startDiscoverPull,
} from './discover-list.ts';

// Wires this view's controls; app.ts calls it once, in page order.
export function mountDiscoverControls() {
  // The files, downloads and Wanted tables; the list of models has its own sort (above).
  wireTableSorts($('view-discover'), table => (table === 'wanted-table' ? renderWanted() : renderDiscoverDetail()));
  $('discover-head').addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    const key = e.target.closest<HTMLElement>('[data-discover-sort]')?.dataset.discoverSort;
    if (!key) return;
    update({ discoverView: nextSort(getState().discoverView, key) });
    storage.write(DISCOVER_VIEW_KEY, getState().discoverView);
    const scroller = $('discover-scroll');
    if (scroller) scroller.scrollTop = 0;
    renderDiscover();
  });
  $('discover-source').addEventListener('change', (e: Event & { target: HTMLSelectElement }) => {
    update({ discoverWantedMode: false });
    update({ discoverSource: e.target.value });
    update({ discoverSelected: null });
    loadDiscover();
  });
  $('discover-format').addEventListener('change', (e: Event & { target: HTMLSelectElement }) => {
    update({ discoverWantedMode: false });
    update({ discoverFormat: e.target.value });
    update({ discoverSelected: null });
    loadDiscover();
  });
  $('discover-wanted-toggle').addEventListener('click', () => {
    update({ discoverWantedMode: !getState().discoverWantedMode });
    renderDiscover();
  });
  $('discover-sort').addEventListener('change', (e: Event & { target: HTMLSelectElement }) => {
    update({ discoverSort: e.target.value });
    update({ discoverView: { sort: null, descending: false } });
    storage.write(DISCOVER_VIEW_KEY, getState().discoverView);
    loadDiscover();
  });
  $('discover-go').addEventListener('click', () => {
    update({ discoverQuery: ($('discover-search') as HTMLInputElement).value.trim() });
    update({ discoverRevision: 'main' });
    update({ discoverSelected: null });
    loadDiscover();
  });
  $('discover-search').addEventListener('keydown', e => {
    if (e.key !== 'Enter') return;
    update({ discoverQuery: ($('discover-search') as HTMLInputElement).value.trim() });
    update({ discoverRevision: 'main' });
    update({ discoverSelected: null });
    loadDiscover();
  });

  $('discover-more').addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    if (e.target.closest<HTMLElement>('#discover-load-more')) loadMoreDiscover();
  });
  $('discover-scroll').addEventListener('scroll', (e: Event & { currentTarget: HTMLElement }) => {
    if (getState().discoverWantedMode || getState().discoverLoading || getState().discoverLoadingMore || !getState().discoverHasMore) return;
    const el = e.currentTarget;
    if (el.scrollTop + el.clientHeight >= el.scrollHeight - 240) loadMoreDiscover();
  }, { passive: true });

  $('discover-tbody').addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    const cancel = e.target.closest<HTMLElement>('[data-download-cancel]');
    if (cancel) return modelDownloadAction(cancelModelDownload, cancel.dataset.downloadCancel, cancel);
    const pause = e.target.closest<HTMLElement>('[data-download-pause]');
    if (pause) return modelDownloadAction(pauseModelDownload, pause.dataset.downloadPause, pause);
    const resume = e.target.closest<HTMLElement>('[data-download-resume]');
    if (resume) return modelDownloadAction(resumeModelDownload, resume.dataset.downloadResume, resume);
    // A model already on this device is opened in the Library, not downloaded again.
    if (e.target.closest('[data-discover-library]')) return switchView('models', 'local');
    const p2p = e.target.closest<HTMLButtonElement>('[data-discover-p2p]');
    if (p2p) return startDiscoverPull({ swarmModelId: p2p.dataset.discoverP2p, repo: p2p.dataset.discoverRepo || null, button: p2p });
    const pull = e.target.closest<HTMLButtonElement>('[data-discover-pull]');
    if (pull) return startDiscoverPull({ repo: pull.dataset.discoverPull, button: pull });
    const inspectBtn = e.target.closest<HTMLElement>('[data-discover-inspect]');
    if (inspectBtn) {
      update({ discoverSelected: inspectBtn.dataset.discoverInspect.toLowerCase() });
      update({ discoverRevision: 'main' });
      update({ discoverTab: 'files' });
      discoverPaneControl.expand();
      inspectDiscoverRepo(inspectBtn.dataset.discoverInspect, 'main');
      probeDhtQuietly(inspectBtn.dataset.discoverInspect);
      renderDiscover();
      return;
    }
    const tr = e.target.closest<HTMLElement>('tr[data-dkey]');
    if (!tr) return;
    update({ discoverSelected: tr.dataset.dkey });
    update({ discoverRevision: 'main' });
    update({ discoverTab: 'files' });
    discoverPaneControl.expand();
    const item = selectedDiscoverItem();
    if (item?.repo && !item.swarm_downloadable) {
      inspectDiscoverRepo(item.repo, 'main');
      probeDhtQuietly(item.repo);
    }
    renderDiscover();
  });
  $('discover-tbody').addEventListener('keydown', e => {
    const rows = sortedDiscoverItems();
    if (!rows.length) return;
    if (!['ArrowDown', 'ArrowUp', 'Home', 'End', 'Enter'].includes(e.key)) return;
    e.preventDefault();
    const idx = rows.findIndex(item => discoverKeyOf(item) === getState().discoverSelected);
    if (e.key === 'Enter') {
      const item = rows[idx >= 0 ? idx : 0];
      if (!item) return;
      if (item.swarm_downloadable) startDiscoverPull({ swarmModelId: item.swarm_model_id, repo: item.repo });
      else if (item.repo && !item.gated) {
        update({ discoverTab: 'files' });
        discoverPaneControl.expand();
        inspectDiscoverRepo(item.repo, 'main');
        renderDiscover();
      }
      return;
    }
    const nextIdx = e.key === 'Home' ? 0
      : e.key === 'End' ? rows.length - 1
        : e.key === 'ArrowDown' ? Math.min(rows.length - 1, idx < 0 ? 0 : idx + 1)
          : Math.max(0, idx < 0 ? 0 : idx - 1);
    const nextItem = rows[nextIdx];
    update({ discoverSelected: discoverKeyOf(nextItem) });
    update({ discoverRevision: 'main' });
    if (nextItem.repo && !nextItem.swarm_downloadable) inspectDiscoverRepo(nextItem.repo, 'main');
    renderDiscover();
    $('discover-tbody').querySelector(`tr[data-dkey="${CSS.escape(getState().discoverSelected)}"]`)?.scrollIntoView({ block: 'nearest' });
  });
  $('discover-tabs').addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    const tab = e.target.closest<HTMLElement>('[data-dtab]');
    if (!tab) return;
    update({ discoverTab: tab.dataset.dtab });
    discoverPaneControl.expand();
    renderDiscoverDetail();
  });
  wireTablistKeys($('discover-tabs'), tab => {
    update({ discoverTab: tab.dataset.dtab });
    discoverPaneControl.expand();
    renderDiscoverDetail();
  });
  $('discover-detail').addEventListener('click', async (e: MouseEvent & { target: HTMLElement }) => {
    if (e.target.closest('[data-discover-hf-token]')) {
      switchView('settings');
      showSettingsSection('general');
      return $('s-hf_token').focus();
    }
    const openChatId = e.target.closest<HTMLElement>('[data-discover-open-chat]')?.dataset.discoverOpenChat;
    if (openChatId) return openLiveChatModel(openChatId);
    const poolRepo = e.target.closest<HTMLElement>('[data-discover-pool]')?.dataset.discoverPool;
    if (poolRepo) return escalateModelToPool(poolRepo);
    const copy = e.target.closest<HTMLElement>('[data-copy]');
    if (copy) return copyText(copy, copy.dataset.copy);
    const startManaged = e.target.closest<HTMLElement>('[data-managed-start]');
    if (startManaged) return managedEngineAction(startManagedEngine, { model_path: startManaged.dataset.managedStart }, startManaged);
    const cancel = e.target.closest<HTMLElement>('[data-download-cancel]');
    if (cancel) return modelDownloadAction(cancelModelDownload, cancel.dataset.downloadCancel, cancel);
    const pause = e.target.closest<HTMLElement>('[data-download-pause]');
    if (pause) return modelDownloadAction(pauseModelDownload, pause.dataset.downloadPause, pause);
    const resume = e.target.closest<HTMLElement>('[data-download-resume]');
    if (resume) return modelDownloadAction(resumeModelDownload, resume.dataset.downloadResume, resume);
    const dlSeed = e.target.closest<HTMLElement>('[data-dl-toggle-seed]');
    if (dlSeed) {
      const key = dlSeed.dataset.dlToggleSeed;
      const enable = dlSeed.dataset.dlSeedEnable === '1';
      const match = allModels().find(m => m.local && (m.name === key || m.repository === key || m.converted_from === key));
      return setModelSeeding(dlSeed, match ?? { name: key }, enable);
    }
    const dismiss = e.target.closest<HTMLElement>('[data-download-dismiss]');
    if (dismiss) return modelDownloadAction(dismissModelDownload, dismiss.dataset.downloadDismiss, dismiss);
    const inspectHf = e.target.closest<HTMLElement>('[data-discover-inspect-hf]');
    if (inspectHf) return inspectDiscoverRepo(inspectHf.dataset.discoverInspectHf, getState().discoverRevision, true);
    const retry = e.target.closest<HTMLElement>('[data-discover-retry]');
    if (retry) return inspectDiscoverRepo(retry.dataset.discoverRetry, getState().discoverRevision, true);
    const find = e.target.closest<HTMLButtonElement>('[data-discover-find]');
    if (find) {
      find.disabled = true;
      try {
        const res = await findModels({ query: find.dataset.discoverFind });
        receiveNodeState(res.state);
        update({ discoverNotice: `Swarm lookup sent for "${find.dataset.discoverFind}".` });
        renderDiscoverAlert();
      } catch (err) {
        update({ discoverError: err.message });
        renderDiscoverAlert();
      } finally {
        find.disabled = false;
      }
      return;
    }
    const p2p = e.target.closest<HTMLButtonElement>('[data-discover-p2p]');
    if (p2p) return startDiscoverPull({ swarmModelId: p2p.dataset.discoverP2p, button: p2p });
    const runLocal = e.target.closest<HTMLElement>('[data-discover-run]');
    if (runLocal) {
      managedEngineAction(startManagedEngine, { model_path: runLocal.dataset.discoverRun }, runLocal).then(() => {
        update({ discoverNotice: 'Model is running on built-in llama-server — ready in Chat and Models.' });
        renderDiscover();
      });
      return;
    }
    const pullFile = e.target.closest<HTMLButtonElement>('[data-discover-pull-file]');
    if (pullFile) {
      return startDiscoverPull({
        repo: pullFile.dataset.discoverRepo,
        revision: pullFile.dataset.discoverRev || 'main',
        file: pullFile.dataset.discoverPullFile,
        button: pullFile,
      });
    }
    const pull = e.target.closest<HTMLButtonElement>('[data-discover-pull]');
    if (pull) {
      return startDiscoverPull({
        repo: pull.dataset.discoverPull,
        revision: pull.dataset.discoverRev || 'main',
        button: pull,
      });
    }
  });

  $('wanted-tbody').addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    const copy = e.target.closest<HTMLElement>('[data-copy]');
    if (copy) return copyText(copy, copy.dataset.copy);
    const find = e.target.closest<HTMLElement>('[data-find-dht]');
    if (find) return findOnDht(find.dataset.findDht, find);
    const pull = e.target.closest<HTMLElement>('[data-pull-hf-repo]');
    if (pull) return openDiscover(pull.dataset.pullHfRepo, pull.dataset.pullHfRev);
  });
}
