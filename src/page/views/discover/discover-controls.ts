// Discover's controls: search, filters, sorting, tabs, the list and the detail pane.
import { btIndexDownload, btIndexSync, cancelModelDownload, dismissModelDownload, findModels } from '../../store/actions/models.ts';
import { startManagedEngine } from '../../store/actions/settings.ts';
import { DISCOVER_DESCENDING_FIRST, FILES_DESCENDING_FIRST, nextSort } from '../../shared/ui/table-sort.ts';
import { receiveNodeState } from '../../store/actions/node.ts';
import { addPoolModel } from '../../store/actions/gpu-pool-models.ts';
import { allModels } from '../../store/selectors.ts';
import { DISCOVER_VIEW_KEY, storage } from '../../store/storage.ts';
import { getState, update } from '../../store/store.ts';
import { saveCluster } from '../gpu-pool/pool-controls.ts';
import { copyText } from '../../components/copy-button.ts';
import { wireTablistKeys } from '../../components/tabs.ts';
import { $, into } from '../../components/dom.ts';
import { openPasteMagnetDialog } from '../shell/dialogs.ts';
import { promptTorrentLimits, setModelSeeding } from '../models/torrent-limits.ts';
import { modelDownloadAction } from '../models/models-view.ts';
import { MAGNET_ICO } from '../models/row-menu.ts';
import { findOnDht } from '../models/wanted.ts';
import { managedEngineAction } from '../settings/engines.ts';
import { discoverPaneControl, switchView } from '../shell/sidebar.ts';
import { renderDiscoverDetail } from './discover-detail.ts';
import {
  discoverKeyOf, inspectDiscoverRepo, loadDiscover, loadMoreDiscover, openDiscover, probeDhtQuietly,
  renderDiscover, renderDiscoverAlert, selectedDiscoverItem, sortedDiscoverItems, startDiscoverPull,
} from './discover-list.ts';

async function startPirateFaceDownload({ repo = null, magnet = null, filename = null, button = null } = {}) {
  if (button) button.disabled = true;
  update({ discoverError: null });
  try {
    const res = await btIndexDownload({ repo, magnet, filename });
    if (res.state) receiveNodeState(res.state);
    update({ discoverTab: 'transfers' });
    discoverPaneControl.expand();
    update({ discoverNotice: `BitTorrent download started for ${repo || 'magnet link'}.` });
    renderDiscover();
  } catch (err) {
    update({ discoverError: err.message });
    renderDiscoverAlert();
  } finally {
    if (button) button.disabled = false;
  }
}

// Wires this view's controls; app.ts calls it once, in page order.
export function mountDiscoverControls() {
  $('discover-head').addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    const key = e.target.closest<HTMLElement>('[data-discover-sort]')?.dataset.discoverSort;
    if (!key) return;
    update({ discoverView: nextSort(getState().discoverView, key, DISCOVER_DESCENDING_FIRST) });
    storage.write(DISCOVER_VIEW_KEY, getState().discoverView);
    const scroller = $('discover-scroll');
    if (scroller) scroller.scrollTop = 0;
    // Sorting by Seeds or Leechers queries the full 139K index globally on the server.
    if (key === 'seeders' || key === 'leechers') {
      update({ discoverSort: key });
      loadDiscover();
      return;
    }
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
    update({ discoverView: (getState().discoverSort === 'seeders' || getState().discoverSort === 'leechers')
      ? { sort: getState().discoverSort, descending: true }
      : { sort: null, descending: false } });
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

  $('discover-paste-magnet')?.addEventListener('click', () => openPasteMagnetDialog());
  $('discover-pf-sync').addEventListener('click', async () => {
    const btn = $('discover-pf-sync') as HTMLButtonElement;
    btn.disabled = true;
    into(btn).html = `${MAGNET_ICO} <span>Syncing magnets…</span>`;
    update({ discoverError: null });
    try {
      const res = await btIndexSync({ force: true });
      if (res.state) receiveNodeState(res.state);
      const n = res.pirateface?.count ?? 0;
      update({ discoverNotice: n > 0
        ? `Synced ${n.toLocaleString()} BitTorrent magnets (build ${res.pirateface.build || 'latest'}).`
        : (res.pirateface?.error ? `BitTorrent index sync failed: ${res.pirateface.error}` : 'BitTorrent magnet index checked.') });
      renderDiscoverAlert();
      loadDiscover();
    } catch (err) {
      update({ discoverError: err.message });
      renderDiscoverAlert();
    } finally {
      btn.disabled = false;
    }
  });
  $('discover-tbody').addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    const cancel = e.target.closest<HTMLElement>('[data-download-cancel]');
    if (cancel) return modelDownloadAction(cancelModelDownload, cancel.dataset.downloadCancel, cancel);
    // A model already on this device is opened in the Library, not downloaded again.
    if (e.target.closest('[data-discover-library]')) return switchView('models', 'local');
    const pfMag = e.target.closest<HTMLButtonElement>('[data-discover-pf-magnet]');
    if (pfMag) return startPirateFaceDownload({ magnet: pfMag.dataset.discoverPfMagnet, button: pfMag });
    const pfRepo = e.target.closest<HTMLButtonElement>('[data-discover-pf-repo]');
    if (pfRepo) return startPirateFaceDownload({ repo: pfRepo.dataset.discoverPfRepo, button: pfRepo });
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
    const pfMag = e.target.closest<HTMLButtonElement>('[data-discover-pf-magnet]');
    if (pfMag) return startPirateFaceDownload({ magnet: pfMag.dataset.discoverPfMagnet, button: pfMag });
    const pfRepo = e.target.closest<HTMLButtonElement>('[data-discover-pf-repo]');
    if (pfRepo) return startPirateFaceDownload({ repo: pfRepo.dataset.discoverPfRepo, button: pfRepo });
    const poolRepo = e.target.closest<HTMLElement>('[data-discover-pool]')?.dataset.discoverPool;
    if (poolRepo) {
      addPoolModel(poolRepo, getState().node?.settings?.pipeline_swarm || 'auto');
      await saveCluster({ pipeline_model_dir: poolRepo });
      switchView('pool');
      return;
    }
    const filesSort = e.target.closest<HTMLElement>('[data-files-sort]');
    if (filesSort) {
      update({ filesView: nextSort(getState().filesView, filesSort.dataset.filesSort, FILES_DESCENDING_FIRST) });
      renderDiscoverDetail();
      return;
    }
    const copy = e.target.closest<HTMLElement>('[data-copy]');
    if (copy) return copyText(copy, copy.dataset.copy);
    const startManaged = e.target.closest<HTMLElement>('[data-managed-start]');
    if (startManaged) return managedEngineAction(startManagedEngine, { model_path: startManaged.dataset.managedStart }, startManaged);
    const cancel = e.target.closest<HTMLElement>('[data-download-cancel]');
    if (cancel) return modelDownloadAction(cancelModelDownload, cancel.dataset.downloadCancel, cancel);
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
