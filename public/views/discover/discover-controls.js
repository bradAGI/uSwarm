// Discover's controls: search, filters, sorting, tabs, the list and the detail pane.
import { DISCOVER_DESCENDING_FIRST, FILES_DESCENDING_FIRST, nextSort } from '../../lib/ui/table-sort.ts';
import { btIndexDownload, btIndexSync, findModels } from '../../store/actions/models.js';
import { receiveNodeState } from '../../store/actions/node.js';
import { addPoolModel } from '../../store/actions/pool-models.js';
import { allModels } from '../../store/selectors.js';
import { DISCOVER_VIEW_KEY, storage } from '../../store/storage.js';
import { getState, update } from '../../store/store.js';
import { saveCluster } from '../cluster/pool-controls.js';
import { copyText } from '../components/clipboard.js';
import { wireTablistKeys } from '../components/controls.js';
import { $ } from '../components/dom.js';
import { openPasteMagnetDialog } from '../dialogs.js';
import { promptTorrentLimits, setModelSeeding } from '../models/model-facts.js';
import { modelDownloadAction } from '../models/models-view.js';
import { MAGNET_ICO } from '../models/row-menu.js';
import { findOnDht } from '../models/wanted.js';
import { managedEngineAction } from '../settings/engines.js';
import { discoverPaneControl, switchView } from '../sidebar.js';
import { renderDiscoverDetail } from './discover-detail.js';
import {
  discoverKeyOf, inspectDiscoverRepo, loadDiscover, loadMoreDiscover, openDiscover, probeDhtQuietly,
  renderDiscover, renderDiscoverAlert, selectedDiscoverItem, sortedDiscoverItems, startDiscoverPull,
} from './discover-list.js';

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

// Wires this view's controls; app.js calls it once, in page order.
export function mountDiscoverControls() {
  $('discover-head').addEventListener('click', e => {
    const key = e.target.closest('[data-discover-sort]')?.dataset.discoverSort;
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
  $('discover-source').addEventListener('change', e => {
    update({ discoverWantedMode: false });
    update({ discoverSource: e.target.value });
    update({ discoverSelected: null });
    loadDiscover();
  });
  $('discover-format').addEventListener('change', e => {
    update({ discoverWantedMode: false });
    update({ discoverFormat: e.target.value });
    update({ discoverSelected: null });
    loadDiscover();
  });
  $('discover-wanted-toggle').addEventListener('click', () => {
    update({ discoverWantedMode: !getState().discoverWantedMode });
    renderDiscover();
  });
  $('discover-sort').addEventListener('change', e => {
    update({ discoverSort: e.target.value });
    update({ discoverView: (getState().discoverSort === 'seeders' || getState().discoverSort === 'leechers')
      ? { sort: getState().discoverSort, descending: true }
      : { sort: null, descending: false } });
    storage.write(DISCOVER_VIEW_KEY, getState().discoverView);
    loadDiscover();
  });
  $('discover-go').addEventListener('click', () => {
    update({ discoverQuery: $('discover-search').value.trim() });
    update({ discoverRevision: 'main' });
    update({ discoverSelected: null });
    loadDiscover();
  });
  $('discover-search').addEventListener('keydown', e => {
    if (e.key !== 'Enter') return;
    update({ discoverQuery: $('discover-search').value.trim() });
    update({ discoverRevision: 'main' });
    update({ discoverSelected: null });
    loadDiscover();
  });

  $('discover-more').addEventListener('click', e => {
    if (e.target.closest('#discover-load-more')) loadMoreDiscover();
  });
  $('discover-scroll').addEventListener('scroll', e => {
    if (getState().discoverWantedMode || getState().discoverLoading || getState().discoverLoadingMore || !getState().discoverHasMore) return;
    const el = e.currentTarget;
    if (el.scrollTop + el.clientHeight >= el.scrollHeight - 240) loadMoreDiscover();
  }, { passive: true });

  $('discover-paste-magnet')?.addEventListener('click', () => openPasteMagnetDialog());
  $('discover-pf-sync').addEventListener('click', async () => {
    const btn = $('discover-pf-sync');
    btn.disabled = true;
    btn.innerHTML = `${MAGNET_ICO} <span>Syncing magnets…</span>`;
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
  $('discover-tbody').addEventListener('click', e => {
    const cancel = e.target.closest('[data-download-cancel]');
    if (cancel) return modelDownloadAction('/api/models/download/cancel', cancel.dataset.downloadCancel, cancel);
    const pfMag = e.target.closest('[data-discover-pf-magnet]');
    if (pfMag) return startPirateFaceDownload({ magnet: pfMag.dataset.discoverPfMagnet, button: pfMag });
    const pfRepo = e.target.closest('[data-discover-pf-repo]');
    if (pfRepo) return startPirateFaceDownload({ repo: pfRepo.dataset.discoverPfRepo, button: pfRepo });
    const p2p = e.target.closest('[data-discover-p2p]');
    if (p2p) return startDiscoverPull({ swarmModelId: p2p.dataset.discoverP2p, repo: p2p.dataset.discoverRepo || null, button: p2p });
    const pull = e.target.closest('[data-discover-pull]');
    if (pull) return startDiscoverPull({ repo: pull.dataset.discoverPull, button: pull });
    const inspectBtn = e.target.closest('[data-discover-inspect]');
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
    const tr = e.target.closest('tr[data-dkey]');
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
  $('discover-tabs').addEventListener('click', e => {
    const tab = e.target.closest('[data-dtab]');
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
  $('discover-detail').addEventListener('click', async e => {
    const pfMag = e.target.closest('[data-discover-pf-magnet]');
    if (pfMag) return startPirateFaceDownload({ magnet: pfMag.dataset.discoverPfMagnet, button: pfMag });
    const pfRepo = e.target.closest('[data-discover-pf-repo]');
    if (pfRepo) return startPirateFaceDownload({ repo: pfRepo.dataset.discoverPfRepo, button: pfRepo });
    const poolRepo = e.target.closest('[data-discover-pool]')?.dataset.discoverPool;
    if (poolRepo) {
      addPoolModel(poolRepo, getState().node?.settings?.pipeline_swarm || 'auto');
      await saveCluster({ pipeline_model_dir: poolRepo });
      switchView('pool');
      return;
    }
    const filesSort = e.target.closest('[data-files-sort]');
    if (filesSort) {
      update({ filesView: nextSort(getState().filesView, filesSort.dataset.filesSort, FILES_DESCENDING_FIRST) });
      renderDiscoverDetail();
      return;
    }
    const copy = e.target.closest('[data-copy]');
    if (copy) return copyText(copy, copy.dataset.copy);
    const startManaged = e.target.closest('[data-managed-start]');
    if (startManaged) return managedEngineAction('/api/managed-engine/start', { model_path: startManaged.dataset.managedStart }, startManaged);
    const cancel = e.target.closest('[data-download-cancel]');
    if (cancel) return modelDownloadAction('/api/models/download/cancel', cancel.dataset.downloadCancel, cancel);
    const dlLimit = e.target.closest('[data-dl-speed-limit]');
    if (dlLimit) {
      return promptTorrentLimits(
        dlLimit,
        dlLimit.dataset.dlSpeedLimit,
        Number(dlLimit.dataset.dlCurDl) || null,
        Number(dlLimit.dataset.dlCurUl) || null,
      );
    }
    const dlSeed = e.target.closest('[data-dl-toggle-seed]');
    if (dlSeed) {
      const key = dlSeed.dataset.dlToggleSeed;
      const enable = dlSeed.dataset.dlSeedEnable === '1';
      const match = allModels().find(m => m.local && (m.name === key || m.repository === key || m.converted_from === key));
      return setModelSeeding(dlSeed, match ?? { name: key }, enable);
    }
    const dismiss = e.target.closest('[data-download-dismiss]');
    if (dismiss) return modelDownloadAction('/api/models/download/dismiss', dismiss.dataset.downloadDismiss, dismiss);
    const inspectHf = e.target.closest('[data-discover-inspect-hf]');
    if (inspectHf) return inspectDiscoverRepo(inspectHf.dataset.discoverInspectHf, getState().discoverRevision, true);
    const retry = e.target.closest('[data-discover-retry]');
    if (retry) return inspectDiscoverRepo(retry.dataset.discoverRetry, getState().discoverRevision, true);
    const find = e.target.closest('[data-discover-find]');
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
    const p2p = e.target.closest('[data-discover-p2p]');
    if (p2p) return startDiscoverPull({ swarmModelId: p2p.dataset.discoverP2p, button: p2p });
    const runLocal = e.target.closest('[data-discover-run]');
    if (runLocal) {
      managedEngineAction('/api/managed-engine/start', { model_path: runLocal.dataset.discoverRun }, runLocal).then(() => {
        update({ discoverNotice: 'Model is running on built-in llama-server — ready in Chat and Models.' });
        renderDiscover();
      });
      return;
    }
    const pullFile = e.target.closest('[data-discover-pull-file]');
    if (pullFile) {
      return startDiscoverPull({
        repo: pullFile.dataset.discoverRepo,
        revision: pullFile.dataset.discoverRev || 'main',
        file: pullFile.dataset.discoverPullFile,
        button: pullFile,
      });
    }
    const pull = e.target.closest('[data-discover-pull]');
    if (pull) {
      return startDiscoverPull({
        repo: pull.dataset.discoverPull,
        revision: pull.dataset.discoverRev || 'main',
        button: pull,
      });
    }
  });

  $('wanted-tbody').addEventListener('click', e => {
    const copy = e.target.closest('[data-copy]');
    if (copy) return copyText(copy, copy.dataset.copy);
    const find = e.target.closest('[data-find-dht]');
    if (find) return findOnDht(find.dataset.findDht, find);
    const pull = e.target.closest('[data-pull-hf-repo]');
    if (pull) return openDiscover(pull.dataset.pullHfRepo, pull.dataset.pullHfRev);
  });
}
