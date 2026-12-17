// GPU Pool: the toolbar (the network a model is added on, Lend GPU, Start, Stop, Chat) and the
// list of models in the pool, one row each, with how much of each model the pool's GPUs hold.
import { esc } from '../../shared/ui/escape-html.ts';
import { badge } from '../../components/badge.ts';
import { button } from '../../components/button.ts';
import { percent } from '../../components/download-strip.ts';
import { $, part } from '../../components/dom.ts';
import { sortableHead, sortedRows } from '../../components/data-table.ts';
import { numberSort, rankSort, textSort } from '../../shared/ui/table-sort.ts';
import { stateChip } from '../../components/state-chip.ts';
import { fmtSize, plural } from '../../lib/format.ts';
import { getState } from '../../store/store.ts';
import { estimateModelGb, findLivePoolMatch, listLiveNonPoolModels, poolModelDisplayName, savingCluster, swarmDisplayName } from './pool-models.ts';
import type { PoolSnapshot } from './pool-snapshot.ts';

// A model's state in the pool, in the order the Status column sorts: running first, then on its
// way, then waiting, then ready, then short of memory.
const STATUS_ORDER = rankSort(['running', 'starting', 'waiting', 'seeding', 'ready', 'short']);
interface PoolRow { html: string; name: string; network: string; ready: number; status: string; gpus: number; speed: number | null; eta: number | null }
const POOL_COLUMNS = [
  { key: 'model', label: 'Model', sort: (row: PoolRow) => textSort(row.name) },
  { key: 'network', label: 'Network', head: 'fit wide pool-col-network', sort: (row: PoolRow) => textSort(row.network) },
  { key: 'vram', label: 'VRAM ready', head: 'pool-col-vram', title: 'How much of the model the GPUs at hand can hold', sort: (row: PoolRow) => row.ready },
  { key: 'status', label: 'Status', head: 'fit pool-col-status', sort: (row: PoolRow) => STATUS_ORDER(row.status) },
  { key: 'gpus', label: 'GPUs', head: 'fit num wide pool-col-gpus', sort: (row: PoolRow) => row.gpus },
  { key: 'speed', label: 'Speed', head: 'fit num pool-col-speed', title: 'Tokens per second while running, bytes per second while downloading', sort: (row: PoolRow) => numberSort(row.speed) },
  { key: 'eta', label: 'Time left', head: 'fit num wide pool-col-eta', sort: (row: PoolRow) => numberSort(row.eta) },
];

export function renderPoolTable(view: PoolSnapshot) {
  const {
    settings, pipeline, swarmOptsHtml, validSwarms, lendMode, configuredRepo, activePipelineRepo,
    poolModels, selectedEntry, stages, localVramGb, peersForSwarm, isPipelineLive, isSelActive, selRunning,
  } = view;
  const addSwarmSel = $<HTMLSelectElement>('pool-add-swarm');
  if (addSwarmSel) {
    const prev = addSwarmSel.value || settings.pipeline_swarm || 'auto';
    part('pool-add-swarm').html = swarmOptsHtml;
    addSwarmSel.value = validSwarms.includes(prev) ? prev : 'auto';
  }

  // Toolbar Lend GPU pill (Off / Friends / Public)
  const lendSel = $<HTMLSelectElement>('pool-lend-select');
  if (lendSel) {
    lendSel.dataset.mode = lendMode;
    if (!savingCluster.has('pipeline_helper') && !savingCluster.has('pipeline_public_helper')) {
      lendSel.value = lendMode;
    }
  }

  // Render main GPU Pool Models table (1 row = 1 model)
  const modelRows = poolModels.map((entry): PoolRow => {
    const isSelected = entry.repo === getState().selectedPoolRepo;
    const isRowActive = Boolean(activePipelineRepo && (entry.repo === activePipelineRepo || entry.repo === configuredRepo));
    const isRunning = isRowActive && pipeline?.status === 'running';
    const isStarting = isRowActive && pipeline?.status === 'starting';
    const isWaiting = isRowActive && pipeline?.status === 'waiting';
    const swarmPeers = peersForSwarm(entry.swarm);
    const startingHelperIds = new Set(isStarting ? (pipeline?.starting?.helpers ?? []) : []);
    const freePeers = swarmPeers.filter(p => !p.busy || startingHelperIds.has(p.peer_id));
    const activeRemoteStages = isRunning ? stages.filter(s => s.role === 'remote' || s.role === 'remote-head') : [];
    const peerVramGb = isRunning
      ? activeRemoteStages.reduce((sum, s) => sum + Math.round((s.vram_mb || 24576) / 1024), 0)
      : freePeers.reduce((sum, p) => sum + p.vram_gb, 0);
    const rowAllCloud = isRunning ? Boolean(pipeline?.all_cloud) : Boolean(settings.pipeline_all_cloud);
    const availGb = rowAllCloud ? peerVramGb : (localVramGb + peerVramGb);
    const rawNeededGb = estimateModelGb(entry.repo, isRowActive ? pipeline : null);
    const isInt4Running = isRunning && stages.some(s => s.quantized_bits === 4);
    const neededGb = isInt4Running && rawNeededGb > 0 ? Math.max(1, Math.round(rawNeededGb * 0.5)) : rawNeededGb;
    const pct = neededGb > 0 ? Math.min(100, Math.round((availGb / neededGb) * 100)) : 100;
    const readyEnough = isRunning || !neededGb || availGb >= neededGb;
    const fmtDurationShort = sec => {
      if (!(sec > 0)) return '';
      if (sec < 60) return `${sec}s`;
      const m = Math.floor(sec / 60);
      const s = sec % 60;
      if (m < 60) return `${m}m ${s}s`;
      return `${Math.floor(m / 60)}h ${m % 60}m`;
    };
    const spRow = isStarting ? pipeline?.starting?.progress : null;
    const isRowDownloading = Boolean(spRow && (spRow.total_files > 0 || spRow.bytes_total > 0));
    const dlPct = isRowDownloading
      ? (spRow.bytes_total > 0
          ? Math.min(99, Math.max(1, Math.round((spRow.bytes_done / spRow.bytes_total) * 100)))
          : Math.min(99, Math.round((spRow.done_files / Math.max(1, spRow.total_files)) * 100)))
      : 0;
    const barPct = isRowDownloading ? dlPct : pct;
    const barTone = isRowDownloading ? 'wait' : (readyEnough ? 'ok' : 'wait');
    const compactDlSize = (done, total) => total >= 1e9
      ? `${(done / 1e9).toFixed(1)}/${(total / 1e9).toFixed(1)} GB`
      : `${fmtSize(done)}${total > 0 ? `/${fmtSize(total)}` : ''}`;
    const vramText = isRowDownloading
      ? `${dlPct}% · ${compactDlSize(spRow.bytes_done || 0, spRow.bytes_total || 0)}`
      : (neededGb > 0 ? `${pct}% · ${availGb}/${neededGb} GB` : `${availGb} GB ready`);
    const gpuCount = isRunning
      ? Math.max(1, (rowAllCloud ? 0 : 1) + activeRemoteStages.length)
      : (rowAllCloud ? freePeers.length : 1 + freePeers.length);

    let statusTone = '';
    let statusLabel = 'Ready';
    let statusKey = 'ready';
    let timeLeftText = '—';
    let etaSeconds = null;
    if (isRunning) { statusTone = 'ok'; statusLabel = 'Running'; statusKey = 'running'; }
    else if (isStarting) {
      statusTone = 'peer';
      statusKey = 'starting';
      if (isRowDownloading) {
        statusLabel = spRow.total_files > 0 ? `Downloading (${spRow.done_files || 0}/${spRow.total_files})` : 'Downloading';
        const etaSec = spRow.eta_s > 0
          ? Math.ceil(spRow.eta_s)
          : (spRow.bps > 0 && spRow.bytes_total > spRow.bytes_done ? Math.ceil((spRow.bytes_total - spRow.bytes_done) / spRow.bps) : 0);
        timeLeftText = etaSec > 0 ? fmtDurationShort(etaSec) : 'Estimating…';
        etaSeconds = etaSec > 0 ? etaSec : null;
      } else if (pipeline?.starting?.phase === 'loading') {
        statusLabel = 'Loading onto GPUs…';
        timeLeftText = '~30s';
        etaSeconds = 30;
      } else {
        statusLabel = 'Probing GPUs…';
        timeLeftText = 'Starting…';
      }
    }
    else if (isWaiting) { statusTone = 'unverified'; statusLabel = 'Waiting for GPUs'; statusKey = 'waiting'; }
    else if (entry.helping) { statusTone = 'ok'; statusLabel = 'Seeding layers'; statusKey = 'seeding'; }
    else if (readyEnough) { statusTone = 'ok'; statusLabel = 'Ready to start'; }
    else { statusTone = 'kept'; statusLabel = `Needs +${Math.max(1, neededGb - availGb)} GB`; statusKey = 'short'; }

    const warmBadge = entry.warmPeers > 0 ? ` ${badge('Warm', { ok: true, title: `${plural(entry.warmPeers, 'peer')} already cached shards for this model` })}` : '';
    const speedValue = isRunning && pipeline?.metrics?.tokens_per_second
      ? Number(pipeline.metrics.tokens_per_second)
      : isRowDownloading && spRow.bps > 0 ? Number(spRow.bps) : null;
    const speedText = isRunning && pipeline?.metrics?.tokens_per_second
      ? `${pipeline.metrics.tokens_per_second} tok/s`
      : isRowDownloading && spRow.bps > 0
        ? `${fmtSize(spRow.bps)}/s`
        : '—';

    const html = `<tr data-pool-repo="${esc(entry.repo)}" aria-selected="${isSelected}">
      <td><strong>${esc(poolModelDisplayName(entry.repo))}</strong>${warmBadge}</td>
      <td class="fit wide">${esc(swarmDisplayName(entry.swarm))}</td>
      <td><span class="pool-vram-cell"><span class="pool-bar" data-tone="${barTone}"><i data-fill="${esc(percent(Math.max(4, barPct)))}"></i></span><span class="pool-bar-text">${esc(vramText)}</span></span></td>
      <td class="fit">${stateChip(statusLabel, statusTone)}</td>
      <td class="fit num wide">${esc(plural(gpuCount, 'GPU'))}</td>
      <td class="fit num mono">${esc(speedText)}</td>
      <td class="fit num mono wide" data-col="eta">${esc(timeLeftText)}</td>
    </tr>`;
    return {
      html, name: poolModelDisplayName(entry.repo), network: swarmDisplayName(entry.swarm),
      ready: isRowDownloading ? dlPct : pct, status: statusKey, gpus: gpuCount, speed: speedValue, eta: etaSeconds,
    };
  });
  part('pool-columns').html = sortableHead('pool-table', POOL_COLUMNS);
  part('pool-tbody').html = sortedRows('pool-table', POOL_COLUMNS, modelRows).map(row => row.html).join('');
  $('pool-empty').hidden = poolModels.length > 0;
  // The empty list's advice follows whether this GPU is lent already.
  part('pool-empty-lend').html = lendMode === 'off'
    ? 'or turn on <strong>Lend GPU</strong> in the toolbar to help peers automatically.'
    : 'or leave <strong>Lend GPU</strong> on to help peers automatically.';

  // Surface ready-to-use peer/local models so users don't re-download a model that is already live.
  const liveBanner = $('pool-live-match');
  if (liveBanner) {
    const directMatch = selectedEntry && !selRunning ? findLivePoolMatch(selectedEntry.repo) : null;
    const liveModels = !directMatch && poolModels.length === 0 ? listLiveNonPoolModels() : [];
    if (directMatch) {
      const speedPart = directMatch.tps ? ` · ${directMatch.tps} tok/s` : '';
      part('pool-live-match').html = `${stateChip('Already live', 'ok')}<span><strong>${esc(directMatch.name)}</strong> is ready on ${esc(directMatch.source)}${esc(speedPart)} — chat directly instead of downloading and splitting layers.</span><span class="spacer"></span>${button({ tip: `Open ${directMatch.name} in Chat`, label: 'Open in Chat', kind: 'primary', small: true, data: { poolOpenChat: directMatch.modelId } })}`;
      liveBanner.hidden = false;
    } else if (liveModels.length > 0) {
      const first = liveModels[0];
      const speedPart = first.tps ? ` · ${first.tps} tok/s` : '';
      const morePart = liveModels.length > 1 ? ` (+${liveModels.length - 1} more)` : '';
      part('pool-live-match').html = `${stateChip('Ready now', 'ok')}<span><strong>${esc(first.name)}</strong>${esc(morePart)} ${liveModels.length === 1 ? 'is' : 'are'} already running on ${esc(first.source)}${esc(speedPart)} — ready in Library &amp; Chat without GPU Pool.</span><span class="spacer"></span>${button({ tip: `Open ${first.name} in Chat`, label: 'Open in Chat', kind: 'primary', small: true, data: { poolOpenChat: first.modelId } })}`;
      liveBanner.hidden = false;
    } else {
      liveBanner.hidden = true;
    }
  }

  if (pipeline) {
    $<HTMLButtonElement>('pipeline-start').disabled = !getState().selectedPoolRepo || pipeline.status === 'starting' || isSelActive;
    $<HTMLButtonElement>('pipeline-stop').disabled = !isPipelineLive;
    const chatToolbarBtn = $('pipeline-chat-btn');
    if (chatToolbarBtn) chatToolbarBtn.hidden = !selRunning;
  }
}
