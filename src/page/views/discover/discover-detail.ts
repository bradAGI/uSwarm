// Discover: the selected repository's files, downloads and transfers.
import { esc } from '../../shared/ui/escape-html.ts';
import { button } from '../../components/button.ts';
import { copyButton } from '../../components/copy-button.ts';
import { emptyState } from '../../components/empty-state.ts';
import { stateChip } from '../../components/state-chip.ts';
import { downloadStrip, pauseButton } from '../../components/download-strip.ts';
import { tag } from '../../components/badge.ts';
import { quantizationNamedIn } from '../../shared/models/quantization.ts';
import { MEMORY_FIT_TEXT, memoryFit, memoryRoom } from '../../shared/ui/memory-fit.ts';
import { downloadEta } from '../../shared/ui/download-eta.ts';
import { FILES_COLUMNS, FORMAT_LABELS, rankSort, textSort } from '../../shared/ui/table-sort.ts';

// The memory column sorts what fits first, then what is tight, then what is too large.
const FIT_ORDER = rankSort(['fits', 'tight', 'too-large']);
import { fmtSize, plural } from '../../lib/format.ts';
import { getState } from '../../store/store.ts';
import { icon } from '../../components/icon.ts';
import { $, part } from '../../components/dom.ts';
import { sortableTable } from '../../components/data-table.ts';
import { facts } from '../models/model-facts.ts';
import { findLivePoolMatch } from '../gpu-pool/pool-models.ts';
import { downloadDetail, isActiveDownload, isUnfinishedDownload, transfersPanel } from '../models/model-pane.ts';
import { discoverDownloadFor, discoverFilesCache, selectedDiscoverItem } from './discover-list.ts';

export function renderDiscoverDetail() {
  const activeCount = (getState().node?.downloads ?? []).filter(isActiveDownload).length + (getState().node?.transfers ?? []).length;
  $('discover-transfers-tab').textContent = activeCount ? `Downloads (${activeCount})` : 'Downloads';
  for (const tab of $('discover-tabs').querySelectorAll<HTMLElement>('[data-dtab]')) {
    const active = tab.dataset.dtab === getState().discoverTab;
    tab.setAttribute('aria-selected', String(active));
    tab.tabIndex = active ? 0 : -1;
  }
  if (getState().discoverTab === 'transfers') {
    part('discover-detail').html = transfersPanel(null, 'discover');
    return;
  }
  const item = selectedDiscoverItem();
  if (!item) {
    part('discover-detail').html = emptyState('Select a model above to inspect its files and download.', { iconName: 'search', headline: 'Nothing selected' });
    return;
  }
  const dl = discoverDownloadFor(item);
  const swarmNote = item.swarm_downloadable
    ? stateChip(`Available from ${plural(item.swarm_peers || 1, 'peer')}`, 'ok')
    : '<span class="muted">Downloads verified files over HTTPS from Hugging Face.</span>';
  const hfLink = item.repo
    ? button({ tip: 'Open its page on Hugging Face in your browser', label: 'Hugging Face', after: icon('external'), small: true, href: `https://huggingface.co/${encodeURI(item.repo)}`, newTab: true })
    : '';
  const liveMatch = item.repo ? findLivePoolMatch(item.repo) : null;
  const liveChatBtn = liveMatch
    ? button({ label: liveMatch.tps ? `Open in Chat (${liveMatch.tps} tok/s)` : 'Open in Chat', html: icon('chat'), small: true, kind: 'primary', tip: `Already live on ${liveMatch.source} — chat directly without downloading`, data: { discoverOpenChat: liveMatch.modelId } })
    : '';
  const poolBtn = item.repo && item.format !== 'gguf'
    ? button({ label: 'Split across GPUs', html: icon('pool'), small: true, tip: 'Split this model across multiple GPUs in GPU Pool with shard-only downloads', data: { discoverPool: item.repo } })
    : '';
  const label = item.repo ?? item.name;
  const hasToken = Boolean(getState().node?.has_hf_token);
  // A gated repository opens with the owner's token once its terms were accepted on Hugging Face.
  const gatedBlocked = Boolean(item.gated) && !hasToken && !item.swarm_downloadable;
  const updated = item.last_modified && !Number.isNaN(Date.parse(item.last_modified)) ? new Date(item.last_modified).toLocaleDateString() : '';
  const about = [
    item.pipeline_tag ? tag(item.pipeline_tag, { title: 'The task its Hugging Face page names' }) : '',
    updated ? `<span class="muted" title="${esc(item.last_modified)}">${esc(`Updated ${updated}`)}</span>` : '',
  ].filter(Boolean).join(' ');
  const gatedNote = !item.gated || item.swarm_downloadable
    ? ''
    : hasToken
      ? `<div class="strip"><span class="muted">${esc('Gated: downloads and file lists use your Hugging Face token, sent to huggingface.co only.')}</span></div>`
      : `<div class="strip strip--warn"><span class="strip__icon">${icon('alert')}</span><span>${esc('Gated: accept its terms on its Hugging Face page, then add a Hugging Face token in Settings to download it.')}</span><span class="spacer"></span>${button({ label: 'Add token', small: true, tip: 'Open Settings at the Hugging Face token', data: { discoverHfToken: true } })}</div>`;
  const header = `<div class="strip">
      <strong>${esc(label)}</strong>
      ${copyButton(label)}
      ${about}
      ${swarmNote}
      <span class="spacer"></span>
      ${liveChatBtn}
      ${poolBtn}
      ${hfLink}
    </div>`;

  let dlStrip = '';
  if (isUnfinishedDownload(dl)) {
    dlStrip = `<div class="strip">${downloadStrip({ modelId: dl.model_id, pct: downloadEta(dl).pct, status: dl.status, detail: downloadDetail(dl) })}</div>`;
  } else if (dl?.status === 'completed') {
    const mlxCmd = (dl.kind === 'dir' || (dl.kind === 'parts' && dl.format === 'safetensors')) ? `mlx_lm.server --model ${JSON.stringify(dl.path)}` : null;
    const serveBtn = mlxCmd ? copyButton(mlxCmd, { label: 'Copy MLX command' }) : '';
    const savedLabel = getState().node?.settings?.share_model_files && getState().node?.settings?.seed_models_dir ? 'Saved & seeding' : 'Saved';
    dlStrip = `<div class="strip">${stateChip(savedLabel, 'ok')}<code>${esc(dl.path)}</code>${copyButton(dl.path, { label: 'Copy path' })}${serveBtn}${button({ tip: 'Hide this finished download', label: 'Dismiss', small: true, data: { downloadDismiss: dl.model_id } })}</div>`;
  }

  const cacheKey = item.repo ? `${item.repo.toLowerCase()}@${getState().discoverRevision}` : null;
  const entry = cacheKey ? discoverFilesCache.get(cacheKey) : null;

  if (item.swarm_downloadable && !entry) {
    const sizeText = item.file_bytes ? fmtSize(item.file_bytes) : 'verified';
    const p2pStrip = !item.local && !isActiveDownload(dl) && dl?.status !== 'completed'
      ? `<div class="strip">
          ${button({ tip: 'Download its files from peers, checked against its fingerprint', label: `Download (${sizeText}) from ${plural(item.swarm_peers || 1, 'peer')}`, html: icon('download'), small: true, kind: 'primary', data: { discoverP2p: item.swarm_model_id, discoverRepo: item.repo ?? '' } })}
          ${item.repo ? button({ tip: 'List the files its Hugging Face repository holds', label: 'Inspect Hugging Face files', small: true, data: { discoverInspectHf: item.repo } }) : ''}
        </div>`
      : '';
    const swarmFacts = facts([
      ['Model', esc(label)],
      ['Availability', plural(item.swarm_peers || 1, 'peer')],
      ['Format', esc(FORMAT_LABELS[item.format] ?? item.format ?? '—')],
      ['Size', esc(item.file_bytes ? fmtSize(item.file_bytes) : '—')],
      ['License', esc(item.license ?? 'Not stated')],
      ['Fingerprint', `<span class="mono">${esc(item.swarm_model_id.slice(0, 16))}…</span> ${copyButton(item.swarm_model_id, { label: 'Copy ID' })}`],
    ]);
    part('discover-detail').html = header + gatedNote + dlStrip + p2pStrip + swarmFacts;
    return;
  }

  if (!item.repo) {
    part('discover-detail').html = header + dlStrip;
    return;
  }
  if (!entry || entry.loading) {
    part('discover-detail').html = `${header}${gatedNote}${dlStrip}${emptyState(`Loading verified files for ${item.repo}…`)}`;
    return;
  }
  if (entry.error) {
    const fallbackP2p = item.swarm_downloadable && !isActiveDownload(dl)
      ? `<div class="strip">${button({ tip: 'Download its file from peers, checked against its fingerprint', label: `Download P2P (${fmtSize(item.file_bytes) || 'verified'})`, html: icon('download'), small: true, kind: 'primary', data: { discoverP2p: item.swarm_model_id } })}<span class="muted">Hugging Face lookup unavailable (${esc(entry.error)}).</span></div>`
      : emptyState('', { html: `${stateChip(entry.error, 'err')} ${button({ tip: 'Ask Hugging Face again', label: 'Retry', small: true, data: { discoverRetry: item.repo } })}` });
    part('discover-detail').html = header + gatedNote + dlStrip + fallbackP2p;
    return;
  }
  const { data } = entry;
  const totalBytes = data.files.reduce((sum, f) => sum + (f.size || 0), 0);
  const ggufs = data.files.filter(f => f.name.toLowerCase().endsWith('.gguf'));
  const rads = data.files.filter(f => f.name.toLowerCase().endsWith('.rad'));
  const multiPick = (data.kind === 'gguf' && ggufs.length > 1) || (data.kind === 'rad' && rads.length > 1);
  const rawRows = multiPick ? (data.kind === 'gguf' ? ggufs : rads) : data.files;
  const rows: any[] = rawRows;
  // A bundle of several files loads as one model: its weights files together are what must fit.
  const totalWeights = data.files.filter(f => /\.(?:gguf|safetensors|rad)$/i.test(f.name)).reduce((sum, f) => sum + (f.size || 0), 0);

  const bundleAction = !multiPick && !gatedBlocked
    ? `<div class="strip">
        ${button({ tip: 'Download every verified file of this repository', label: `Download (${fmtSize(totalBytes) || '—'})`, html: icon('download'), small: true, kind: 'primary', data: { discoverPull: item.repo, discoverRev: data.commit ?? getState().discoverRevision } })}
        <span class="muted">${plural(data.files.length, 'safe static file')} · verified by SHA-256.</span>
      </div>`
    : multiPick
      ? `<div class="strip"><span class="muted">Pick a quantization file below to download (${plural(rows.length, 'file')} available; verified by official LFS SHA-256).</span></div>`
      : '';

  const room = memoryRoom(getState().node?.pipeline);
  const isWeights = f => /\.(?:gguf|safetensors|rad)$/i.test(f.name);
  const hasGguf = rows.some(f => f.name.toLowerCase().endsWith('.gguf'));
  const filesColumns = [
    ...FILES_COLUMNS,
    ...(hasGguf ? [{ key: 'quant', label: 'Quant', head: 'fit', title: 'As the file name states it: a guess until the file itself is read', sort: f => textSort(quantizationNamedIn(f.name)?.label ?? '') }] : []),
    ...(room ? [{ key: 'fits', label: 'Memory', head: 'fit', title: 'Whether it fits this device\'s memory with room for its context (about a fifth more than the file)', sort: f => FIT_ORDER(isWeights(f) ? memoryFit(multiPick ? f.size : totalWeights, room) : null) }] : []),
    { key: 'sha256', label: 'SHA-256', head: 'fit wide', sort: f => textSort(f.sha256) },
    ...(multiPick ? [{ key: 'action', label: 'Action', head: 'fit', plain: true }] : []),
  ];
  const filesTable = rows.length ? sortableTable({ id: 'discover-files-table', columns: filesColumns, rows, row: f => {
    const fileDl = multiPick ? discoverDownloadFor(item, f.name) : null;
    let fileAct = '';
    if (multiPick) {
      const existingLocal = (getState().node?.managed_engine?.available_models ?? []).find(m => m.name === f.name);
      if (isUnfinishedDownload(fileDl)) {
        const { pct } = downloadEta(fileDl);
        fileAct = `<td class="fit"><span class="mono">${esc(fileDl.status === 'paused' ? `Paused ${pct}%` : fileDl.status === 'verifying' ? 'Verifying…' : `${pct}%`)}</span> ${pauseButton(fileDl.model_id, fileDl.status)} ${button({ tip: 'Stop downloading this file and delete what arrived', label: 'Cancel', small: true, data: { downloadCancel: fileDl.model_id } })}</td>`;
      } else if (fileDl?.status === 'completed' || existingLocal) {
        const localPath = fileDl?.path || existingLocal?.path;
        const isGguf = f.name.toLowerCase().endsWith('.gguf');
        const runningThis = isGguf && getState().node?.managed_engine?.status === 'running' && getState().node?.managed_engine?.model_path === localPath;
        const delFileBtn = localPath ? ` ${button({ label: 'Delete', small: true, kind: 'danger', tip: 'Delete model file from disk', data: { deleteModelPath: localPath, deleteModelLabel: f.name, deleteModelSize: f.size || 0 } })}` : '';
        fileAct = isGguf
          ? `<td class="fit">${runningThis ? stateChip('Running', 'ok') : button({ tip: 'Load this file in the built-in engine', label: 'Run', html: icon('play'), small: true, kind: 'primary', data: { discoverRun: localPath } })}${delFileBtn}</td>`
          : `<td class="fit">${stateChip('Saved', 'ok')}${delFileBtn}</td>`;
      } else {
        const btnLabel = f.name.toLowerCase().endsWith('.gguf') ? 'Download & Run' : 'Download';
        fileAct = `<td class="fit">${button({ tip: gatedBlocked ? 'Gated: add a Hugging Face token in Settings first' : 'Download this verified file', label: btnLabel, html: icon('download'), small: true, kind: 'primary', disabled: gatedBlocked, data: { discoverPullFile: f.name, discoverRepo: item.repo, discoverRev: data.commit ?? getState().discoverRevision } })}</td>`;
      }
    }
    const shaCell = f.sha256
      ? `<span class="copyable"><span class="mono muted" title="${esc(f.sha256)}">${esc(`${f.sha256.slice(0, 12)}…`)}</span>${copyButton(f.sha256, { kind: 'inline' })}</span>`
      : '<span class="muted">—</span>';
    const guessed = hasGguf ? quantizationNamedIn(f.name) : null;
    const quantCell = hasGguf
      ? `<td class="fit"${guessed ? ' title="Read from the file name, not from the file: a guess"' : ' data-empty'}>${guessed ? `${esc(guessed.label)} <span class="muted">${esc('guess')}</span>` : '—'}</td>`
      : '';
    const fit = room && isWeights(f) ? memoryFit(multiPick ? f.size : totalWeights, room) : null;
    const fitCell = room
      ? `<td class="fit"${fit ? '' : ' data-empty'}>${fit ? stateChip(MEMORY_FIT_TEXT[fit].label, MEMORY_FIT_TEXT[fit].tone, { title: `${multiPick ? 'This file' : 'The model\'s weights'} (${fmtSize(multiPick ? f.size : totalWeights)}) with about a fifth more for context, against ${fmtSize(room)} of memory` }) : '—'}</td>`
      : '';
    return `<tr>
      <td title="${esc(f.name)}"><code>${esc(f.name)}</code></td>
      <td class="fit num">${esc(fmtSize(f.size) || '—')}</td>
      ${quantCell}
      ${fitCell}
      <td class="fit wide">${shaCell}</td>
      ${fileAct}
    </tr>`;
  } }) : emptyState('No supported static GGUF, RAD, or safetensors files found at the top level of this repository.');

  part('discover-detail').html = header + gatedNote + dlStrip + bundleAction + filesTable;
}
