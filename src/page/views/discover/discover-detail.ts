// Discover: the selected repository's files, downloads and transfers.
import { esc } from '../../shared/ui/escape-html.ts';
import { button } from '../../components/button.ts';
import { copyButton } from '../../components/copy-button.ts';
import { emptyState } from '../../components/empty-state.ts';
import { stateChip } from '../../components/state-chip.ts';
import { downloadStrip } from '../../components/download-strip.ts';
import { FILES_COLUMNS, FORMAT_LABELS, sortedBy } from '../../shared/ui/table-sort.ts';
import { fmtSize, plural } from '../../lib/format.ts';
import { getState } from '../../store/store.ts';
import { icon } from '../../components/icon.ts';
import { $, part } from '../../components/dom.ts';
import { dataTable, headerCells, plainHeaderCells } from '../../components/data-table.ts';
import { facts } from '../models/model-facts.ts';
import { isActiveDownload, transfersPanel } from '../models/model-pane.ts';
import { MAGNET_ICO } from '../models/row-menu.ts';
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
    part('discover-detail').html = transfersPanel(null);
    return;
  }
  const item = selectedDiscoverItem();
  if (!item) {
    part('discover-detail').html = emptyState('Select a model above to inspect its files and download.');
    return;
  }
  const dl = discoverDownloadFor(item);
  const seedBadge = typeof item.seeders === 'number' || typeof item.leechers === 'number'
    ? stateChip(`${plural(item.seeders ?? 0, 'seed')}${typeof item.leechers === 'number' ? ` · ${plural(item.leechers, 'leecher')}` : ''}`, (item.seeders ?? 0) > 0 ? 'ok' : '')
    : '';
  const swarmNote = item.swarm_downloadable
    ? (seedBadge || stateChip(`Available from ${plural(item.swarm_peers || 1, 'peer')}`, 'ok'))
    : (seedBadge || '<span class="muted">Downloads verified files and seeds to peers once saved.</span>');
  const hfLink = item.repo
    ? button({ tip: 'Open its page on Hugging Face in your browser', label: 'Hugging Face', after: icon('external'), small: true, href: `https://huggingface.co/${encodeURI(item.repo)}`, newTab: true })
    : '';
  const poolBtn = item.repo && item.format !== 'gguf'
    ? button({ label: 'Pool GPUs', html: icon('pool'), small: true, tip: 'Run this model across multiple GPUs with shard-only downloads', data: { discoverPool: item.repo } })
    : '';
  const label = item.repo ?? item.name;
  const header = `<div class="strip">
      <strong>${esc(label)}</strong>
      ${copyButton(label)}
      ${swarmNote}
      <span class="spacer"></span>
      ${poolBtn}
      ${hfLink}
    </div>`;

  let dlStrip = '';
  if (isActiveDownload(dl)) {
    const pct = dl.total_bytes ? Math.min(100, Math.round(100 * dl.downloaded_bytes / dl.total_bytes)) : 0;
    const via = dl.source === 'huggingface' ? 'Hugging Face' : plural(dl.peers, 'peer');
    const detail = dl.status === 'verifying'
      ? 'Verifying files…'
      : `${pct}% · ${fmtSize(dl.downloaded_bytes) || '0 B'} / ${fmtSize(dl.total_bytes) || '…'}${dl.bytes_per_second ? ` · ${fmtSize(dl.bytes_per_second)}/s` : ''} · ${via}`;
    dlStrip = `<div class="strip">${downloadStrip({ modelId: dl.model_id, pct, status: dl.status, detail })}</div>`;
  } else if (dl?.status === 'completed') {
    const mlxCmd = (dl.kind === 'dir' || (dl.kind === 'parts' && dl.format === 'safetensors')) ? `mlx_lm.server --model ${JSON.stringify(dl.path)}` : null;
    const serveBtn = mlxCmd ? copyButton(mlxCmd, { label: 'Copy MLX command' }) : '';
    dlStrip = `<div class="strip">${stateChip('Saved & seeding', 'ok')}<code>${esc(dl.path)}</code>${copyButton(dl.path, { label: 'Copy path' })}${serveBtn}${button({ tip: 'Hide this finished download', label: 'Dismiss', small: true, data: { downloadDismiss: dl.model_id } })}</div>`;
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
    part('discover-detail').html = header + dlStrip + p2pStrip + swarmFacts;
    return;
  }

  if (!item.repo) {
    if (item.pirateface?.raw_magnet) {
      const magStrip = !isActiveDownload(dl)
        ? `<div class="strip">
            ${button({ tip: 'Download it over BitTorrent from this magnet link', label: 'Download via BitTorrent', html: MAGNET_ICO, small: true, kind: 'primary', data: { discoverPfMagnet: item.pirateface.magnet } })}
            ${copyButton(item.pirateface.magnet, { label: 'Copy magnet' })}
            <span class="muted">Static model files only (.gguf, .safetensors, .rad, configs) · scripts excluded.</span>
          </div>`
        : '';
      part('discover-detail').html = header + dlStrip + magStrip + facts([
        ['Infohash', `<span class="mono">${esc(item.pirateface.infohash)}</span>`],
        ['Transport', 'BitTorrent DHT + trackers + verified web-seeds'],
      ]);
      return;
    }
    part('discover-detail').html = header + dlStrip;
    return;
  }
  if (!entry || entry.loading) {
    const quickPf = item.pirateface && !isActiveDownload(dl)
      ? `<div class="strip">${button({ tip: 'Download it over BitTorrent, each file checked against Hugging Face', label: 'Download via BitTorrent', html: MAGNET_ICO, small: true, kind: 'primary', data: { discoverPfRepo: item.repo } })}${copyButton(item.pirateface.magnet, { label: 'Copy magnet' })}</div>`
      : '';
    part('discover-detail').html = `${header}${dlStrip}${quickPf}${emptyState(`Loading verified files for ${item.repo}…`)}`;
    return;
  }
  if (entry.error) {
    const fallbackPf = item.pirateface && !isActiveDownload(dl)
      ? `<div class="strip">${button({ tip: 'Download it over BitTorrent, each file checked against Hugging Face', label: 'Download via BitTorrent', html: MAGNET_ICO, small: true, kind: 'primary', data: { discoverPfRepo: item.repo } })}<span class="muted">Works even when Hugging Face is down (${esc(entry.error)}).</span></div>`
      : item.swarm_downloadable && !isActiveDownload(dl)
        ? `<div class="strip">${button({ tip: 'Download its file from peers, checked against its fingerprint', label: `Download P2P (${fmtSize(item.file_bytes) || 'verified'})`, html: icon('download'), small: true, kind: 'primary', data: { discoverP2p: item.swarm_model_id } })}<span class="muted">Hugging Face lookup unavailable (${esc(entry.error)}).</span></div>`
        : emptyState('', { html: `${stateChip(entry.error, 'err')} ${button({ tip: 'Ask Hugging Face again', label: 'Retry', small: true, data: { discoverRetry: item.repo } })}` });
    part('discover-detail').html = header + dlStrip + fallbackPf;
    return;
  }
  const { data } = entry;
  const pfLive = data.pirateface || item.pirateface || null;
  const pfSeedLabel = pfLive && typeof pfLive.seeders === 'number' ? ` (${plural(pfLive.seeders, 'seeder')})` : '';
  const pfActionBtn = pfLive && !isActiveDownload(dl)
    ? button({ label: `BitTorrent${pfSeedLabel}`, html: MAGNET_ICO, small: true, tip: 'Download over BitTorrent from P2P seeders + verified web-seed', data: { discoverPfRepo: item.repo } })
      + (pfLive.magnet ? ` ${copyButton(pfLive.magnet, { label: 'Copy magnet' })}` : '')
    : '';
  const totalBytes = data.files.reduce((sum, f) => sum + (f.size || 0), 0);
  const ggufs = data.files.filter(f => f.name.toLowerCase().endsWith('.gguf'));
  const rads = data.files.filter(f => f.name.toLowerCase().endsWith('.rad'));
  const multiPick = (data.kind === 'gguf' && ggufs.length > 1) || (data.kind === 'rad' && rads.length > 1);
  const rawRows = multiPick ? (data.kind === 'gguf' ? ggufs : rads) : data.files;
  const rows = sortedBy(rawRows, FILES_COLUMNS.find(c => c.key === getState().filesView.sort), getState().filesView.descending);

  const bundleAction = !multiPick && !item.gated
    ? `<div class="strip">
        ${button({ tip: 'Download every file of this repository, then seed it to peers', label: `Download (${fmtSize(totalBytes) || '—'})`, html: icon('download'), small: true, kind: 'primary', data: { discoverPull: item.repo, discoverRev: data.commit ?? getState().discoverRevision } })}
        ${pfActionBtn}
        <span class="muted">${plural(data.files.length, 'safe static file')} · verified by SHA-256.</span>
      </div>`
    : multiPick
      ? `<div class="strip"><span class="muted">Pick a quantization file below to download (${plural(rows.length, 'file')} available; verified by official LFS SHA-256).</span><span class="spacer"></span>${pfActionBtn}</div>`
      : '';

  const filesHead = headerCells(FILES_COLUMNS, getState().filesView, 'data-files-sort')
    + plainHeaderCells([{ label: 'SHA-256', head: 'fit wide' }, ...(multiPick ? [{ label: 'Action', head: 'fit' }] : [])]);
  const filesTable = rows.length ? dataTable({ head: filesHead, body: rows.map(f => {
    const fileDl = multiPick ? discoverDownloadFor(item, f.name) : null;
    let fileAct = '';
    if (multiPick) {
      const existingLocal = (getState().node?.managed_engine?.available_models ?? []).find(m => m.name === f.name);
      if (isActiveDownload(fileDl)) {
        const pct = fileDl.total_bytes ? Math.min(100, Math.round(100 * fileDl.downloaded_bytes / fileDl.total_bytes)) : 0;
        fileAct = `<td class="fit"><span class="mono">${esc(pct)}%</span> ${button({ tip: 'Stop downloading this file', label: 'Cancel', small: true, data: { downloadCancel: fileDl.model_id } })}</td>`;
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
        fileAct = `<td class="fit">${button({ tip: 'Download this file, then seed it to peers', label: btnLabel, html: icon('download'), small: true, kind: 'primary', data: { discoverPullFile: f.name, discoverRepo: item.repo, discoverRev: data.commit ?? getState().discoverRevision } })}</td>`;
      }
    }
    const shaCell = f.sha256
      ? `<span class="copyable"><span class="mono muted" title="${esc(f.sha256)}">${esc(`${f.sha256.slice(0, 12)}…`)}</span>${copyButton(f.sha256, { kind: 'inline' })}</span>`
      : '<span class="muted">—</span>';
    return `<tr>
      <td title="${esc(f.name)}"><code>${esc(f.name)}</code></td>
      <td class="fit num">${esc(fmtSize(f.size) || '—')}</td>
      <td class="fit wide">${shaCell}</td>
      ${fileAct}
    </tr>`;
  }).join('') }) : emptyState('No supported static GGUF, RAD, or safetensors files found at the top level of this repository.');

  part('discover-detail').html = header + dlStrip + bundleAction + filesTable;
}
