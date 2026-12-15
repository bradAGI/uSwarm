// Discover: the selected repository's files, downloads and transfers.
import { esc } from '../../shared/ui/escape-html.ts';
import { downloadStrip } from '../../components/download-strip.ts';
import { FILES_COLUMNS, FORMAT_LABELS, sortedBy } from '../../shared/ui/table-sort.ts';
import { fmtSize, plural } from '../../lib/format.ts';
import { getState } from '../../store/store.ts';
import { icon } from '../../components/icon.ts';
import { $, part } from '../../components/dom.ts';
import { headerCells } from '../../components/data-table.ts';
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
    part('discover-detail').html = '<p class="empty">Select a model above to inspect its files and download.</p>';
    return;
  }
  const dl = discoverDownloadFor(item);
  const seedBadge = typeof item.seeders === 'number' || typeof item.leechers === 'number'
    ? `<span class="state" data-tone="${(item.seeders ?? 0) > 0 ? 'ok' : ''}">${plural(item.seeders ?? 0, 'seed')}${typeof item.leechers === 'number' ? ` · ${plural(item.leechers, 'leecher')}` : ''}</span>`
    : '';
  const swarmNote = item.swarm_downloadable
    ? (seedBadge || `<span class="state" data-tone="ok">Available from ${plural(item.swarm_peers || 1, 'peer')}</span>`)
    : (seedBadge || '<span class="muted">Downloads verified files and seeds to peers once saved.</span>');
  const hfLink = item.repo
    ? `<a class="btn btn-sm" href="https://huggingface.co/${encodeURI(item.repo)}" target="_blank" rel="noopener noreferrer">Hugging Face${icon('external')}</a>`
    : '';
  const poolBtn = item.repo && item.format !== 'gguf'
    ? `<button type="button" class="btn btn-sm" data-discover-pool="${esc(item.repo)}" title="Run this model across multiple GPUs with shard-only downloads">${icon('pool')}Pool GPUs</button>`
    : '';
  const label = item.repo ?? item.name;
  const header = `<div class="strip">
      <strong>${esc(label)}</strong>
      <button type="button" class="btn btn-sm" data-copy="${esc(label)}">Copy</button>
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
    const serveBtn = mlxCmd ? `<button type="button" class="btn btn-sm" data-copy="${esc(mlxCmd)}">Copy MLX cmd</button>` : '';
    dlStrip = `<div class="strip"><span class="state" data-tone="ok">Saved &amp; seeding</span><code>${esc(dl.path)}</code><button type="button" class="btn btn-sm" data-copy="${esc(dl.path)}">Copy path</button>${serveBtn}<button type="button" class="btn btn-sm" data-download-dismiss="${esc(dl.model_id)}">Dismiss</button></div>`;
  }

  const cacheKey = item.repo ? `${item.repo.toLowerCase()}@${getState().discoverRevision}` : null;
  const entry = cacheKey ? discoverFilesCache.get(cacheKey) : null;

  if (item.swarm_downloadable && !entry) {
    const sizeText = item.file_bytes ? fmtSize(item.file_bytes) : 'verified';
    const p2pStrip = !item.local && !isActiveDownload(dl) && dl?.status !== 'completed'
      ? `<div class="strip">
          <button type="button" class="btn btn-sm btn-primary" data-discover-p2p="${esc(item.swarm_model_id)}" data-discover-repo="${esc(item.repo ?? '')}">${icon('download')}Download (${esc(sizeText)}) from ${plural(item.swarm_peers || 1, 'peer')}</button>
          ${item.repo ? `<button type="button" class="btn btn-sm" data-discover-inspect-hf="${esc(item.repo)}">Inspect Hugging Face files</button>` : ''}
        </div>`
      : '';
    const swarmFacts = facts([
      ['Model', esc(label)],
      ['Availability', plural(item.swarm_peers || 1, 'peer')],
      ['Format', esc(FORMAT_LABELS[item.format] ?? item.format ?? '—')],
      ['Size', esc(item.file_bytes ? fmtSize(item.file_bytes) : '—')],
      ['License', esc(item.license ?? 'Not stated')],
      ['Fingerprint', `<span class="mono">${esc(item.swarm_model_id.slice(0, 16))}…</span> <button type="button" class="btn btn-sm" data-copy="${esc(item.swarm_model_id)}">Copy ID</button>`],
    ]);
    part('discover-detail').html = header + dlStrip + p2pStrip + swarmFacts;
    return;
  }

  if (!item.repo) {
    if (item.pirateface?.raw_magnet) {
      const magStrip = !isActiveDownload(dl)
        ? `<div class="strip">
            <button type="button" class="btn btn-sm btn-primary" data-discover-pf-magnet="${esc(item.pirateface.magnet)}">${MAGNET_ICO}Download via BitTorrent</button>
            <button type="button" class="btn btn-sm" data-copy="${esc(item.pirateface.magnet)}">Copy magnet</button>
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
      ? `<div class="strip"><button type="button" class="btn btn-sm btn-primary" data-discover-pf-repo="${esc(item.repo)}">${MAGNET_ICO}Download via BitTorrent</button><button type="button" class="btn btn-sm" data-copy="${esc(item.pirateface.magnet)}">Copy magnet</button></div>`
      : '';
    part('discover-detail').html = `${header}${dlStrip}${quickPf}<p class="empty">Loading verified files for ${esc(item.repo)}…</p>`;
    return;
  }
  if (entry.error) {
    const fallbackPf = item.pirateface && !isActiveDownload(dl)
      ? `<div class="strip"><button type="button" class="btn btn-sm btn-primary" data-discover-pf-repo="${esc(item.repo)}">${MAGNET_ICO}Download via BitTorrent</button><span class="muted">Works even when Hugging Face is down (${esc(entry.error)}).</span></div>`
      : item.swarm_downloadable && !isActiveDownload(dl)
        ? `<div class="strip"><button type="button" class="btn btn-sm btn-primary" data-discover-p2p="${esc(item.swarm_model_id)}">${icon('download')}Download P2P (${esc(fmtSize(item.file_bytes) || 'verified')})</button><span class="muted">Hugging Face lookup unavailable (${esc(entry.error)}).</span></div>`
        : `<p class="empty"><span class="state" data-tone="err">${esc(entry.error)}</span> <button type="button" class="btn btn-sm" data-discover-retry="${esc(item.repo)}">Retry</button></p>`;
    part('discover-detail').html = header + dlStrip + fallbackPf;
    return;
  }
  const { data } = entry;
  const pfLive = data.pirateface || item.pirateface || null;
  const pfSeedLabel = pfLive && typeof pfLive.seeders === 'number' ? ` (${plural(pfLive.seeders, 'seeder')})` : '';
  const pfActionBtn = pfLive && !isActiveDownload(dl)
    ? `<button type="button" class="btn btn-sm" data-discover-pf-repo="${esc(item.repo)}" title="Download over BitTorrent from P2P seeders + verified web-seed">${MAGNET_ICO}BitTorrent${esc(pfSeedLabel)}</button>`
      + (pfLive.magnet ? ` <button type="button" class="btn btn-sm" data-copy="${esc(pfLive.magnet)}">Copy magnet</button>` : '')
    : '';
  const totalBytes = data.files.reduce((sum, f) => sum + (f.size || 0), 0);
  const ggufs = data.files.filter(f => f.name.toLowerCase().endsWith('.gguf'));
  const rads = data.files.filter(f => f.name.toLowerCase().endsWith('.rad'));
  const multiPick = (data.kind === 'gguf' && ggufs.length > 1) || (data.kind === 'rad' && rads.length > 1);
  const rawRows = multiPick ? (data.kind === 'gguf' ? ggufs : rads) : data.files;
  const rows = sortedBy(rawRows, FILES_COLUMNS.find(c => c.key === getState().filesView.sort), getState().filesView.descending);

  const bundleAction = !multiPick && !item.gated
    ? `<div class="strip">
        <button type="button" class="btn btn-sm btn-primary" data-discover-pull="${esc(item.repo)}" data-discover-rev="${esc(data.commit ?? getState().discoverRevision)}">${icon('download')}Download (${esc(fmtSize(totalBytes) || '—')})</button>
        ${pfActionBtn}
        <span class="muted">${plural(data.files.length, 'safe static file')} · verified by SHA-256.</span>
      </div>`
    : multiPick
      ? `<div class="strip"><span class="muted">Pick a quantization file below to download (${plural(rows.length, 'file')} available; verified by official LFS SHA-256).</span><span class="spacer"></span>${pfActionBtn}</div>`
      : '';

  const filesTable = rows.length ? `<table><thead><tr>${headerCells(FILES_COLUMNS, getState().filesView, 'data-files-sort')}<th class="fit wide">SHA-256</th>${multiPick ? '<th class="fit">Action</th>' : ''}</tr></thead><tbody>${rows.map(f => {
    const fileDl = multiPick ? discoverDownloadFor(item, f.name) : null;
    let fileAct = '';
    if (multiPick) {
      const existingLocal = (getState().node?.managed_engine?.available_models ?? []).find(m => m.name === f.name);
      if (isActiveDownload(fileDl)) {
        const pct = fileDl.total_bytes ? Math.min(100, Math.round(100 * fileDl.downloaded_bytes / fileDl.total_bytes)) : 0;
        fileAct = `<td class="fit"><span class="mono">${esc(pct)}%</span> <button type="button" class="btn btn-sm" data-download-cancel="${esc(fileDl.model_id)}">Cancel</button></td>`;
      } else if (fileDl?.status === 'completed' || existingLocal) {
        const localPath = fileDl?.path || existingLocal?.path;
        const isGguf = f.name.toLowerCase().endsWith('.gguf');
        const runningThis = isGguf && getState().node?.managed_engine?.status === 'running' && getState().node?.managed_engine?.model_path === localPath;
        const delFileBtn = localPath ? ` <button type="button" class="btn btn-sm btn-danger" data-delete-model-path="${esc(localPath)}" data-delete-model-label="${esc(f.name)}" data-delete-model-size="${esc(f.size || 0)}" title="Delete model file from disk">Delete</button>` : '';
        fileAct = isGguf
          ? `<td class="fit">${runningThis ? '<span class="state" data-tone="ok">Running</span>' : `<button type="button" class="btn btn-sm btn-primary" data-discover-run="${esc(localPath)}">${icon('play')}Run</button>`}${delFileBtn}</td>`
          : `<td class="fit"><span class="state" data-tone="ok">Saved</span>${delFileBtn}</td>`;
      } else {
        const btnLabel = f.name.toLowerCase().endsWith('.gguf') ? `${icon('download')}Download &amp; Run` : `${icon('download')}Download`;
        fileAct = `<td class="fit"><button type="button" class="btn btn-sm btn-primary" data-discover-pull-file="${esc(f.name)}" data-discover-repo="${esc(item.repo)}" data-discover-rev="${esc(data.commit ?? getState().discoverRevision)}">${btnLabel}</button></td>`;
      }
    }
    const shaCell = f.sha256
      ? `<span class="copyable"><span class="mono muted" title="${esc(f.sha256)}">${esc(`${f.sha256.slice(0, 12)}…`)}</span><button type="button" class="chat-action" data-copy="${esc(f.sha256)}">Copy</button></span>`
      : '<span class="muted">—</span>';
    return `<tr>
      <td title="${esc(f.name)}"><code>${esc(f.name)}</code></td>
      <td class="fit num">${esc(fmtSize(f.size) || '—')}</td>
      <td class="fit wide">${shaCell}</td>
      ${fileAct}
    </tr>`;
  }).join('')}</tbody></table>` : '<p class="empty">No supported static GGUF, RAD, or safetensors files found at the top level of this repository.</p>';

  part('discover-detail').html = header + dlStrip + bundleAction + filesTable;
}
