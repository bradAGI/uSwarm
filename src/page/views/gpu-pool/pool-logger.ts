// GPU Pool › Logger: the pool's milestones, newest first, with a live line while shards download.
import { esc } from '../../shared/ui/escape-html.ts';
import { $, part } from '../../components/dom.ts';
import { sortableHead, sortedRows } from '../../components/data-table.ts';
import { textSort } from '../../shared/ui/table-sort.ts';
import { fmtSize, newestOfText } from '../../lib/format.ts';
import { pipelineLogUrl } from '../../store/actions/gpu-pool.ts';
import type { PoolSnapshot } from './pool-snapshot.ts';

// The live line is newer than any event; the natural order is newest first.
const LOGGER_COLUMNS = [
  { key: 'time', label: 'Time', head: 'fit', sort: (row: { ts: number; text: string; html: string }) => row.ts },
  { key: 'event', label: 'Event', sort: (row: { ts: number; text: string; html: string }) => textSort(row.text) },
];

export function renderPoolLogger(view: PoolSnapshot) {
  const { pipeline } = view;
  part('pool-logger-columns').html = sortableHead('pool-logger-table', LOGGER_COLUMNS);
  if (!pipeline) return;
  const exportLink = $<HTMLAnchorElement>('pool-logger-export');
  if (exportLink && !exportLink.getAttribute('href')) exportLink.href = pipelineLogUrl();
  const shownEvents = Array.isArray(pipeline.events) ? pipeline.events.length : 0;
  const totalEvents = Number(pipeline.events_total ?? shownEvents);
  $('pool-logger-count').textContent = `${newestOfText(shownEvents, totalEvents, 'event')}${shownEvents < totalEvents ? '; Export saves them all' : ''}`;
  // 2) Classic µTorrent Logger tab: clean native table of timestamped milestones
  const loggerBody = $('pool-logger-tbody');
  if (loggerBody) {
    const fmtLogTime = ts => {
      try { return new Date(ts).toLocaleTimeString([], { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' }); }
      catch { return ''; }
    };
    const logRows: { ts: number; text: string; html: string }[] = [];
    const sp = pipeline?.starting?.progress;
    if (pipeline.status === 'starting' && sp && sp.total_files > 0) {
      const doneBytes = sp.bytes_done > 0 ? ` · ${fmtSize(sp.bytes_done)}` : '';
      const speed = sp.bps > 0 ? ` (${fmtSize(sp.bps)}/s)` : '';
      logRows.push({ ts: Number.POSITIVE_INFINITY, text: `Downloading ${sp.label || 'shards'}`, html: `<tr><td class="fit mono muted">LIVE</td><td><span class="pool-log-dot" data-tone="info"></span>Downloading ${esc(sp.label || 'shards')} ${esc(sp.done_files)}/${esc(sp.total_files)}${esc(doneBytes)}${esc(speed)}${sp.current_file ? ` · ${esc(sp.current_file)}` : ''}</td></tr>` });
    }
    const events = Array.isArray(pipeline.events) ? [...pipeline.events].reverse() : [];
    for (const ev of events) {
      const ts = typeof ev.ts === 'number' ? ev.ts : Date.parse(ev.ts);
      logRows.push({ ts: Number.isFinite(ts) ? ts : null, text: String(ev.text ?? ''), html: `<tr><td class="fit mono muted">${esc(fmtLogTime(ev.ts))}</td><td><span class="pool-log-dot" data-tone="${esc(ev.tone || 'info')}"></span>${esc(ev.text)}</td></tr>` });
    }
    part('pool-logger-tbody').html = logRows.length
      ? sortedRows('pool-logger-table', LOGGER_COLUMNS, logRows).map(row => row.html).join('')
      : `<tr><td class="fit mono muted">—</td><td class="muted">No pool events yet. Start a model to record GPU probing, layer splits, and transfer milestones here.</td></tr>`;
  }
}
