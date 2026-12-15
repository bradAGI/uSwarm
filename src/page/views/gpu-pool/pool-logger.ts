// GPU Pool › Logger: the pool's milestones, newest first, with a live line while shards download.
import { esc } from '../../shared/ui/escape-html.ts';
import { $, part } from '../../components/dom.ts';
import { fmtSize } from '../../lib/format.ts';
import type { PoolSnapshot } from './pool-snapshot.ts';

export function renderPoolLogger(view: PoolSnapshot) {
  const { pipeline } = view;
  if (!pipeline) return;
  // 2) Classic µTorrent Logger tab: clean native table of timestamped milestones
  const loggerBody = $('pool-logger-tbody');
  if (loggerBody) {
    const fmtLogTime = ts => {
      try { return new Date(ts).toLocaleTimeString([], { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' }); }
      catch { return ''; }
    };
    const logRows = [];
    const sp = pipeline?.starting?.progress;
    if (pipeline.status === 'starting' && sp && sp.total_files > 0) {
      const doneBytes = sp.bytes_done > 0 ? ` · ${fmtSize(sp.bytes_done)}` : '';
      const speed = sp.bps > 0 ? ` (${fmtSize(sp.bps)}/s)` : '';
      logRows.push(`<tr><td class="fit mono muted">LIVE</td><td><span class="pool-log-dot" data-tone="info"></span>Downloading ${esc(sp.label || 'shards')} ${sp.done_files}/${sp.total_files}${esc(doneBytes)}${esc(speed)}${sp.current_file ? ` · ${esc(sp.current_file)}` : ''}</td></tr>`);
    }
    const events = Array.isArray(pipeline.events) ? [...pipeline.events].reverse() : [];
    for (const ev of events) {
      logRows.push(`<tr><td class="fit mono muted">${esc(fmtLogTime(ev.ts))}</td><td><span class="pool-log-dot" data-tone="${esc(ev.tone || 'info')}"></span>${esc(ev.text)}</td></tr>`);
    }
    if (!logRows.length) {
      logRows.push(`<tr><td class="fit mono muted">—</td><td class="muted">No pool events yet. Start a model to record GPU probing, layer splits, and transfer milestones here.</td></tr>`);
    }
    part('pool-logger-tbody').html = logRows.join('');
  }
}
