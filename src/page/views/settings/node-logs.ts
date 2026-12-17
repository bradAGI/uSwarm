// The node's recent log lines (GET /api/logs) in a dialog opened from Settings › General: a level
// to show at least, the lines oldest first, and Refresh, Copy and Download. The lines are those the
// node already wrote to stderr, kept in its memory only.
import { esc } from '../../shared/ui/escape-html.ts';
import { fetchLogs } from '../../node-api/client.ts';
import { saveFile } from '../../lib/save-file.ts';
import { plural } from '../../lib/format.ts';
import { button } from '../../components/button.ts';
import { copyText } from '../../components/copy-button.ts';
import { isDialogOpen, openDialog } from '../../components/dialog.ts';
import { $, part } from '../../components/dom.ts';
import { selectInput } from '../../components/form-field.ts';
import { icon } from '../../components/icon.ts';

const LEVELS = [['debug', 'Everything'], ['info', 'Info and worse'], ['warn', 'Warnings and errors'], ['error', 'Errors only']];
let level = 'info';
let shown = '';

const lineText = ({ time, level: lineLevel, text }) => `${new Date(time).toISOString()} ${lineLevel.padEnd(5)} ${text}`;

async function load() {
  part('node-logs-lines').html = '<span class="muted">Reading the log…</span>';
  try {
    const { lines, capacity } = await fetchLogs(level);
    shown = lines.map(lineText).join('\n');
    part('node-logs-lines').html = lines.length
      ? lines.map(line => `<span class="node-logs__line node-logs__line--${esc(line.level)}">${esc(lineText(line))}</span>`).join('\n')
      : '<span class="muted">No lines at this level yet.</span>';
    $('node-logs-count').textContent = `${plural(lines.length, 'line')}; the node keeps its last ${capacity}.`;
    const view = $('node-logs-lines');
    view.scrollTop = view.scrollHeight;
  } catch (err) {
    shown = '';
    part('node-logs-lines').html = `<span class="node-logs__line--error">${esc(`The log could not be read: ${err.message}`)}</span>`;
  }
}

export function openNodeLogs() {
  const modal = openDialog({
    title: 'Server log',
    body: `<div class="node-logs">
        <div class="node-logs__bar">
          ${selectInput({ id: 'node-logs-level', ariaLabel: 'Show lines at this level and worse', options: LEVELS.map(([value, label]) => ({ value, label, selected: value === level })) })}
          <span class="node-logs__count muted" id="node-logs-count" role="status"></span>
          ${button({ tip: 'Read the log again', label: 'Refresh', html: icon('refresh'), data: { action: 'refresh' } })}
          ${button({ tip: 'Copy the lines shown', label: 'Copy', html: icon('copy'), data: { action: 'copy' } })}
          ${button({ tip: 'Save the lines shown as a text file', label: 'Download', html: icon('download'), data: { action: 'download' } })}
        </div>
        <pre class="node-logs__lines" id="node-logs-lines" tabindex="0" aria-label="Log lines, oldest first"></pre>
        <p class="hint">The lines this node wrote to its error output, kept in memory only. They never hold a key, a token or what a content check read.</p>
      </div>
      <div class="modal-actions">${button({ tip: 'Close the log', label: 'Close', attributes: { 'data-close': '' } })}</div>`,
    actions: {
      refresh: () => load(),
      copy: control => copyText(control, shown),
      download: () => saveFile(`uswarm-log-${new Date().toISOString().slice(0, 19).replaceAll(':', '-')}.txt`, `${shown}\n`, 'text/plain'),
    },
  });
  modal.querySelector('#node-logs-level').addEventListener('change', e => {
    level = (e.target as HTMLSelectElement).value;
    if (isDialogOpen()) load();
  });
  load();
}

// Wires this view's controls; app.ts calls it once, in page order.
export function mountNodeLogs() {
  $('settings-open-logs').addEventListener('click', openNodeLogs);
}
