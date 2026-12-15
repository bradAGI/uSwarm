// Models peers asked for that nobody serves, and finding a model on the DHT.
import { esc } from '../../shared/ui/escape-html.ts';
import { tag } from '../../components/badge.ts';
import { button } from '../../components/button.ts';
import { copyButton } from '../../components/copy-button.ts';
import { nextSort, sortedBy, WANTED_COLUMNS, WANTED_DESCENDING_FIRST } from '../../shared/ui/table-sort.ts';
import { fmtRelativeTime, plural } from '../../lib/format.ts';
import { findModels } from '../../store/actions/models.ts';
import { receiveNodeState } from '../../store/actions/node.ts';
import { getState, update } from '../../store/store.ts';
import { $, into, part } from '../../components/dom.ts';
import { headerCells, plainHeaderCells } from '../../components/data-table.ts';
import { fullFingerprint, shortFingerprint } from './model-facts.ts';
import { renderModelsAlert } from './models-view.ts';

// The exact identifier a wanted model can be had by, and how it is fetched: an Ollama tag
// a peer stated, or the Hugging Face repository and revision its fingerprint names.
function wantedSource(model) {
  if (model.ollama_tag) return `ollama pull ${model.ollama_tag}`;
  if (model.fetch) return `${model.fetch.repo}@${model.fetch.revision}`;
  return null;
}

let wantedView = { sort: 'last_asked', descending: true };

export function renderWanted() {
  const q = getState().modelsQuery.trim().toLowerCase();
  const filtered = q ? getState().node.wanted.filter(m => (m.name ?? m.model_id).toLowerCase().includes(q) || (wantedSource(m) ?? '').toLowerCase().includes(q)) : getState().node.wanted;
  const list = sortedBy(filtered, WANTED_COLUMNS.find(c => c.key === wantedView.sort), wantedView.descending);
  part('wanted-columns').html = `${headerCells(WANTED_COLUMNS, wantedView, 'data-wanted-sort')}${plainHeaderCells([{ label: 'How to get it', title: 'Where it can be had, as peers state it. Nothing is downloaded for you.' }, { label: 'Action', head: 'fit' }])}`;
  part('wanted-tbody').html = list.map(model => {
    const source = wantedSource(model);
    const how = source
      ? `<span class="copyable"><code title="${esc(source)}">${esc(source)}</code>${copyButton(source)}</span>`
      : `<span class="muted" title="${model.fingerprint ? esc(fullFingerprint(model.fingerprint)) : 'Asked for by name or id only'}">${model.fingerprint ? `Fingerprint ${esc(shortFingerprint(model.fingerprint))}…` : 'Not known'}</span>`;
    const totalWanted = (model.peers ?? 0) + (model.asked_here ? 1 : 0);
    const wantedBy = `${esc(totalWanted)}${model.asked_here ? tag('you') : ''}`;
    const repoHint = model.fetch?.repo ?? (typeof model.name === 'string' && /^[A-Za-z0-9._-]+\/[A-Za-z0-9._-]+$/.test(model.name) ? model.name : null);
    const findBtn = button({ label: 'Find on DHT', small: true, title: 'Query Mainline DHT and Nostr swarm for seeders', data: { findDht: model.model_id } });
    const pullBtn = repoHint
      ? ` ${button({ label: 'Open in Get Models', small: true, title: 'Open in Get Models to pull from the µSwarm network or Hugging Face and seed P2P', data: { pullHfRepo: repoHint, pullHfRev: model.fetch?.revision ?? 'main' } })}`
      : '';
    const askedExact = model.last_asked ? new Date(model.last_asked).toLocaleString() : '';
    return `<tr data-wanted-id="${esc(model.model_id)}">
      <td class="name" title="${esc(model.model_id)}">${esc(model.name ?? `${model.model_id.slice(0, 12)}…`)}</td>
      <td class="fit num">${wantedBy}</td>
      <td class="fit num wide">${esc(model.requests)}</td>
      <td class="fit wide" title="${esc(askedExact)}">${esc(fmtRelativeTime(model.last_asked))}</td>
      <td class="fit num wide">${esc(model.served_by)}</td>
      <td>${how}</td>
      <td class="fit">${findBtn}${pullBtn}</td>
    </tr>`;
  }).join('');
  $('wanted-empty').hidden = list.length > 0;
  if (!list.length) {
    into($('wanted-empty')).html = q && getState().node.wanted.length
      ? '<p>No wanted models match this filter.</p>'
      : '<p>Nothing is wanted that you do not serve. Models appear here when you or your peers ask for one nobody serves.</p>';
  }
}

export async function findOnDht(query, button = null) {
  const term = (query ?? '').trim();
  if (!term) {
    $('list-search').focus();
    update({ modelsNotice: 'Type a repository name (e.g. Qwen/Qwen3-8B) or 64-character model ID in the search box, then click Find on DHT.' });
    renderModelsAlert();
    return;
  }
  update({ modelsError: '' });
  update({ modelsNotice: '' });
  if (button) button.disabled = true;
  try {
    const res = await findModels({ query: term });
    receiveNodeState(res.state);
    const parts = [
      res.dht_queried && 'queried Mainline DHT',
      res.dialed && `dialed ${plural(res.dialed, 'swarm seeder')}`,
    ].filter(Boolean);
    update({ modelsNotice: parts.length
      ? `Swarm lookup for "${term}": ${parts.join(' and ')}. Matching seeders appear here as they connect.`
      : `No DHT bootstrap or matching swarm seeders found for "${term}" yet.` });
    renderModelsAlert();
  } catch (err) {
    update({ modelsError: err.message });
    renderModelsAlert();
  } finally {
    if (button) button.disabled = false;
  }
}

// Wires this view's controls; app.ts calls it once, in page order.
export function mountWanted() {
  $('wanted-head').addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    const key = e.target.closest<HTMLElement>('[data-wanted-sort]')?.dataset.wantedSort;
    if (!key) return;
    wantedView = nextSort(wantedView, key, WANTED_DESCENDING_FIRST);
    renderWanted();
  });
}
