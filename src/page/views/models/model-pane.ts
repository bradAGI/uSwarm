// The Models view's side pane: a selected model's providers, downloads, transfers, API snippet and tabs.
import { tag } from '../../components/badge.ts';
import { button } from '../../components/button.ts';
import { copyButton } from '../../components/copy-button.ts';
import { emptyState } from '../../components/empty-state.ts';
import { checkboxChoice } from '../../components/switch.ts';
import { icon } from '../../components/icon.ts';
import { stateChip } from '../../components/state-chip.ts';
import { compactCredits, formatCredits } from '../../shared/economy/money.ts';
import { meetsBits } from '../../shared/models/listings.ts';
import { modelName } from '../../shared/models/model-name.ts';
import { shareState } from '../../shared/models/model-status.ts';
import { apiKindOf, apiSnippet } from '../../shared/ui/explore.ts';
import { esc } from '../../shared/ui/escape-html.ts';
import { sortableTable } from '../../components/data-table.ts';
import { numberSort, rankSort, textSort, timeSort } from '../../shared/ui/table-sort.ts';
import { downloadStrip, pauseButton, progressBar } from '../../components/download-strip.ts';
import { downloadEta, durationText } from '../../shared/ui/download-eta.ts';
import { canReveal, loadFact } from './model-loading.ts';
import { fmtSize, peerName, plural, priceText } from '../../lib/format.ts';
import { allModels, copiesOf, isSplitRow, modelRows, rowKey } from '../../store/selectors.ts';
import { getState } from '../../store/store.ts';
import { modelLabel, modelLabelText } from '../activity/activity-view.ts';
import { ROUTE_NAMES } from '../chat/model-picker.ts';
import { machineName, poolModelDisplayName, splitRepoForModel } from '../gpu-pool/pool-models.ts';
import { buildPoolGeneralHtml, buildPoolPiecesHtml } from '../gpu-pool/pool-general.ts';
import { buildPoolGpusHtml, buildPoolSplitSettingsHtml } from '../gpu-pool/pool-gpus.ts';
import { poolSnapshot } from '../gpu-pool/pool-snapshot.ts';
import { fmtCompact } from '../discover/discover-list.ts';
import { connectionsKnown } from './network-filters.ts';
import { connectionCell, fmtRate, fmtSeconds, fmtSpeed } from '../peers/peers-view.ts';
import {
  capitalized, contextText, copyNote, factBands, facts, formatFact, formatOf, hubLink,
  identityFacts, licenseFacts, licenseName, loadedFact, nameFact, networkLicenseText, offerChecks,
  ownPriceFact, checksSort, placeOf, publicOverrideControl, quantizationFact, quantizationStatable, quantText,
  servedAsFact, sharingNote, sizeFact, sizeText, sourceFact, typicalFact,
} from './model-facts.ts';
import { selectInput } from '../../components/form-field.ts';

// Per-model P2P file seeding toggle (`unseeded_models` opt-out list).
function fileSeedingControl(model) {
  if (!model?.local || !model.shareable) return '';
  if (!model.seeded_only && !model.can_seed_files) return '';
  const enabled = !model.seeding_disabled;
  const globalOff = !getState().node.settings.share_model_files || (model.seeded_only && !getState().node.settings.seed_models_dir);
  let detail;
  if (!enabled) {
    detail = 'P2P file seeding is paused for this model. Other models are unaffected.';
  } else if (globalOff) {
    detail = 'Allowed for this model, but P2P file seeding is off globally in Settings → Sharing.';
  } else if (model.seeding_publicly) {
    detail = 'Seeding verified weights to peers over encrypted iroh QUIC.';
  } else if (model.seeding) {
    detail = 'Seeding verified weights to your private groups over encrypted iroh QUIC.';
  } else {
    detail = 'Allowed for this model. Seeds verified weights over iroh QUIC when permitted by license.';
  }
  return checkboxChoice({ tip: 'Let connected peers download its verified files over iroh QUIC', label: 'Seed model files (iroh P2P)', description: detail, checked: Boolean(enabled), data: { toggleSeed: model.name } });
}

// The row selected in the list: a model, a copy shown under its listing, or a listing of several copies.
export const selectedRow = () => modelRows().find(row => rowKey(row) === getState().selectedKey) ?? allModels().find(model => model.model_id === getState().selectedKey);
const NO_SELECTION = emptyState('Select a model to see its details.');

// The least bits per weight chosen for each listing in its Providers tab, by listing id: what
// a chat with the listing then asks for. Kept for this page only.
export const leastBits = new Map();

// A copy as the Providers tab names it: its format and precision, its quantization, then its size.
const copyLabel = model => [formatOf(model), quantText(model), fmtSize(model.file_bytes)].filter(Boolean).join(' · ') || model.name;

// Connections sort straight ones first.
const CONNECTION_ORDER = rankSort(['direct', 'relayed']);
// A download's state, in the order a list of downloads reads best: what moves first, then what is done.
// Sources: peers over iroh QUIC, then Hugging Face HTTPS.
const SOURCE_ORDER = rankSort(['iroh', 'p2p', 'huggingface']);
const DOWNLOAD_ORDER = rankSort(['downloading', 'verifying', 'queued', 'paused', 'completed', 'failed', 'canceled']);

// Every provider of every copy in `copies` (network models), the copies below the least bits
// per weight chosen for the listing left out. The choice is offered where copies differ in it.
function providersTable(listingId, copies) {
  const levels = [...new Set<number>(copies.map(copy => copy.bits_per_weight).filter(bits => bits !== null && bits !== undefined))].sort((a, b) => a - b);
  const least = leastBits.get(listingId) ?? null;
  const choice = levels.length > 1
    ? `<div class="strip"><label class="field"><span>Minimum quality</span>${selectInput({ id: 'least-bits', data: { listing: listingId }, ariaLabel: 'Fewest bits per weight a copy may have', options: [{ value: '', label: 'Any copy' }, ...levels.map(bits => ({ value: bits, label: `${Number(bits.toFixed(1))}-bit or more`, selected: bits === least }))] })}</label><span class="muted">A chat with this model is answered by a copy at least this precise.</span></div>` : '';
  const offers = copies.filter(copy => meetsBits(copy.bits_per_weight ?? null, least)).flatMap(copy => copy.offers.map(offer => ({ copy, offer })));
  const connections = connectionsKnown();
  const columns = [
    { key: 'provider', label: 'Provider', sort: ({ offer }) => textSort(peerName(offer)) },
    { key: 'copy', label: 'Copy', sort: ({ copy }) => textSort(copyLabel(copy)) },
    { key: 'input', label: 'Input / M', head: 'fit num', title: 'Swarm Points per million tokens read', sort: ({ offer }) => numberSort(offer.price?.input) },
    { key: 'output', label: 'Output / M', head: 'fit num', title: 'Swarm Points per million tokens written', sort: ({ offer }) => numberSort(offer.price?.output) },
    { key: 'speed', label: 'Speed', head: 'fit num wide', title: 'Tokens per second over its recent answers to you', sort: ({ offer }) => numberSort(offer.tokens_per_second) },
    { key: 'first_token', label: 'First token', head: 'fit num wide', title: 'The middle of its recent waits for a first token', sort: ({ offer }) => numberSort(offer.first_token_ms) },
    { key: 'success', label: 'Success', head: 'fit num wide', title: 'Share of your recent requests it answered', sort: ({ offer }) => numberSort(offer.success_rate) },
    ...(connections ? [{ key: 'connection', label: 'Connection', head: 'fit wide', title: 'How your node reaches this peer', sort: ({ offer }) => CONNECTION_ORDER(getState().node.peers.find(candidate => candidate.peer_id === offer.peer_id)?.connection?.kind) }] : []),
    { key: 'checks', label: 'Spot checks', head: 'fit wide', title: 'How its answers compared with another copy of the model', sort: ({ offer }) => checksSort(offer.checks) },
  ];
  return choice + sortableTable({ id: 'model-providers-table', columns, rows: offers, row: ({ copy, offer }) => {
    const price = part => (offer.far_above_typical ? `<span class="steep" title="Far above what peers typically ask">${formatCredits(offer.price[part])}</span>` : formatCredits(offer.price[part]));
    const peer = getState().node.peers.find(candidate => candidate.peer_id === offer.peer_id);
    return `<tr data-peer-id="${esc(offer.peer_id)}" data-model-id="${esc(offer.model_id)}">
        <td>${esc(peerName(offer))}</td>
        <td title="${esc(copy.name)}">${esc(copyLabel(copy))}</td>
        <td class="fit num">${price('input')}</td>
        <td class="fit num">${price('output')}</td>
        <td class="fit num wide">${fmtSpeed(offer.tokens_per_second)}</td>
        <td class="fit num wide">${fmtSeconds(offer.first_token_ms)}</td>
        <td class="fit num wide">${fmtRate(offer.success_rate)}</td>
        ${connections ? connectionCell(peer?.connection) : ''}
        <td class="fit wide">${offer.checks ? offerChecks(offer) : '<span class="muted">not checked yet</span>'}</td>
      </tr>`;
  } });
}

// A listing's price as a range: "from" its lowest on the network, where a buyer pays the one it
// is answered by; lowest to highest for this device's own copies, each priced by its owner.
// It is shown where space is tight, so in compact credits ("1.5k").
export function rangeText(range, part, local) {
  const { min, max } = range[part];
  if (min === max) return compactCredits(min);
  return local ? `${compactCredits(min)} – ${compactCredits(max)}` : `from ${compactCredits(min)}`;
}

// P2P model file download state for a model id.
export const downloadOf = modelId => (getState().node?.downloads ?? []).find(d => d.model_id === modelId) ?? null;
export const isActiveDownload = dl => dl && (dl.status === 'downloading' || dl.status === 'verifying');
// A download still under way, running or paused: it is drawn with its bar and its controls.
export const isUnfinishedDownload = dl => isActiveDownload(dl) || dl?.status === 'paused';

// How fast a download goes and the time it has left, as one line ("12.0 MB/s · 3 min left"); empty while not known.
export function downloadPace(dl) {
  if (dl?.status !== 'downloading' || !dl.bytes_per_second) return '';
  const left = durationText(downloadEta(dl).secondsLeft);
  return `${fmtSize(dl.bytes_per_second)}/s${left ? ` · ${left} left` : ''}`;
}

// A running or paused download in words: how far, how fast, how long left, and from where.
export function downloadDetail(dl) {
  if (dl.status === 'verifying') return 'Verifying SHA-256…';
  const { pct } = downloadEta(dl);
  const sizes = `${fmtSize(dl.downloaded_bytes) || '0 B'} / ${fmtSize(dl.total_bytes) || '…'}`;
  if (dl.status === 'paused') return `Paused at ${pct}% · ${sizes}`;
  const via = dl.source === 'huggingface' ? 'Hugging Face' : plural(dl.peers, 'peer');
  const pace = downloadPace(dl);
  return `${pct}% · ${sizes}${pace ? ` · ${pace}` : ''} · ${via}`;
}
const downloadablePeersCount = model => (model.offers ?? []).filter(offer => offer.downloadable).length;

function downloadControl(model) {
  const dl = downloadOf(model.model_id);
  if (isUnfinishedDownload(dl)) {
    return downloadStrip({ modelId: model.model_id, pct: downloadEta(dl).pct, status: dl.status, detail: downloadDetail(dl) });
  }
  if (dl?.status === 'completed') {
    const mlxCmd = (dl.kind === 'dir' || (dl.kind === 'parts' && dl.format === 'safetensors')) ? `mlx_lm.server --model ${JSON.stringify(dl.path)}` : null;
    const serveBtn = mlxCmd ? copyButton(mlxCmd, { label: 'Copy MLX command', tip: 'Copy command to run this folder with mlx_lm.server' }) : '';
    return `${stateChip('Downloaded & verified', 'ok')}<code>${esc(dl.path)}</code>${copyButton(dl.path, { label: 'Copy path' })}${serveBtn}${button({ tip: 'Hide this finished download', label: 'Dismiss', small: true, data: { downloadDismiss: model.model_id } })}`;
  }
  if (dl && (dl.status === 'failed' || dl.status === 'canceled')) {
    const msg = dl.status === 'failed' ? `Download failed: ${dl.error ?? 'transfer error'}` : 'Download canceled';
    const retry = !model.local && model.downloadable ? button({ tip: 'Try the download from peers again', label: 'Retry P2P download', small: true, data: { downloadModel: model.model_id } }) : '';
    return `${stateChip(msg, dl.status === 'failed' ? 'err' : '')}${retry}${button({ tip: 'Hide this download', label: 'Dismiss', small: true, data: { downloadDismiss: model.model_id } })}`;
  }
  if (!model.local && model.downloadable) {
    const peers = downloadablePeersCount(model);
    const size = model.file_bytes ? ` (${fmtSize(model.file_bytes)})` : '';
    const kindNote = model.fingerprint?.kind === 'hf-revision'
      ? 'MLX / safetensors / LoRA snapshot over iroh QUIC'
      : model.fingerprint?.kind === 'sha256-parts'
        ? (model.format === 'gguf' ? 'Split GGUF shards over iroh QUIC' : 'Local safetensors / LoRA folder over iroh QUIC')
        : 'Direct over iroh QUIC';
    return `${button({ tip: 'Download its file from peers, checked against its fingerprint', label: `Download P2P${size}`, html: icon('download'), small: true, kind: 'primary', data: { downloadModel: model.model_id } })}<span class="muted">${kindNote} from ${plural(peers || 1, 'peer')}, verified by SHA-256.</span>`;
  }
  if (!model.local && (model.fingerprint?.kind === 'hf-revision' || model.repository)) {
    return `${button({ tip: 'Download verified files over HTTPS from Hugging Face', label: 'Pull from Hugging Face', html: icon('download'), small: true, data: { downloadHf: model.model_id } })}<span class="muted">No peer is sharing this file yet — pull verified weights over HTTPS from Hugging Face.</span>`;
  }
  if (!model.local && model.verified) {
    return '<span class="muted">None of its providers currently shares this model for P2P download.</span>';
  }
  return '';
}

// The details of a listing of several copies, for the General tab.
function listingFacts(row) {
  const { listing, copies, local } = row;
  const licenses = [...new Set(copies.map(licenseName))];
  const downloadable = local ? [] : copies.map(copy => ({ copy, html: downloadControl(copy) })).filter(item => item.html);
  const downloadsRow = downloadable.length
    ? [['P2P download', `<div class="download-list">${downloadable.map(({ copy, html }) => `<div class="download-row"><span class="muted">${esc(copyLabel(copy))}</span>${html}</div>`).join('')}</div>`]]
    : [];
  return facts([
    ['Model', listing.base ? `${hubLink(listing.base)}, as its copies declare` : esc(listing.name)],
    ['Copies', `${copies.length}: ${copies.map(copy => esc(`${copy.name} (${copyLabel(copy)})`)).join(', ')}`],
    ...downloadsRow,
    ['Runs on', local ? `${capitalized([...new Set(listing.copies.map(copy => placeOf(allModels().find(model => model.model_id === copy.model_id) ?? {})))].join(', '))}. Share and price each copy from its own row` : `${plural(listing.providers, 'peer')} on the network, by their account of it`],
    ['Prices', esc(['input', 'output'].map(part => `${rangeText(listing.price_range, part, local)} ${part}`).join(' · ') + ' per million tokens')],
    ...(local ? [] : [['Best speed', `${fmtSpeed(listing.best_tokens_per_second)}${listing.best_tokens_per_second === null ? '. Nobody has answered you yet' : ', the fastest any provider answered you'}`]]),
    ['License', esc(licenses.join(', ')) || 'None declared'],
    ['Ask for it as', `<span class="mono">${esc(listing.listing_id)}</span> ${copyButton(listing.listing_id, { kind: 'inline' })}`],
  ]);
}

// Active transfers touching a model row (or any copy of a listing).
function transfersOfRow(row) {
  const ids = new Set(copiesOf(row).map(copy => copy.model_id));
  return (getState().node?.transfers ?? []).filter(transfer => ids.has(transfer.model_id));
}

function downloadsOfRow(row) {
  const ids = new Set(copiesOf(row).map(copy => copy.model_id));
  return (getState().node?.downloads ?? []).filter(dl => ids.has(dl.model_id));
}

export function rowTransferTag(row) {
  const tags = [];
  const active = transfersOfRow(row);
  if (active.length) {
    const serving = active.filter(item => item.direction === 'serving');
    const asking = active.filter(item => item.direction === 'asking');
    const rate = active.reduce((sum, item) => sum + (item.tokens_per_second ?? 0), 0);
    const parts = [
      serving.length && `${serving.length} serving`,
      asking.length && `${asking.length} asking`,
      rate && `${rate} tok/s`,
    ].filter(Boolean);
    tags.push(tag(parts.join(' · '), { tone: 'live' }));
  }
  const dls = downloadsOfRow(row);
  const running = dls.find(isActiveDownload);
  const paused = dls.find(dl => dl.status === 'paused');
  if (running) {
    const pct = running.total_bytes ? Math.min(100, Math.round(100 * running.downloaded_bytes / running.total_bytes)) : 0;
    tags.push(tag(running.status === 'verifying' ? 'Verifying…' : `${pct}%`, { tone: 'live' }));
  } else if (paused) {
    tags.push(tag(`Paused ${downloadEta(paused).pct}%`));
  } else if (dls.some(d => d.status === 'completed')) {
    tags.push(tag('Saved', { tone: 'ok' }));
  }
  return tags.length ? ` ${tags.join(' ')}` : '';
}

// Capabilities array of a row (local capabilities object or network array).
function capabilitiesOfRow(row) {
  const caps = new Set();
  for (const copy of copiesOf(row)) {
    if (Array.isArray(copy.capabilities)) for (const c of copy.capabilities) caps.add(c);
    else if (copy.capabilities) for (const [k, v] of Object.entries(copy.capabilities)) if (v) caps.add(k);
  }
  return [...caps];
}

function modelApiPanel(row) {
  const target = row.listing ? row.listing.listing_id : row.model_id;
  const caps = capabilitiesOfRow(row);
  const code = apiSnippet({ baseUrl: location.origin, model: target, kind: apiKindOf(caps.length ? caps : ['chat']), sort: row.local ? null : getState().apiRoute });
  const routes = selectInput({ id: 'model-api-route', ariaLabel: 'How the peer that answers is chosen', options: [{ value: '', label: 'Balanced' }, ...getState().node.route_sorts.map(sort => ({ value: sort, label: ROUTE_NAMES[sort] ?? sort, selected: sort === getState().apiRoute }))] });
  return `<div class="strip">
      ${row.local ? '' : `<label class="field"><span>Route</span>${routes}</label>`}
      <span class="mono muted" title="${esc(target)}">model = "${esc(target)}"</span>
      <span class="spacer"></span>
      ${copyButton(target, { label: 'Copy API ID' })}
      ${copyButton(code, { label: 'Copy snippet', kind: 'primary' })}
    </div>
    <pre class="code" id="model-api-snippet"><code>${esc(code)}</code></pre>
    <p class="hint explore-note">Your node answers on this machine only. <code>model</code> is ${row.listing ? 'the listing, so any of its copies may answer, each billed as itself' : 'this exact model'}${row.local ? '' : '; the route chooses among its providers and never leaves your node'}.</p>`;
}

// `scope` names the view the panel is drawn in (`model`, `discover`), for its tables' ids.
export function transfersPanel(row, scope = 'model') {
  const active = row ? transfersOfRow(row) : (getState().node?.transfers ?? []);
  const downloads = getState().node?.downloads ?? [];
  if (!active.length && !downloads.length) {
    return emptyState('No active peer transfers or model downloads right now.', { iconName: 'download', headline: 'No downloads' });
  }
  const inferenceColumns = [
    { key: 'direction', label: 'Direction', head: 'fit', sort: item => (item.direction === 'serving' ? 0 : 1) },
    { key: 'peer', label: 'Peer', sort: item => textSort(peerName(item)) },
    { key: 'model', label: 'Model', sort: item => textSort(modelLabelText(item.model_id)) },
    { key: 'speed', label: 'Speed', head: 'fit num', sort: item => numberSort(item.tokens_per_second) },
    { key: 'started', label: 'Started', head: 'fit', sort: item => timeSort(item.started_at) },
  ];
  const inferenceTable = active.length ? sortableTable({ id: `${scope}-transfers-table`, className: 'table--stack', columns: inferenceColumns, rows: active, row: item => {
    const dir = item.direction === 'serving' ? stateChip('Serving', 'ok') : stateChip('Asking', 'peer');
    return `<tr>
      <td class="fit">${dir}</td>
      <td>${esc(peerName(item))}</td>
      <td>${modelLabel(item.model_id)}</td>
      <td class="fit num">${fmtSpeed(item.tokens_per_second)}</td>
      <td class="fit">${esc(new Date(item.started_at).toLocaleTimeString())}</td>
    </tr>`;
  } }) : '';
  const downloadColumns = [
    { key: 'name', label: 'Model download', sort: dl => textSort(dl.name) },
    { key: 'source', label: 'Source', head: 'fit', sort: dl => SOURCE_ORDER(dl.source) },
    { key: 'progress', label: 'Progress', head: 'fit', sort: dl => [DOWNLOAD_ORDER(dl.status), dl.total_bytes ? dl.downloaded_bytes / dl.total_bytes : 0] },
    { key: 'speed', label: 'Speed', head: 'fit num', sort: dl => numberSort(dl.bytes_per_second || null) },
    { key: 'left', label: 'Time left', head: 'fit num', title: 'At the present speed', sort: dl => numberSort(dl.status === 'downloading' ? downloadEta(dl).secondsLeft : null) },
    { key: 'peers', label: 'Peers', head: 'fit num', sort: dl => (dl.source === 'huggingface' ? null : numberSort(dl.peers)) },
    { key: 'action', label: 'Action', head: 'fit', plain: true },
  ];
  const downloadsTable = downloads.length ? sortableTable({ id: `${scope}-downloads-table`, className: 'table--stack', columns: downloadColumns, rows: downloads, row: dl => {
    const pct = dl.total_bytes ? Math.min(100, Math.round(100 * dl.downloaded_bytes / dl.total_bytes)) : 0;
    const sourceBadge = dl.source === 'huggingface'
      ? tag('HF HTTPS', { title: 'Verified HTTPS pull from Hugging Face' })
      : tag('iroh QUIC', { tone: 'peer', title: 'Direct encrypted P2P transfer over iroh QUIC' });
    let progress;
    let action;
    const dlKey = dl.repo || dl.name || '';
    if (isUnfinishedDownload(dl)) {
      const label = dl.status === 'verifying' ? 'Verifying…' : dl.status === 'paused' ? `Paused ${pct}%` : `${pct}%`;
      progress = progressBar({ value: dl.status === 'verifying' ? 100 : pct, label, tone: dl.status === 'downloading' ? undefined : 'warn' });
      action = `${pauseButton(dl.model_id, dl.status)} ${button({ tip: 'Stop this download and delete what arrived', label: 'Cancel', small: true, data: { downloadCancel: dl.model_id } })}`;
    } else if (dl.status === 'completed') {
      const canLoad = typeof dl.path === 'string' && dl.path.toLowerCase().endsWith('.gguf');
      const unseededList = (getState().node?.settings?.unseeded_models ?? []).map(v => String(v).toLowerCase());
      const dlPaused = Boolean(dlKey && unseededList.includes(dlKey.toLowerCase())) || Boolean(dl.name && unseededList.includes(dl.name.toLowerCase()));
      const globalOff = !getState().node?.settings?.share_model_files;
      const seedLabel = dlPaused ? 'Paused 100%' : globalOff ? 'Saved 100%' : 'Seeding 100%';
      progress = progressBar({ value: 100, label: seedLabel, tone: dlPaused ? 'warn' : undefined });
      const loadBtn = canLoad ? `${button({ tip: 'Load this file in the built-in engine', label: 'Load', html: icon('play'), small: true, kind: 'primary', data: { managedStart: dl.path } })} ` : '';
      const seedToggleBtn = dlKey ? `${button({ label: dlPaused ? 'Resume seed' : 'Pause seed', small: true, tip: dlPaused ? 'Resume P2P file seeding for this model' : 'Pause P2P file seeding for this model', data: { dlToggleSeed: dlKey, dlSeedEnable: dlPaused ? '1' : '0' } })} ` : '';
      const delBtn = dl.path ? ` ${button({ label: 'Delete', small: true, kind: 'danger', tip: 'Delete model files from disk', data: { deleteModelPath: dl.path, deleteModelId: dl.model_id, deleteModelLabel: dl.name, deleteModelSize: dl.total_bytes || 0 } })}` : '';
      action = `${loadBtn}${seedToggleBtn}${copyButton(dl.path, { label: 'Copy path' })}${delBtn} ${button({ tip: 'Hide this finished download', label: 'Dismiss', small: true, data: { downloadDismiss: dl.model_id } })}`;
    } else {
      progress = stateChip(dl.status === 'failed' ? dl.error ?? 'Failed' : 'Canceled', dl.status === 'failed' ? 'err' : '');
      action = button({ tip: 'Hide this download', label: 'Dismiss', small: true, data: { downloadDismiss: dl.model_id } });
    }
    const peerVal = dl.source === 'huggingface'
      ? '<span class="muted">HF</span>'
      : dl.peers > 0
        ? `<span class="verified">${fmtCompact(dl.peers)}</span>`
        : '<span class="muted">—</span>';
    return `<tr>
      <td title="${esc(dl.model_id)}">${esc(dl.name)}</td>
      <td class="fit">${sourceBadge}</td>
      <td class="fit">${progress}</td>
      <td class="fit num"${dl.bytes_per_second ? '' : ' data-empty'}>${dl.bytes_per_second ? esc(`${fmtSize(dl.bytes_per_second)}/s`) : '—'}</td>
      <td class="fit num"${downloadPace(dl).includes('left') ? '' : ' data-empty'}>${esc(durationText(dl.status === 'downloading' ? downloadEta(dl).secondsLeft : null)) || '—'}</td>
      <td class="fit num"${peerVal.includes('>—<') ? ' data-empty' : ''}>${peerVal}</td>
      <td class="fit">${action}</td>
    </tr>`;
  } }) : '';
  return inferenceTable + downloadsTable;
}

export const MODEL_TABS = {
  general() {
    const model = selectedRow();
    if (!model) return NO_SELECTION;
    if (model.pool_only) return buildPoolGeneralHtml(poolSnapshot(model.pool_repo));
    if (model.listing) return listingFacts(model);
    let splitHeader = '';
    if (isSplitRow(model)) {
      const snap = poolSnapshot(model.pool_repo);
      splitHeader = buildPoolPiecesHtml(snap) + `<div class="strip">
        ${button({ label: 'Stop split', html: icon('stop'), small: true, tip: 'Stop this multi-GPU split', data: { poolAction: 'stop' } })}
        ${button({ label: 'GPUs & layers', html: icon('pool'), small: true, tip: 'Inspect each GPU and its layer slice', data: { modelTab: 'layers' } })}
        <span class="spacer"></span>
        ${button({ label: 'GPU Pool hardware', small: true, tip: 'Open GPU Pool hardware monitor, shard cache, and cluster tuning', data: { poolNav: 'pool' } })}
      </div>`;
    }
    let sharing = '';
    const revealBtn = canReveal(model)
      ? button({ label: 'Open containing folder', small: true, html: icon('folder'), tip: 'Show its file or folder in your file manager', data: { modelReveal: true } })
      : '';
    const deleteBtn = (model.deletable
      ? button({ label: `Delete files${model.file_bytes ? ` (${fmtSize(model.file_bytes)})` : ''}`, small: true, kind: 'danger', tip: 'Delete this model\'s files from this device (asks first)', data: { deleteModelId: model.model_id, deleteModelPath: model.local_path ?? '', deleteModelLabel: modelName(model).full || model.name, deleteModelSize: model.file_bytes || 0 } })
      : '') + (revealBtn ? ` ${revealBtn}` : '');
    if (model.seeded_only) {
      const seedNote = !model.shareable
        ? `Stored in your models folder. Its license (${esc(model.license.license)}) does not allow sharing.`
        : model.seeding_disabled
          ? 'Stored in your models folder. P2P file seeding is paused for this model.'
          : !getState().node.settings.share_model_files || !getState().node.settings.seed_models_dir
            ? 'Stored in your models folder. Enable file seeding in Settings → Sharing to seed it to peers.'
            : model.seeding_publicly
              ? 'Seeding directly from your models folder over encrypted iroh QUIC (no inference engine needed).'
              : model.seeding
                ? 'Seeding from your models folder to your private groups only.'
                : 'Stored in your models folder, not seeded publicly yet because its license does not clearly allow public sharing.';
      const overrideBox = model.shareable && model.license.sharing === 'unknown'
        ? checkboxChoice({ tip: 'Seed it to strangers although its license is unclear', label: 'Seed on the public network anyway', description: 'Its license doesn’t clearly allow public sharing. Turn this on only if you know you have the right to seed these weights.', checked: Boolean(model.public_override), data: { publicOverride: model.name } })
        : '';
      sharing = `<div class="strip"><span>${seedNote}</span><span class="spacer"></span>${deleteBtn}</div>${fileSeedingControl(model)}${overrideBox}`;
    } else if (model.local) {
      // A model its owner shares that cannot be shared leaves nothing to tick in the list: taking the request back is offered here.
      const keep = model.share_requested && shareState(model).box === null
        ? button({ tip: 'Stop sharing this model with peers', label: 'Keep it private', data: { unshare: model.name } }) : '';
      // A note that says sharing does not reach whom it was asked for is a warning (Studio draws it amber, with its icon).
      const warns = !model.shareable || (model.share_requested && !model.shared && !model.shared_publicly);
      sharing = `<div class="strip${warns ? ' strip--warn' : ''}">${warns ? `<span class="strip__icon">${icon('alert')}</span>` : ''}<span>${sharingNote(model)}</span>${keep}${deleteBtn ? `<span class="spacer"></span>${deleteBtn}` : ''}</div>${fileSeedingControl(model)}${publicOverrideControl(model)}${copyNote(model)}`;
    }
    const dlHtml = !model.local ? downloadControl(model) : '';
    const downloadBanner = dlHtml ? `<div class="strip">${dlHtml}</div>` : '';
    const runsDesc = model.seeded_only
      ? `On disk in ${getState().node.models_dir ?? 'models folder'} (seeded over iroh QUIC without an inference engine)`
      : model.swarm_only
        ? `Discovered on the µSwarm network (${plural(model.seeders, 'seeder')}); clicking Download P2P connects and fetches directly over iroh QUIC`
        : model.local ? `${capitalized(placeOf(model))}, through ${model.source}` : `${model.source} on the network, by their account of it`;
    return splitHeader + sharing + downloadBanner + factBands([
      ['Model', [
        nameFact(model),
        ...servedAsFact(model),
        ...(model.declared_name && model.declared_name !== modelName(model).full ? [['Declared name', esc(model.declared_name)]] : []),
        ...sourceFact(model),
        formatFact(model),
        ...(quantizationStatable(model) && !model.seeded_only ? [quantizationFact(model)] : []),
        ['Parameters', model.parameters ? model.parameters.toLocaleString() : 'Not known'],
        ...(model.context_length ? [['Context', `${contextText(model.context_length)} tokens, as trained${model.local ? '' : ', as its providers claim'}`]] : []),
        ['Size', sizeText(model)],
      ]],
      ['Where it runs', [
        ['Runs on', esc(runsDesc)],
        ...(model.cluster ? [['Spread across', `This device and ${model.cluster.helpers.map(helper => esc(machineName(helper.peer_id))).join(', ')}, your own machines`]] : []),
        ['Peers', `${model.peers.toLocaleString()} ${model.swarm_only ? 'seed' : 'serve'}${model.peers === 1 ? 's' : ''} this exact model${model.local ? ' besides you' : ''}`],
        ...(model.seeded_only || model.swarm_only ? [] : [loadedFact(model)]),
        ...(loadFact(model) ? [loadFact(model)] : []),
        ...(() => {
          const split = !model.cluster ? splitRepoForModel(model) : null;
          if (!split) return [];
          const est = split.gb ? ` <span class="muted">· ~${esc(String(split.gb))} GB est. memory</span>` : '';
          return [['Other ways', `${button({ tip: 'Split this model across multiple GPUs in GPU Pool instead', label: `Split ${poolModelDisplayName(split.repo)} across GPUs`, kind: 'inline', data: { splitInPool: split.repo } })}${est}`]];
        })(),
      ]],
      ['License', model.local ? licenseFacts(model) : [['License', networkLicenseText(model)]]],
      ['Identity', identityFacts(model)],
    ] as [string, [string, string][]][]);
  },
  layers() {
    const model = selectedRow();
    if (!model || !isSplitRow(model)) return NO_SELECTION;
    return buildPoolGpusHtml(poolSnapshot(model.pool_repo));
  },
  split() {
    const model = selectedRow();
    if (!model || !isSplitRow(model)) return NO_SELECTION;
    return buildPoolSplitSettingsHtml(poolSnapshot(model.pool_repo));
  },
  pricing() {
    const model = selectedRow();
    if (!model) return NO_SELECTION;
    if (model.pool_only) return emptyState('Start this split to serve it and set a price.');
    if (model.seeded_only || model.swarm_only) return emptyState('P2P model file seeding has no inference price.');
    if (model.listing) {
      const each = model.copies.map(copy => [esc(copy.name), `${priceText(copy.price)} per million tokens${model.local ? '' : ' at the lowest'}${copy.typical_price ? `; typically ${priceText(copy.typical_price)}` : ''}`]);
      return `${emptyState(model.local ? 'Each copy has its own price: select its row to set it.' : 'Each copy is priced by its providers.')}${facts(each)}`;
    }
    if (!model.local) return facts([['Lowest price', `${priceText(model.price)} per million tokens`], typicalFact(model)]);
    const steep = model.far_above_typical ? ' <span class="steep">far above typical</span>' : '';
    return facts([
      ownPriceFact(model),
      sizeFact(model),
      ['Asked of peers now', `${priceText(model.price)} per million tokens${steep}`],
      typicalFact(model),
    ]);
  },
  providers() {
    const model = selectedRow();
    if (!model) return NO_SELECTION;
    if (model.local) {
      const own = model.listing ? 'You serve these copies' : `You serve this model${model.peers ? `, and ${plural(model.peers, 'other peer')} serve${model.peers === 1 ? 's' : ''} the same exact model` : ''}`;
      return emptyState(`${own}. Peers' offers are listed for the models you do not hold.`);
    }
    return providersTable(model.listing?.listing_id ?? model.model_id, copiesOf(model));
  },
  api() {
    const model = selectedRow();
    if (!model) return NO_SELECTION;
    return modelApiPanel(model);
  },
  transfers() {
    return transfersPanel(selectedRow());
  },
};
