// The Models view's side pane: a selected model's providers, downloads, transfers, API snippet and tabs.
import { icon } from '../../components/icon.ts';
import { compactCredits, formatCredits } from '../../shared/economy/money.ts';
import { meetsBits } from '../../shared/models/listings.ts';
import { modelName } from '../../shared/models/model-name.ts';
import { shareState } from '../../shared/models/model-status.ts';
import { apiKindOf, apiSnippet } from '../../shared/ui/explore.ts';
import { esc } from '../../shared/ui/escape-html.ts';
import { downloadStrip, progressBar } from '../../components/download-strip.ts';
import { fmtSize, peerName, plural, priceText } from '../../lib/format.ts';
import { allModels, copiesOf, modelRows, rowKey } from '../../store/selectors.ts';
import { getState } from '../../store/store.ts';
import { modelLabel } from '../activity/activity-view.ts';
import { ROUTE_NAMES } from '../chat/model-picker.ts';
import { machineName } from '../gpu-pool/pool-models.ts';
import { fmtCompact } from '../discover/discover-list.ts';
import { connectionsKnown } from './network-filters.ts';
import { connectionCell, fmtRate, fmtSeconds, fmtSpeed } from '../peers/peers-view.ts';
import {
  capitalized, contextText, copyNote, factBands, facts, formatFact, formatOf, hubLink,
  identityFacts, licenseFacts, licenseName, loadedFact, nameFact, networkLicenseText, offerChecks,
  ownPriceFact, placeOf, publicOverrideControl, quantizationFact, quantizationStatable, quantText,
  servedAsFact, sharingNote, sizeFact, sizeText, sourceFact, typicalFact,
} from './model-facts.ts';
import { fmtCapTag, torrentLimitControl, torrentSeedingControl } from './torrent-limits.ts';
import { MAGNET_ICO } from './row-menu.ts';

// The row selected in the list: a model, a copy shown under its listing, or a listing of several copies.
export const selectedRow = () => modelRows().find(row => rowKey(row) === getState().selectedKey) ?? allModels().find(model => model.model_id === getState().selectedKey);
const NO_SELECTION = '<p class="empty">Select a model to see its details.</p>';

// The least bits per weight chosen for each listing in its Providers tab, by listing id: what
// a chat with the listing then asks for. Kept for this page only.
export const leastBits = new Map();

// A copy as the Providers tab names it: its format and precision, its quantization, then its size.
const copyLabel = model => [formatOf(model), quantText(model), fmtSize(model.file_bytes)].filter(Boolean).join(' · ') || model.name;

// Every provider of every copy in `copies` (network models), the copies below the least bits
// per weight chosen for the listing left out. The choice is offered where copies differ in it.
function providersTable(listingId, copies) {
  const levels = [...new Set<number>(copies.map(copy => copy.bits_per_weight).filter(bits => bits !== null && bits !== undefined))].sort((a, b) => a - b);
  const least = leastBits.get(listingId) ?? null;
  const choice = levels.length > 1
    ? `<div class="strip"><label class="field"><span>Minimum quality</span><select id="least-bits" data-listing="${esc(listingId)}" aria-label="Fewest bits per weight a copy may have">
        <option value="">Any copy</option>${levels.map(bits => `<option value="${bits}"${bits === least ? ' selected' : ''}>${Number(bits.toFixed(1))}-bit or more</option>`).join('')}
      </select></label><span class="muted">A chat with this model is answered by a copy at least this precise.</span></div>` : '';
  const offers = copies.filter(copy => meetsBits(copy.bits_per_weight ?? null, least)).flatMap(copy => copy.offers.map(offer => ({ copy, offer })));
  const connections = connectionsKnown();
  return `${choice}<table><thead><tr><th>Provider</th><th>Copy</th><th class="fit num" title="Credits per million tokens read">Input / M</th><th class="fit num" title="Credits per million tokens written">Output / M</th><th class="fit num wide" title="Tokens per second over its recent answers to you">Speed</th><th class="fit num wide" title="The middle of its recent waits for a first token">First token</th><th class="fit num wide" title="Share of your recent requests it answered">Success</th>${connections ? '<th class="fit wide" title="How your node reaches this peer">Connection</th>' : ''}<th class="fit wide" title="How its answers compared with another copy of the model">Spot checks</th></tr></thead><tbody>${offers.map(({ copy, offer }) => {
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
  }).join('')}</tbody></table>`;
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
const downloadablePeersCount = model => (model.offers ?? []).filter(offer => offer.downloadable).length;

function downloadControl(model) {
  const dl = downloadOf(model.model_id);
  if (isActiveDownload(dl)) {
    const pct = dl.total_bytes ? Math.min(100, Math.round(100 * dl.downloaded_bytes / dl.total_bytes)) : 0;
    const via = dl.source === 'huggingface' ? 'HF HTTPS' : plural(dl.peers, 'peer');
    const detail = dl.status === 'verifying'
      ? 'Verifying SHA-256…'
      : `${pct}% · ${fmtSize(dl.downloaded_bytes) || '0 B'} / ${fmtSize(dl.total_bytes) || '…'}${dl.bytes_per_second ? ` · ${fmtSize(dl.bytes_per_second)}/s` : ''} · ${via}`;
    return downloadStrip({ modelId: model.model_id, pct, status: dl.status, detail });
  }
  if (dl?.status === 'completed') {
    const mlxCmd = (dl.kind === 'dir' || (dl.kind === 'parts' && dl.format === 'safetensors')) ? `mlx_lm.server --model ${JSON.stringify(dl.path)}` : null;
    const serveBtn = mlxCmd ? `<button type="button" class="btn btn-sm" data-copy="${esc(mlxCmd)}" title="Copy command to run this folder with mlx_lm.server">Copy MLX cmd</button>` : '';
    return `<span class="state" data-tone="ok">Downloaded &amp; verified</span><code>${esc(dl.path)}</code><button type="button" class="btn btn-sm" data-copy="${esc(dl.path)}">Copy path</button>${serveBtn}<button type="button" class="btn btn-sm" data-download-dismiss="${esc(model.model_id)}">Dismiss</button>`;
  }
  if (dl && (dl.status === 'failed' || dl.status === 'canceled')) {
    const msg = dl.status === 'failed' ? `Download failed: ${esc(dl.error ?? 'transfer error')}` : 'Download canceled';
    const retry = !model.local && model.downloadable ? `<button type="button" class="btn btn-sm" data-download-model="${esc(model.model_id)}">Retry P2P download</button>` : '';
    return `<span class="state" data-tone="${dl.status === 'failed' ? 'err' : ''}">${msg}</span>${retry}<button type="button" class="btn btn-sm" data-download-dismiss="${esc(model.model_id)}">Dismiss</button>`;
  }
  if (!model.local && model.downloadable) {
    const peers = downloadablePeersCount(model);
    const size = model.file_bytes ? ` (${fmtSize(model.file_bytes)})` : '';
    const kindNote = model.fingerprint?.kind === 'hf-revision'
      ? 'MLX / safetensors / LoRA snapshot over iroh QUIC'
      : model.fingerprint?.kind === 'sha256-parts'
        ? (model.format === 'gguf' ? 'Split GGUF shards over iroh QUIC' : 'Local safetensors / LoRA folder over iroh QUIC')
        : 'Direct over iroh QUIC';
    return `<button type="button" class="btn btn-sm btn-primary" data-download-model="${esc(model.model_id)}">${icon('download')}Download P2P${esc(size)}</button><span class="muted">${kindNote} from ${plural(peers || 1, 'peer')}, verified by SHA-256.</span>`;
  }
  if (!model.local && (model.fingerprint?.kind === 'hf-revision' || model.repository)) {
    return `<button type="button" class="btn btn-sm" data-download-hf="${esc(model.model_id)}">${icon('download')}Pull from HF &amp; seed P2P</button><span class="muted">No peer is sharing this file yet — pull over HTTPS from Hugging Face and seed it to the swarm.</span>`;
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
    ['Ask for it as', `<span class="mono">${esc(listing.listing_id)}</span> <button class="chat-action" data-copy="${esc(listing.listing_id)}">Copy</button>`],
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
    tags.push(`<span class="tag" data-tone="live">${parts.join(' · ')}</span>`);
  }
  const dls = downloadsOfRow(row);
  const running = dls.find(isActiveDownload);
  if (running) {
    const pct = running.total_bytes ? Math.min(100, Math.round(100 * running.downloaded_bytes / running.total_bytes)) : 0;
    tags.push(`<span class="tag" data-tone="live">${running.status === 'verifying' ? 'Verifying…' : `${pct}%`}</span>`);
  } else if (dls.some(d => d.status === 'completed')) {
    tags.push('<span class="tag" data-tone="ok">Saved</span>');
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
  const routes = ['<option value="">Balanced</option>', ...getState().node.route_sorts.map(sort => `<option value="${esc(sort)}"${sort === getState().apiRoute ? ' selected' : ''}>${esc(ROUTE_NAMES[sort] ?? sort)}</option>`)].join('');
  return `<div class="strip">
      ${row.local ? '' : `<label class="field"><span>Route</span><select id="model-api-route" aria-label="How the peer that answers is chosen">${routes}</select></label>`}
      <span class="mono muted" title="${esc(target)}">model = "${esc(target)}"</span>
      <span class="spacer"></span>
      <button type="button" class="btn btn-sm" data-copy="${esc(target)}">Copy API ID</button>
      <button type="button" class="btn btn-sm btn-primary" data-copy="${esc(code)}">Copy snippet</button>
    </div>
    <pre class="code" id="model-api-snippet"><code>${esc(code)}</code></pre>
    <p class="hint explore-note">Your node answers on this machine only. <code>model</code> is ${row.listing ? 'the listing, so any of its copies may answer, each billed as itself' : 'this exact model'}${row.local ? '' : '; the route chooses among its providers and never leaves your node'}.</p>`;
}

export function transfersPanel(row) {
  const active = row ? transfersOfRow(row) : (getState().node?.transfers ?? []);
  const downloads = getState().node?.downloads ?? [];
  if (!active.length && !downloads.length) {
    return `<p class="empty">${row ? 'No active peer transfers or model downloads right now.' : 'No active peer transfers or model downloads right now.'}</p>`;
  }
  const inferenceTable = active.length ? `<table><thead><tr><th class="fit">Direction</th><th>Peer</th><th>Model</th><th class="fit num">Speed</th><th class="fit">Started</th></tr></thead><tbody>${active.map(item => {
    const dir = item.direction === 'serving' ? '<span class="state" data-tone="ok">Serving</span>' : '<span class="state" data-tone="peer">Asking</span>';
    return `<tr>
      <td class="fit">${dir}</td>
      <td>${esc(peerName(item))}</td>
      <td>${modelLabel(item.model_id)}</td>
      <td class="fit num">${fmtSpeed(item.tokens_per_second)}</td>
      <td class="fit">${esc(new Date(item.started_at).toLocaleTimeString())}</td>
    </tr>`;
  }).join('')}</tbody></table>` : '';
  const downloadsTable = downloads.length ? `<table><thead><tr><th>Model download</th><th class="fit">Source</th><th class="fit">Progress</th><th class="fit num">Speed</th><th class="fit num">Seeds</th><th class="fit num">Leechers</th><th class="fit">Action</th></tr></thead><tbody>${downloads.map(dl => {
    const pct = dl.total_bytes ? Math.min(100, Math.round(100 * dl.downloaded_bytes / dl.total_bytes)) : 0;
    const sourceBadge = dl.source === 'huggingface'
      ? '<span class="tag" title="Verified HTTPS pull from Hugging Face (auto-seeds to P2P swarm)">HF HTTPS</span>'
      : dl.source === 'pirateface'
        ? `<span class="tag" data-tone="ok" title="BitTorrent swarm + direct Hugging Face HTTP web-seed (BEP-19)">${MAGNET_ICO} BT + HF</span>`
        : '<span class="tag" data-tone="peer" title="Direct encrypted P2P transfer over iroh QUIC">iroh QUIC</span>';
    let progress;
    let action;
    const dlKey = dl.repo || dl.name || '';
    const capText = dl.source === 'pirateface' ? fmtCapTag(dl.download_limit_bps, dl.upload_limit_bps) : '';
    const limitBtn = dl.source === 'pirateface' && dlKey
      ? `<button type="button" class="btn btn-sm" data-dl-speed-limit="${esc(dlKey)}" data-dl-cur-dl="${dl.download_limit_bps || ''}" data-dl-cur-ul="${dl.upload_limit_bps || ''}" title="Set per-torrent download &amp; upload speed limits">${capText ? esc(capText) : 'Speed cap'}</button> `
      : '';
    if (isActiveDownload(dl)) {
      const label = dl.status === 'verifying' ? 'Verifying…' : `${pct}%`;
      progress = progressBar({ value: dl.status === 'verifying' ? 100 : pct, label, tone: dl.status === 'verifying' ? 'warn' : undefined });
      action = `${limitBtn}<button type="button" class="btn btn-sm" data-download-cancel="${esc(dl.model_id)}">Cancel</button>`;
    } else if (dl.status === 'completed') {
      const canLoad = typeof dl.path === 'string' && dl.path.toLowerCase().endsWith('.gguf');
      const unseededList = (getState().node?.settings?.unseeded_models ?? []).map(v => String(v).toLowerCase());
      const dlPaused = Boolean(dlKey && unseededList.includes(dlKey.toLowerCase())) || Boolean(dl.name && unseededList.includes(dl.name.toLowerCase()));
      const globalOff = !getState().node?.settings?.share_model_files;
      const seedLabel = dlPaused ? 'Paused 100%' : globalOff ? 'Saved 100%' : 'Seeding 100%';
      progress = `<span class="bar"${dlPaused ? ' data-tone="warn"' : ''}><i class="bar__fill--full"></i><span>${seedLabel}</span></span>`;
      const loadBtn = canLoad ? `<button type="button" class="btn btn-sm btn-primary" data-managed-start="${esc(dl.path)}">${icon('play')}Load</button> ` : '';
      const seedToggleBtn = dlKey ? `<button type="button" class="btn btn-sm" data-dl-toggle-seed="${esc(dlKey)}" data-dl-seed-enable="${dlPaused ? '1' : '0'}" title="${dlPaused ? 'Resume BitTorrent & P2P seeding for this model' : 'Pause BitTorrent & P2P seeding for this model'}">${dlPaused ? 'Resume seed' : 'Pause seed'}</button> ` : '';
      const delBtn = dl.path ? ` <button type="button" class="btn btn-sm btn-danger" data-delete-model-path="${esc(dl.path)}" data-delete-model-id="${esc(dl.model_id)}" data-delete-model-label="${esc(dl.name)}" data-delete-model-size="${dl.total_bytes || 0}" title="Delete model files from disk">Delete</button>` : '';
      action = `${loadBtn}${seedToggleBtn}${limitBtn}<button type="button" class="btn btn-sm" data-copy="${esc(dl.path)}">Copy path</button>${delBtn} <button type="button" class="btn btn-sm" data-download-dismiss="${esc(dl.model_id)}">Dismiss</button>`;
    } else {
      progress = `<span class="state" data-tone="${dl.status === 'failed' ? 'err' : ''}">${dl.status === 'failed' ? esc(dl.error ?? 'Failed') : 'Canceled'}</span>`;
      action = `<button type="button" class="btn btn-sm" data-download-dismiss="${esc(dl.model_id)}">Dismiss</button>`;
    }
    const seedVal = dl.source === 'huggingface'
      ? '<span class="muted">HF</span>'
      : typeof dl.seeders === 'number'
        ? (dl.seeders > 0 ? `<span class="verified">${fmtCompact(dl.seeders)}</span>` : '<span class="muted">0</span>')
        : dl.peers > 0
          ? `<span class="verified">${fmtCompact(dl.peers)}</span>`
          : '<span class="muted">—</span>';
    const leechVal = dl.source === 'pirateface' && typeof dl.leechers === 'number'
      ? (dl.leechers > 0 ? `<span class="mono">${fmtCompact(dl.leechers)}</span>` : '<span class="muted">0</span>')
      : '<span class="muted">—</span>';
    return `<tr>
      <td title="${esc(dl.model_id)}">${esc(dl.name)}</td>
      <td class="fit">${sourceBadge}</td>
      <td class="fit">${progress}</td>
      <td class="fit num">${dl.bytes_per_second ? `${fmtSize(dl.bytes_per_second)}/s` : '—'}</td>
      <td class="fit num">${seedVal}</td>
      <td class="fit num">${leechVal}</td>
      <td class="fit">${action}</td>
    </tr>`;
  }).join('')}</tbody></table>` : '';
  return inferenceTable + downloadsTable;
}

export const MODEL_TABS = {
  general() {
    const model = selectedRow();
    if (!model) return NO_SELECTION;
    if (model.listing) return listingFacts(model);
    let sharing = '';
    const deleteBtn = model.deletable
      ? `<button type="button" class="btn btn-sm btn-danger" data-delete-model-id="${esc(model.model_id)}" data-delete-model-path="${esc(model.local_path ?? '')}" data-delete-model-label="${esc(modelName(model).full || model.name)}" data-delete-model-size="${model.file_bytes || 0}" title="Permanently delete this model's files from µSwarm's models folder">Delete files${model.file_bytes ? ` (${esc(fmtSize(model.file_bytes))})` : ''}</button>`
      : '';
    if (model.seeded_only) {
      const seedNote = !model.shareable
        ? `Stored in your models folder. Its license (${esc(model.license.license)}) does not allow sharing.`
        : model.seeding_disabled
          ? 'Stored in your models folder. Torrent & P2P seeding is paused for this model.'
          : !getState().node.settings.share_model_files || !getState().node.settings.seed_models_dir
            ? 'Stored in your models folder. Enable file seeding in Settings → Sharing to seed it to peers.'
            : model.bt_seed?.active
              ? `Seeding via BitTorrent (${plural(model.bt_seed.peers, 'peer')}${model.bt_seed.upload_bps ? ` · ${fmtSize(model.bt_seed.upload_bps)}/s` : ''}) and iroh QUIC.`
              : model.seeding_publicly
                ? 'Seeding directly from your models folder over BitTorrent & iroh QUIC (no inference engine needed).'
                : model.seeding
                  ? 'Seeding from your models folder to your private groups only.'
                  : 'Stored in your models folder, not seeded publicly yet because its license does not clearly allow public sharing.';
      const overrideBox = model.shareable && model.license.sharing === 'unknown'
        ? `<label class="choice"><input type="checkbox" data-public-override="${esc(model.name)}"${model.public_override ? ' checked' : ''}><span class="choice-main"><strong>Seed on the public network anyway</strong><span>Its license doesn’t clearly allow public sharing. Turn this on only if you know you have the right to seed these weights.</span></span></label>`
        : '';
      sharing = `<div class="strip"><span>${seedNote}</span><span class="spacer"></span>${deleteBtn}</div>${torrentSeedingControl(model)}${torrentLimitControl(model)}${overrideBox}`;
    } else if (model.local) {
      // A model its owner shares that cannot be shared leaves nothing to tick in the list: taking the request back is offered here.
      const keep = model.share_requested && shareState(model).box === null
        ? `<button class="btn" data-unshare="${esc(model.name)}">Keep it private</button>` : '';
      sharing = `<div class="strip"><span>${sharingNote(model)}</span>${keep}${deleteBtn ? `<span class="spacer"></span>${deleteBtn}` : ''}</div>${torrentSeedingControl(model)}${torrentLimitControl(model)}${publicOverrideControl(model)}${copyNote(model)}`;
    }
    const dlHtml = !model.local ? downloadControl(model) : '';
    const downloadBanner = dlHtml ? `<div class="strip">${dlHtml}</div>` : '';
    const runsDesc = model.seeded_only
      ? `On disk in ${getState().node.models_dir ?? 'models folder'} (seeded over iroh QUIC without an inference engine)`
      : model.swarm_only
        ? `Discovered on the µSwarm network (${plural(model.seeders, 'seeder')}); clicking Download P2P connects and fetches directly over iroh QUIC`
        : model.local ? `${capitalized(placeOf(model))}, through ${model.source}` : `${model.source} on the network, by their account of it`;
    return sharing + downloadBanner + factBands([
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
      ]],
      ['License', model.local ? licenseFacts(model) : [['License', networkLicenseText(model)]]],
      ['Identity', identityFacts(model)],
    ] as [string, [string, string][]][]);
  },
  pricing() {
    const model = selectedRow();
    if (!model) return NO_SELECTION;
    if (model.seeded_only || model.swarm_only) return '<p class="empty">P2P model file seeding has no inference price.</p>';
    if (model.listing) {
      const each = model.copies.map(copy => [esc(copy.name), `${priceText(copy.price)} per million tokens${model.local ? '' : ' at the lowest'}${copy.typical_price ? `; typically ${priceText(copy.typical_price)}` : ''}`]);
      return `<p class="empty">${model.local ? 'Each copy has its own price: select its row to set it.' : 'Each copy is priced by its providers.'}</p>${facts(each)}`;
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
      return `<p class="empty">${own}. Peers' offers are listed for the models you do not hold.</p>`;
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
  engines() {
    if (!getState().node.engines.length) return '<p class="empty">No engine is connected. Use Add engine.</p>';
    return `<table><thead><tr><th>Address</th><th class="fit">Status</th><th class="fit num">Models</th><th class="fit"></th></tr></thead><tbody>${getState().node.engines.map(engine => `<tr data-engine="${esc(engine.url)}">
        <td class="mono" title="${esc(engine.error ?? '')}">${esc(engine.url)}</td>
        <td class="fit"><span class="state" data-tone="${engine.error ? 'err' : 'ok'}">${engine.error ? esc(engine.error) : 'Connected'}</span></td>
        <td class="fit num">${engine.models.length}</td>
        <td class="fit"><button class="btn" data-share-all="${esc(engine.url)}"${engine.models.some(model => model.shareable && !model.share_requested) ? '' : ' disabled'}>Share all</button></td>
      </tr>`).join('')}</tbody></table>`;
  },
};
