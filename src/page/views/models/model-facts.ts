// What the Models view says about a model: where it runs, its size, format, license, source and the rest.
import { formatCredits } from '../../shared/economy/money.ts';
import { modelName } from '../../shared/models/model-name.ts';
import { engineHost, servesNothing, shareState } from '../../shared/models/model-status.ts';
import { STATED_QUANTIZATIONS } from '../../shared/models/quantization.ts';
import { esc } from '../../shared/ui/html.ts';
import { fmtSize, plural, priceText } from '../../shared/format.ts';
import { allModels } from '../../store/selectors.ts';
import { getState } from '../../store/store.ts';
import { $ } from '../components/dom.ts';
import { closeModal, openModal } from '../dialogs.ts';
import { licenseFactText, UNKNOWN_LICENSE } from '../network-filters.ts';
import { checkedText } from '../peers.ts';
import { statedBy } from './model-table.ts';
import { saveSharing } from './models-view.ts';

// Where a model runs, as { tone, text }: here, or at peers.
// The machine one of your models runs on: this one, or the host of an engine on another machine
// of yours, which this node only passes requests to.
export const placeOf = model => engineHost(model.source) ?? 'this device';

// Where a model runs: on peers, on this machine, or on another machine one of its engines is on.
// Whether it can serve is the Sharing column's to say.
export function runsOn(model) {
  if (model.seeded_only) return { tone: model.seeding ? 'ok' : '', text: 'On disk' };
  if (model.swarm_only) return { tone: 'peer', text: `Swarm (${plural(model.seeders, 'seeder')})` };
  if (!model.local) return { tone: 'peer', text: plural(model.peers, 'peer') };
  return { tone: 'ok', text: capitalized(placeOf(model)) };
}

// Values are HTML: anything an engine, a peer or a file named goes through esc first.
export const facts = pairs => `<dl class="facts">${pairs.map(([term, value]) => `<dt>${term}</dt><dd>${value}</dd>`).join('')}</dl>`;

// What spot checks found of one peer's offer of a model.
export function offerChecks({ checks }) {
  if (!checks) return '';
  return checks.failed
    ? ` <span class="steep" title="${esc(checkedText(checks))}">failed spot checks: not asked</span>`
    : ` <span class="muted" title="${esc(checkedText(checks))}">${checks.agreed}/${checks.probes} checks</span>`;
}

// Sizes are stated in gigabytes of 10^9 bytes, a thousand of the megabytes the suggested price counts in.
export const BYTES_PER_GB = 1e9;

// A model's size, with, for a mixture of experts, the part of it read for each token.
export function sizeText(model) {
  if (!model.file_bytes) return 'Not known';
  // Less than the whole file only for a mixture of experts, which runs a token through a few of them.
  const active = model.active_bytes < model.file_bytes ? `, of which ${fmtSize(model.active_bytes)} is read for each token: the price suggested for it follows from that` : '';
  return `${fmtSize(model.file_bytes)}${model.size_stated ? ', as you stated it' : ''}${active}`;
}

// A local model's size, and for one whose size the node could not read, the owner's statement of it.
export function sizeFact(model) {
  if (model.file_bytes && !model.size_stated) return ['Size', sizeText(model)];
  const stated = model.size_stated ? model.file_bytes / BYTES_PER_GB : '';
  const field = `<input type="number" id="model-size" min="0" step="any" value="${stated}" placeholder="GB" aria-label="Size of its weights, in GB">`;
  const note = model.size_stated
    ? 'As you stated it. Peers are told this size, which nothing checks, and the suggested price follows from it.'
    : 'Not known to this node, so the price suggested for it is a gigabyte\'s. State the size of its weights to price it, and to show peers, by that size.';
  return ['Size', `<span class="inline">${field}<button class="btn" data-set-size="${esc(model.name)}">Set</button></span> <span class="muted">${note}</span>`];
}

// The repository a model's weights are a copy of: for a local model the model's own declaration,
// or else the owner's statement of it, which the owner can make, change or take back here.
export function sourceFact(model) {
  if (!model.local) return model.converted_from ? [['Converted from', `${hubLink(model.converted_from)}, ${model.source_stated ? 'as its provider\'s owner states it: nothing read from the weights confirms it' : 'as its providers claim'}`]] : [];
  if (model.converted_from && !model.source_stated) return [['Converted from', `${hubLink(model.converted_from)}, as the model declares it`]];
  const field = `<input type="text" id="model-source" value="${esc(model.source_stated ? model.converted_from : '')}" placeholder="org/repository" spellcheck="false" aria-label="Hugging Face repository its weights were converted from">`;
  const note = model.source_stated
    ? 'As you stated it. Peers are told this and nothing verifies it: it puts this model in that repository\'s listing, where it is still billed and spot-checked as itself.'
    : 'Not declared by the model. If you know the Hugging Face repository its weights were converted from, state it to list this model with the other copies of it. Peers are told this and nothing verifies it.';
  return [['Converted from', `<span class="inline">${field}<button class="btn" data-set-source="${esc(model.name)}">Set</button></span> <span class="muted">${note}</span>`]];
}

// Whether the owner can state how a model's weights are quantized: a model of theirs of which none was read.
export const quantizationStatable = model => model.local && (!model.quantization || model.quantization_stated);

// The owner's statement of how a local model's weights are quantized, from a fixed list, for a
// model of which none was read, which the owner can make, change or take back here.
export function quantizationFact(model) {
  const label = model.quantization?.label;
  const options = ['<option value="">Not stated</option>', ...STATED_QUANTIZATIONS.map(stated => `<option${stated === label ? ' selected' : ''}>${esc(stated)}</option>`)].join('');
  const note = model.quantization_stated
    ? 'As you stated it. Peers are told this and nothing verifies it: requests that name quantization levels choose by it.'
    : 'Not read from the model. If you know how its weights are quantized, state it so that requests that name quantization levels can choose it. Peers are told this and nothing verifies it.';
  return ['Quantization', `<span class="inline"><select id="model-quantization" aria-label="How its weights are quantized">${options}</select><button class="btn" data-set-quantization="${esc(model.name)}">Set</button></span> <span class="muted">${note}</span>`];
}

// The two parts of a price, with what each is called where the owner sets it.
export const PRICE_PARTS = [['input', 'Input / M', 'to read'], ['output', 'Output / M', 'to write']];

// The owner's own base price for a local model, in place of the one its size suggests, in
// credits per million tokens.
export function ownPriceFact(model) {
  const set = getState().node.settings.model_base_prices[model.name] ?? {};
  const fields = PRICE_PARTS.map(([part, label, verb]) =>
    `<span class="muted">${label}</span> <input type="text" inputmode="decimal" id="model-price-${part}" value="${set[part] === undefined ? '' : formatCredits(set[part])}" placeholder="${formatCredits(model.suggested_price[part])}" aria-label="Your base price ${verb} a million tokens, in credits">`).join(' ');
  return ['Your prices', `<span class="inline">${fields}<button class="btn" data-set-price="${esc(model.name)}">Set</button></span>
    <span class="muted">Credits per million tokens, before demand moves them. Either left empty is the one its size suggests: ${priceText(model.suggested_price)}.</span>`];
}

// What peers typically ask for a model, and whether this node's own price is far above that.
export function typicalFact(model) {
  return ['Typical price', model.typical_price === null
    ? `No ${model.local ? 'other ' : ''}peer serves this model`
    : `${priceText(model.typical_price)} per million tokens, the median among the peers that serve it${model.far_above_typical ? '. <span class="steep">Yours is far above it</span>' : ''}`];
}

export const PERMISSIONS = { allowed: 'Allowed by the license', forbidden: 'Forbidden by the license', unknown: 'Not known' };
const FORMATS = { gguf: 'GGUF', rad: 'RAD', safetensors: 'Safetensors' };
const TOKENS_PER_K = 1024;
// A context in tokens as models are known by it, "256K" for 262,144.
export const contextText = tokens => (tokens % TOKENS_PER_K === 0 ? `${tokens / TOKENS_PER_K}K` : tokens.toLocaleString());
export const REVISION_KIND = 'hf-revision';

// How a model's weights are stored, for its details: the file format and the quantization
// together ("RAD · Mixed 4+8-bit"), then the average bits per weight beside them.
export function formatFact(model) {
  const stored = [FORMATS[model.format], model.quantization?.label].filter(Boolean).map(esc).join(' · ');
  const whose = model.local ? (model.quantization_stated ? ', the quantization as you stated it' : '') : ', as its providers claim';
  const bits = model.bits_per_weight ? ` <span class="muted">${Number(model.bits_per_weight.toFixed(1))} bits per weight on average</span>` : '';
  return ['Format', stored ? `${stored}${whose}${bits}` : `Not known${bits}`];
}

// The file format where it was read, then the average bits per weight, as "GGUF 4.9-bit".
export const formatOf = model => [FORMATS[model.format], model.bits_per_weight && `${Number(model.bits_per_weight.toFixed(1))}-bit`].filter(Boolean).join(' ');
// The quantization's label, where one was read, stated or claimed.
export const quantText = model => model.quantization?.label ?? '';

// The license a model declares, by the name it is known under where the terms have been read.
export function licenseName(model) {
  if (!model.local) return model.license_terms.license === UNKNOWN_LICENSE ? model.license ?? '' : model.license_terms.license;
  const { license, declared } = model.license;
  return license === 'unknown' ? declared?.name ?? declared?.id ?? '' : license;
}

// Enough of a fingerprint to tell two copies apart at a glance: the start of the hash, or of the revision.
export const shortFingerprint = ({ kind, value }) => (kind === REVISION_KIND ? value.slice(0, value.lastIndexOf('@') + 11) : value.slice(0, 12));
export const fullFingerprint = ({ kind, value }) => `${kind}:${value}`;

// Whether a model is held in an engine's memory, as { tone, text }: for a network model, how many
// of the peers that serve it say so. Peers that do not say count as neither.
export function loadedOf(model) {
  if (model.local) {
    if (model.loaded === null) return { tone: '', text: '—' };
    return model.loaded ? { tone: 'warm', text: 'Warm' } : { tone: 'cold', text: 'Cold' };
  }
  const warm = model.offers.filter(offer => offer.loaded === true).length;
  if (warm) return { tone: 'warm', text: `${warm} of ${model.offers.length} warm` };
  return model.offers.some(offer => offer.loaded === false) ? { tone: 'cold', text: 'Cold' } : { tone: '', text: '—' };
}

export const LOADED_NOTES = {
  warm: 'In an engine\'s memory now: it answers without loading first',
  cold: 'Not in memory: the first answer waits while the engine loads it',
  '': 'Not known: its engine does not say',
};

// Whether a model is in memory, for its details: for a network model, what its providers say.
export function loadedFact(model) {
  const { tone, text } = loadedOf(model);
  if (model.local) return ['Loaded', tone ? `${text}. ${LOADED_NOTES[tone]}` : LOADED_NOTES[tone]];
  const alone = model.offers.length === 1;
  const warm = model.offers.filter(offer => offer.loaded === true).length;
  if (tone === 'warm') return ['Loaded', `${alone ? 'Its provider says it holds' : `${warm} of its ${model.offers.length} providers say they hold`} it in memory now: ${alone ? 'it answers' : 'those answer'} without loading first`];
  if (tone === 'cold') return ['Loaded', `${alone ? 'Its provider says it is' : 'None of its providers says it is'} in memory: the first answer waits while it loads`];
  return ['Loaded', `Not known: ${alone ? 'its provider does not say' : 'none of its providers says'}`];
}

// What is known of a network model's license: the id its providers name, and what its terms
// allow where this node has read them.
export function networkLicenseText(model) {
  if (!model.license) return 'Not known: none of its providers names a license';
  if (model.license_terms.license === UNKNOWN_LICENSE) return `Its providers name <code>${esc(model.license)}</code>, whose terms your node has not read`;
  return licenseFactText(model.license_terms);
}

// The name a model is shown by, for its details, with a source only someone stated marked as theirs.
export function nameFact(model) {
  const shown = modelName(model);
  const name = shown.publisher ? `${hubLink(shown.full)}` : esc(shown.full);
  return ['Model', `${name}${shown.stated ? ` <span class="muted">as ${statedBy(model)} stated it: nothing read from the weights confirms it</span>` : ''}`];
}

// The id its engine serves a model as, where the name shown is another: what the API is asked for, beside the model ID.
export function servedAsFact(model) {
  const id = modelName(model).served_as;
  return id ? [['Served as', `<span class="mono">${esc(id)}</span> <button class="chat-action" data-copy="${esc(id)}">Copy</button> <span class="muted">${model.local ? 'the id its engine lists it under' : 'the id its providers list it under'}: the API takes it, or the model ID</span>`]] : [];
}

export function verifiedCell(model) {
  if (model.verified) return '<span class="verified" title="Known by its exact weights" aria-label="Verified">✓</span>';
  return model.hashing
    ? '<span class="muted" title="Reading the file to work out its fingerprint">…</span>'
    : '<span class="muted" title="Nothing states which weights this is, so it goes by its name" aria-label="Not verified">—</span>';
}

// How a model is known for what it is, as rows for the details pane.
export function identityFacts(model) {
  const fingerprint = model.verified
    ? `<span class="mono" title="${esc(fullFingerprint(model.fingerprint))}">${esc(shortFingerprint(model.fingerprint))}…</span> <button class="chat-action" data-copy="${esc(fullFingerprint(model.fingerprint))}">Copy</button>`
    : model.hashing
      ? 'Being read from the file. Until then the model goes by its name.'
      : 'None: nothing states which weights this is, so it goes by its name.';
  return [
    ['Fingerprint', fingerprint],
    ...(model.manifest_digest ? [['Ollama manifest', `<span class="mono">${esc(model.manifest_digest)}</span>`]] : []),
    ['Model ID', `<span class="mono">${esc(model.model_id)}</span>`],
  ];
}

export const HUGGING_FACE = 'https://huggingface.co';
const MINUTE_MS = 60_000;
const HOUR_MS = 60 * MINUTE_MS;
const DAY_MS = 24 * HOUR_MS;
// Where a license was looked for, by the source the node gives.
const LICENSE_PLACES = {
  'model-file': 'the model file',
  ollama: 'Ollama',
  'local-card': 'its card on this device',
  'hugging-face': 'its page on Hugging Face',
  owner: 'you, in <code>licenses.json</code>',
};
const NOT_LOOKED_UP = {
  'lookup-off': 'license lookup is off',
  'not-hugging-face': 'it is not a Hugging Face model',
  'remote-engine': 'its engine runs on another machine',
};
// What came of looking for a license, in words, by its status.
const CHECK_WORDS = {
  stated: check => `Stated by ${LICENSE_PLACES[check.source]}${checkedOn(check)}`,
  'none-stated': check => `${capitalized(LICENSE_PLACES[check.source])} states no license${checkedOn(check)}`,
  failed: check => `Looking it up failed: ${esc(check.failure)}; trying again ${inTime(check.retry_at)}`,
  'looking-up': () => 'Being looked up on Hugging Face',
  'not-looked-up': check => `Not looked up: ${NOT_LOOKED_UP[check.reason]}`,
};
const BASE_VERDICTS = {
  agrees: 'Confirmed: the model it was made from declares the same terms',
  conflicting: 'Conflicting: the model it was made from declares a license that permits otherwise, so the stricter of the two applies',
  unconfirmed: 'Not confirmed: the model it was made from could not confirm this license',
};

export const capitalized = text => text[0].toUpperCase() + text.slice(1);
const checkedOn = ({ checked_at: at }) => (at ? ` (checked ${esc(new Date(at).toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: 'numeric' }))})` : '');
export const hubLink = id => `<a href="${HUGGING_FACE}/${esc(id)}" target="_blank" rel="noopener noreferrer">${esc(id)}</a>`;
const declaredName = license => (license.declared ? esc(license.declared.name ?? license.declared.id) : null);
const licenseText = license => (license.license === 'unknown'
  ? `Not known. ${declaredName(license) ? `It declares ${declaredName(license)}, and nobody has read those terms` : 'No license is declared'}`
  : esc(license.license));

// How long until `at`, as "in 15 minutes".
function inTime(at) {
  const wait = Math.max(0, Date.parse(at) - Date.now());
  const [unit, size] = wait >= DAY_MS ? ['day', DAY_MS] : wait >= HOUR_MS ? ['hour', HOUR_MS] : ['minute', MINUTE_MS];
  const count = Math.max(1, Math.round(wait / size));
  return `in ${count} ${unit}${count === 1 ? '' : 's'}`;
}

// A model a conversion was made from, with the license its own card declares and where that was read.
const baseFact = base => [
  'Base model',
  `${hubLink(base.model)}: ${base.declared ? `${licenseText(base)}. ` : ''}${CHECK_WORDS[base.provenance.status](base.provenance)}`,
];

// What is known of a local model's license, as rows for the details pane. When the card it
// came from names the models it was made from, what their cards declare is shown beside it;
// it is never taken for this model's own.
export function licenseFacts({ license, sellable, base_models: bases }) {
  const statedSource = license.stated_source ? [[
    'Stated source',
    `${hubLink(license.stated_source.model)}: ${license.stated_source.declared ? `${licenseText(license.stated_source)}. ` : ''}${CHECK_WORDS[license.stated_source.provenance.status](license.stated_source.provenance)}. Not taken as this model's license, since only your word ties these weights to that repository: if they are under its terms, state them in <code>licenses.json</code> in the data directory`,
  ]] : [];
  const source = /^https?:\/\//.test(license.source_url ?? '')
    ? `<a href="${esc(license.source_url)}" target="_blank" rel="noopener noreferrer">${esc(license.source_url)}</a>`
    : esc(license.source_url ?? 'None on record');
  const madeFrom = license.base_check
    ? [['Base model check', BASE_VERDICTS[license.base_check.verdict]], ...license.base_check.bases.map(baseFact)]
    : bases ? [['Made from', `${bases.map(hubLink).join(', ')}. Its license may differ from this model's`]] : [];
  return [
    ['License', licenseText(license)],
    ['Where checked', CHECK_WORDS[license.provenance.status](license.provenance)],
    ...madeFrom,
    ...statedSource,
    ['Sharing', PERMISSIONS[license.sharing]],
    ['Paid serving', `${PERMISSIONS[license.paid_serving]}${sellable ? '' : '. This model will not be sold'}`],
    ['Conditions', license.conditions.map(esc).join('<br>') || 'None on record'],
    ['Terms read from', source],
  ];
}

// What the owner is told about sharing a local model, beside the control that changes it.
export function sharingNote(model) {
  if (!model.shareable) {
    return `Its license (${esc(model.license.license)}) does not let you share this model with peers. If you hold other terms, state them in <code>licenses.json</code> in the data directory and start the node again.`;
  }
  if (model.share_requested && servesNothing(model)) return 'This model answered none of a chat, a completion or an embedding, so it is not offered to peers. Keep it private, or share it again from this list later to have it asked once more.';
  if (!model.share_requested) return model.shared ? 'Only the members of the groups you share it with in Settings, Groups, can use this model.' : 'Only you can use this model.';
  const { overridable } = shareState(model);
  if (overridable && !model.public_override) {
    const groups = model.shared ? 'only the members of the groups you share it with in Settings, Groups, can use it' : 'it reaches only your groups, and you share it with none of them yet (Settings, Groups)';
    return `Its license doesn’t clearly allow public sharing, so ${groups}. If you hold terms that allow it, state them in <code>licenses.json</code> in the data directory.`;
  }
  if (model.capabilities === null) return 'Asking the model for one token each way, to see what it can do before peers are offered it.';
  if (!getState().node.settings.public_network) return 'You are out of the public network, so this model reaches only the groups you share it with in Settings, Groups.';
  return model.shared_publicly && overridable
    ? 'Peers on the public network can use this model on your word alone: its license doesn’t clearly allow that, and you are responsible for having the right to share it.'
    : 'Peers can use this model.';
}

// The owner's choice to offer a model publicly although its license doesn't clearly allow that
// (`public_override`): offered only where the license neither allows nor forbids it, and never ticked for them.
export function publicOverrideControl(model) {
  if (!model.local || !shareState(model).overridable) return '';
  return `<label class="choice"><input type="checkbox" data-public-override="${esc(model.name)}"${model.public_override ? ' checked' : ''}><span class="choice-main"><strong>Offer it on the public network anyway</strong><span>Its license doesn’t clearly allow sharing it with strangers. Turn this on only if you know you have the right to: you are responsible for it, not µSwarm.</span></span></label>`;
}

// Per-model BitTorrent & P2P file seeding toggle (`unseeded_models` opt-out list).
export function torrentSeedingControl(model) {
  if (!model?.local || !model.shareable) return '';
  if (!model.seeded_only && !model.can_seed_files) return '';
  const enabled = !model.seeding_disabled;
  const globalOff = !getState().node.settings.share_model_files || (model.seeded_only && !getState().node.settings.seed_models_dir);
  let detail;
  if (!enabled) {
    detail = 'Torrent & P2P file seeding is paused for this model. Other models keep seeding.';
  } else if (globalOff) {
    detail = 'Enabled for this model, but file seeding is off globally in Settings → Sharing.';
  } else if (model.bt_seed?.active) {
    const speed = model.bt_seed.upload_bps ? ` · ${fmtSize(model.bt_seed.upload_bps)}/s` : '';
    detail = `Actively seeding via BitTorrent (${plural(model.bt_seed.peers, 'peer')}${speed}) and P2P.`;
  } else if (model.seeding_publicly) {
    detail = 'Seeding verified weights to peers over BitTorrent and iroh QUIC.';
  } else if (model.seeding) {
    detail = 'Seeding verified weights to your private swarms.';
  } else {
    detail = 'Enabled for this model. Seeds verified weights over BitTorrent & P2P when permitted by license.';
  }
  return `<label class="choice"><input type="checkbox" data-toggle-seed="${esc(model.name)}"${enabled ? ' checked' : ''}><span class="choice-main"><strong>Seed model files (BitTorrent &amp; P2P)</strong><span>${esc(detail)}</span></span></label>`;
}

export async function setModelSeeding(control, model, enable) {
  if (!model) return;
  const keys = new Set([model.name, model.repository, model.converted_from].filter(Boolean).map(v => String(v).toLowerCase()));
  const others = (getState().node.settings.unseeded_models ?? []).filter(v => !keys.has(String(v).toLowerCase()));
  const next = enable ? others : [...others, model.name];
  await saveSharing(control, { unseeded_models: next });
}

const MB_BYTES = 1024 * 1024;
function mbpsInputVal(bps) {
  if (!bps || bps <= 0) return '';
  const mb = bps / MB_BYTES;
  return mb >= 10 ? String(Math.round(mb * 10) / 10) : String(Math.round(mb * 100) / 100);
}
export function parseMbpsToBps(raw) {
  const s = String(raw ?? '').trim();
  if (!s) return null;
  const n = Number(s);
  if (!Number.isFinite(n) || n < 0) return Number.NaN;
  if (n === 0) return null;
  return Math.max(1, Math.round(n * MB_BYTES));
}
export function fmtCapTag(dlBps, ulBps) {
  const parts = [];
  if (dlBps) parts.push(`↓${mbpsInputVal(dlBps)} MB/s`);
  if (ulBps) parts.push(`↑${mbpsInputVal(ulBps)} MB/s`);
  return parts.join(' · ');
}
export function torrentLimitControl(model) {
  if (!model?.local || !model.shareable) return '';
  if (!model.seeded_only && !model.can_seed_files) return '';
  const lim = model.torrent_limit ?? { download_bps: null, upload_bps: null };
  const hasCap = Boolean(lim.download_bps || lim.upload_bps);
  return `<div class="strip" style="flex-wrap:wrap;gap:8px">
    <span class="muted">Torrent speed caps (MB/s):</span>
    <label class="field"><span>↓ Max DL</span><input id="torrent-dl-limit" type="number" step="0.1" min="0" style="width:88px" placeholder="Unlimited" value="${esc(mbpsInputVal(lim.download_bps))}"></label>
    <label class="field"><span>↑ Max UL</span><input id="torrent-ul-limit" type="number" step="0.1" min="0" style="width:88px" placeholder="Unlimited" value="${esc(mbpsInputVal(lim.upload_bps))}"></label>
    <button type="button" class="btn btn-sm" data-set-torrent-limit="${esc(model.name)}">Save caps</button>
    ${hasCap ? `<button type="button" class="btn btn-sm" data-clear-torrent-limit="${esc(model.name)}">Unlimited</button>` : ''}
  </div>`;
}
export async function saveTorrentLimit(control, target, { download_bps = null, upload_bps = null } = {}) {
  const model = typeof target === 'string'
    ? (allModels().find(m => m.local && (m.name === target || m.repository === target || m.converted_from === target)) ?? { name: target })
    : target;
  if (!model?.name) return;
  const aliasSet = new Set([model.name, model.repository, model.converted_from].filter(Boolean).map(v => String(v).toLowerCase()));
  const next = {};
  for (const [k, v] of Object.entries(getState().node.settings.torrent_limits ?? {})) {
    if (!aliasSet.has(String(k).toLowerCase())) next[k] = v;
  }
  const entry: { download_bps?: number; upload_bps?: number } = {};
  if (download_bps && download_bps > 0) entry.download_bps = Math.round(download_bps);
  if (upload_bps && upload_bps > 0) entry.upload_bps = Math.round(upload_bps);
  if (Object.keys(entry).length) next[model.name] = entry;
  await saveSharing(control, { torrent_limits: next });
}
export function promptTorrentLimits(_control, key, curDlBps = null, curUlBps = null) {
  openModal(`
    <h2>Torrent speed limits</h2>
    <p class="muted" style="margin:0 0 12px">Set per-torrent bandwidth caps for <code>${esc(key)}</code>. Leave a field blank or <code>0</code> for unlimited speed.</p>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:14px">
      <label class="field"><span>↓ Max download (MB/s)</span><input id="m-tor-dl" type="number" step="0.1" min="0" placeholder="Unlimited" value="${esc(mbpsInputVal(curDlBps))}"></label>
      <label class="field"><span>↑ Max upload (MB/s)</span><input id="m-tor-ul" type="number" step="0.1" min="0" placeholder="Unlimited" value="${esc(mbpsInputVal(curUlBps))}"></label>
    </div>
    <p id="m-tor-err" class="state" data-tone="err" hidden style="margin:0 0 10px"></p>
    <div class="modal-actions" style="display:flex;gap:8px;justify-content:flex-end">
      <button type="button" class="btn" id="m-tor-cancel">Cancel</button>
      <button type="button" class="btn" id="m-tor-clear">Unlimited</button>
      <button type="button" class="btn btn-primary" id="m-tor-save">Save caps</button>
    </div>
  `, true);
  $('m-tor-dl')?.focus();
  $('m-tor-cancel')?.addEventListener('click', () => closeModal());
  $('m-tor-clear')?.addEventListener('click', async () => {
    await saveTorrentLimit($('m-tor-clear'), key, { download_bps: null, upload_bps: null });
    closeModal();
  });
  $('m-tor-save')?.addEventListener('click', async () => {
    const dlBps = parseMbpsToBps(($('m-tor-dl') as HTMLInputElement)?.value);
    const ulBps = parseMbpsToBps(($('m-tor-ul') as HTMLInputElement)?.value);
    if (Number.isNaN(dlBps) || Number.isNaN(ulBps)) {
      const err = $('m-tor-err');
      if (err) { err.textContent = 'Enter a non-negative number in MB/s (or leave blank for Unlimited).'; err.hidden = false; }
      return;
    }
    await saveTorrentLimit($('m-tor-save'), key, { download_bps: dlBps, upload_bps: ulBps });
    closeModal();
  });
}

// Tells the owner of a copy few peers hold that many hold another one of the same name. Nothing is fetched for them.
export function copyNote({ better_supported: copy }) {
  if (!copy) return '';
  const where = copy.fetch
    ? `It is the Hugging Face repository <code>${esc(copy.fetch.repo)}</code> at revision <code>${esc(copy.fetch.revision)}</code>.`
    : `Peers call it <code>${esc(copy.name)}</code>, and a file you fetch is that copy if its fingerprint is <code>${esc(fullFingerprint(copy.fingerprint))}</code>.`;
  const basis = copy.basis === 'count' ? ' None of them has served you yet, so this is only what the peers you are connected to say.' : '';
  return `<div class="strip" id="copy-note"><span>${plural(copy.peers, 'peer')} serve${copy.peers === 1 ? 's' : ''} a different copy with the same name. ${where} Peers that hold the same copy can stand in for each other.${basis}</span></div>`;
}
