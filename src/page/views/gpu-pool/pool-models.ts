// The GPU Pool: its tabs, its list of models and the models on this machine that can join it.
import { esc } from '../../shared/ui/escape-html.ts';
import { fmtSize, peerName } from '../../lib/format.ts';
import { fetchLocalModels } from '../../store/actions/models.ts';
import { getState } from '../../store/store.ts';
import { POOL_PANE_KEY, GROUPS_PANE_KEY } from '../../store/storage.ts';
import { wirePaneSplitter } from '../../components/splitter.ts';
import { wireTablistKeys } from '../../components/tabs.ts';
import { $, part } from '../../components/dom.ts';

export const ENGINE_STATES = { stopped: ['', 'Stopped'], waiting: ['kept', 'Waiting for GPUs'], starting: ['kept', 'Starting'], running: ['ok', 'Running'], failed: ['err', 'Failed'] };
export const MEBIBYTE = 1024 * 1024;
export const machineName = peerId => peerName({ peer_id: peerId, nickname: getState().node.peers.find(peer => peer.peer_id === peerId)?.nickname ?? '' });
export const savingCluster = new Set();
// TODO(framework): the GPU Pool keeps its tab, the models found on this machine and what is being
// saved in this module rather than in the store; they become component state.
let poolTab = 'general';
let localModelsCache = { snapshots: [], ggufs: [] };
let loadingLocalModels = false;

export const poolPaneControl = wirePaneSplitter('pool-splitter', 'pool-pane', 'pool-pane-toggle', POOL_PANE_KEY);
export const groupsPaneControl = wirePaneSplitter('swarms-splitter', 'swarms-pane', 'swarms-pane-toggle', GROUPS_PANE_KEY);

function showPoolTab(tab) {
  poolTab = ['general', 'details', 'memory', 'advanced', 'logger'].includes(tab) ? tab : 'general';
  for (const btn of $('pool-tabs').querySelectorAll<HTMLElement>('[data-pool-tab]')) {
    const active = btn.dataset.poolTab === poolTab;
    btn.setAttribute('aria-selected', String(active));
    btn.tabIndex = active ? 0 : -1;
  }
  $('pool-general-panel').hidden = poolTab !== 'general';
  $('pool-detail-panel').hidden = poolTab !== 'details';
  $('pool-memory-panel').hidden = poolTab !== 'memory';
  $('pool-advanced-panel').hidden = poolTab !== 'advanced';
  $('pool-logger-panel').hidden = poolTab !== 'logger';
}

export const SHARD_ONLY_POOL_PRESETS = [
  { repo: 'mistralai/NemoChonk-Flash-422B-A24B-Preview', label: 'mistralai/NemoChonk-Flash-422B-A24B-Preview · 52L MXFP4 (~241 GB)', gb: 241, layers: 52 },
  { repo: 'mistralai/NemoChonk-Nano-95B-A7B-Preview', label: 'mistralai/NemoChonk-Nano-95B-A7B-Preview · 40L MXFP4 (~59 GB)', gb: 59, layers: 40 },
  { repo: 'Qwen/Qwen3.8-Flash-Next-FP8', label: 'Qwen/Qwen3.8-Flash-Next-FP8 · 48L (~173 GB)', gb: 173, layers: 48 },
  { repo: 'Qwen/Qwen4-35B-A3B-FP8', label: 'Qwen/Qwen4-35B-A3B-FP8 · 40L (~56 GB)', gb: 56, layers: 40 },
  { repo: 'Qwen/Qwen3-32B', label: 'Qwen/Qwen3-32B · 64L (~62 GB)', gb: 62, layers: 64 },
  { repo: 'Qwen/Qwen3-235B-A22B', label: 'Qwen/Qwen3-235B-A22B · MoE (~120 GB)', gb: 120, layers: 94 },
  { repo: 'moonshotai/Kimi-K2.5', label: 'moonshotai/Kimi-K2.5 · 1T INT4 (~620 GB)', gb: 620, layers: 61 },
  { repo: 'moonshotai/Kimi-K2-Instruct', label: 'moonshotai/Kimi-K2-Instruct · 1T FP8 (~980 GB)', gb: 980, layers: 61 },
  { repo: 'deepseek-ai/DeepSeek-V3', label: 'deepseek-ai/DeepSeek-V3 · 671B (~680 GB)', gb: 680, layers: 61 },
  { repo: 'Qwen/Qwen3-0.6B', label: 'Qwen/Qwen3-0.6B · 28L (~2 GB smoke test)', gb: 2, layers: 28 },
];
export function estimateModelGb(repo, pipeline) {
  if (pipeline?.waiting?.needed_gb && (pipeline.waiting.model === repo || getState().node?.settings?.pipeline_model_dir === repo)) {
    return Number(pipeline.waiting.needed_gb);
  }
  const snap = (localModelsCache.snapshots ?? []).find(s => s.path === repo);
  if (snap?.size_bytes) return Math.max(1, Math.ceil(snap.size_bytes / (1024 ** 3)));
  const preset = SHARD_ONLY_POOL_PRESETS.find(p => p.repo.toLowerCase() === String(repo).toLowerCase());
  if (preset?.gb) return preset.gb;
  const m = String(repo).match(/(\d+(?:\.\d+)?)\s*B\b/i);
  if (m) {
    const b = parseFloat(m[1]);
    const isSmallQuant = /4bit|int4|q4|awq|gptq|fp4/i.test(repo);
    const is8bit = /fp8|8bit|int8|q8/i.test(repo);
    return Math.max(2, Math.round(b * (isSmallQuant ? 0.65 : is8bit ? 1.15 : 2.0)));
  }
  return 0;
}
export function poolModelDisplayName(repo) {
  if (!repo) return 'Unnamed model';
  if (/^[\w.-]+\/[\w.-]+$/.test(repo)) return repo;
  const snap = (localModelsCache.snapshots ?? []).find(s => s.path === repo);
  if (snap?.label) return snap.label;
  const parts = String(repo).split(/[\\/]/).filter(Boolean);
  return parts.length > 2 ? parts.slice(-2).join('/') : repo;
}
export function swarmDisplayName(swarmId) {
  if (!swarmId || swarmId === 'auto') return 'Public Swarm';
  if (swarmId === 'public') return 'Public Swarm';
  if (swarmId === 'private') return 'My Devices';
  const grp = (getState().node?.groups ?? []).find(g => g.group_id === swarmId);
  return grp ? grp.name : 'Private Swarm';
}

// Strips precision/format suffixes only — never strips base/instruct/chat so distinct variants don't collide.
const MODEL_QUANT_SUFFIX_RE = /(?:[-_.]?(?:fp8|fp4|int8|int4|bf16|fp16|q[2-8](?:_[k0-9a-z]+)?|awq|gptq|gguf|iq[0-9a-z_-]+))+$/i;

// Normalizes a Hugging Face repo or engine model id so "Qwen/Qwen3.8-Flash-Next-FP8" matches "Qwen3.8-Flash-Next".
export function normalizePoolModelKey(name: string): string {
  const leaf = String(name || '').trim().split('/').pop() || '';
  return leaf.replace(MODEL_QUANT_SUFFIX_RE, '').toLowerCase().replace(/[^a-z0-9]+/g, '');
}

export interface LivePoolModelMatch {
  modelId: string;
  name: string;
  source: string;
  tps: number | null;
  peers: number;
  repository: string | null;
  convertedFrom: string | null;
}

// Whole models already ready to chat on peers or local non-pool engines.
export function listLiveNonPoolModels(node = getState().node): LivePoolModelMatch[] {
  const out: LivePoolModelMatch[] = [];
  const seen = new Set<string>();
  const pipeUrl = node?.pipeline?.url || '';
  for (const engine of (node?.engines ?? [])) {
    if (pipeUrl && engine.url === pipeUrl) continue;
    for (const m of (engine.models ?? [])) {
      if (!m?.name || seen.has(m.model_id)) continue;
      seen.add(m.model_id);
      out.push({
        modelId: m.model_id,
        name: m.name,
        source: 'this device',
        tps: null,
        peers: 1,
        repository: m.facts?.repository ?? m.repository ?? null,
        convertedFrom: m.facts?.converted_from ?? m.converted_from ?? null,
      });
    }
  }
  for (const m of (node?.network_models ?? [])) {
    if (!m?.name || seen.has(m.model_id)) continue;
    seen.add(m.model_id);
    const offers = Array.isArray(m.offers) ? [...m.offers] : [];
    offers.sort((a, b) => (Number(b?.tokens_per_second) || 0) - (Number(a?.tokens_per_second) || 0));
    const best = offers[0];
    const source = best?.nickname
      ? (m.peers > 1 ? `${best.nickname} and ${m.peers - 1} more` : best.nickname)
      : (m.peers > 1 ? `${m.peers} peers` : 'a peer');
    const tps = best?.tokens_per_second > 0 ? Math.round(best.tokens_per_second) : null;
    out.push({
      modelId: m.model_id,
      name: m.name,
      source,
      tps,
      peers: m.peers || offers.length || 1,
      repository: m.repository ?? null,
      convertedFrom: m.converted_from ?? null,
    });
  }
  return out;
}

// Matches a GPU Pool repo to an already-live whole model: provenance (converted_from / repository) first,
// then exact name, then precision-stripped model family key.
export function findLivePoolMatch(repo: string, node = getState().node): LivePoolModelMatch | null {
  const raw = String(repo || '').trim().toLowerCase();
  const key = normalizePoolModelKey(repo);
  if (!raw && !key) return null;
  const live = listLiveNonPoolModels(node);
  return live.find(m => m.convertedFrom?.toLowerCase() === raw || m.repository?.toLowerCase() === raw)
    ?? live.find(m => m.name.toLowerCase() === raw)
    ?? live.find(m => key.length >= 4 && (
      normalizePoolModelKey(m.convertedFrom || '') === key
      || normalizePoolModelKey(m.repository || '') === key
      || normalizePoolModelKey(m.name) === key
    ))
    ?? null;
}

// Finds a Hugging Face repo suitable for GPU Pool splitting from a Library model row (for escalation).
export function splitRepoForModel(model: any): { repo: string; gb: number } | null {
  if (!model || model.listing) return null;
  const direct = model.converted_from || model.repository;
  if (typeof direct === 'string' && /^[\w.-]+\/[\w.-]+$/.test(direct.trim()) && model.format !== 'gguf') {
    const repo = direct.trim();
    return { repo, gb: estimateModelGb(repo, null) };
  }
  const key = normalizePoolModelKey(model.name || '');
  if (key.length >= 4) {
    const preset = SHARD_ONLY_POOL_PRESETS.find(p => normalizePoolModelKey(p.repo) === key);
    if (preset) return { repo: preset.repo, gb: preset.gb };
  }
  return null;
}

function shortFolderLabel(value, emptyLabel) {
  if (!value) return emptyLabel;
  if (/^[\w.-]+\/[\w.-]+$/.test(value)) return `Auto-sharded: ${value}`;
  const snap = (localModelsCache.snapshots ?? []).find(s => s.path === value);
  if (snap) return formatLocalModelOption(snap);
  const gguf = (localModelsCache.ggufs ?? []).find(g => g.path === value);
  if (gguf) return formatLocalModelOption(gguf);
  const parts = value.split(/[\\/]/).filter(Boolean);
  return parts.length > 2 ? `…/${parts.slice(-2).join('/')}` : value;
}

export function setFolderPill(pillId, value, emptyLabel) {
  const pill = $(pillId);
  if (!pill) return;
  pill.textContent = shortFolderLabel(value, emptyLabel);
  pill.dataset.tip = value || emptyLabel;
  pill.dataset.empty = value ? 'false' : 'true';
}

function formatLocalModelOption(item) {
  const parts = [item.label];
  if (item.layers) parts.push(`${item.layers}L`);
  if (item.size_bytes) parts.push(fmtSize(item.size_bytes));
  return parts.join(' · ');
}

export function renderLocalModelSelects() {
  if (!getState().node) return;
  const settings = getState().node.settings;
  const snaps = localModelsCache.snapshots ?? [];
  const ggufs = localModelsCache.ggufs ?? [];

  const fillSelect = (selectId, items, currentValue, emptyLabel, noneLabel) => {
    const el = $<HTMLSelectElement>(selectId);
    if (!el) return;
    const opts = [`<option value="">${esc(items.length ? noneLabel : emptyLabel)}</option>`];
    const hasCurrent = currentValue && items.some(item => item.path === currentValue);
    if (currentValue && !hasCurrent) {
      const short = currentValue.split(/[\\/]/).filter(Boolean).slice(-2).join('/') || currentValue;
      opts.push(`<option value="${esc(currentValue)}">Custom: ${esc(short)}</option>`);
    }
    for (const item of items) {
      opts.push(`<option value="${esc(item.path)}">${esc(formatLocalModelOption(item))}</option>`);
    }
    part(selectId).html = opts.join('');
    el.value = currentValue || '';
  };

  const poolSel = $('c-pipeline_model_select');
  if (poolSel) {
    const opts = ['<option value="">Choose a preset or local model…</option>'];
    if (snaps.length) {
      opts.push(`<optgroup label="On this machine">${snaps.map(item => `<option value="${esc(item.path)}">${esc(formatLocalModelOption(item))}</option>`).join('')}</optgroup>`);
    }
    opts.push(`<optgroup label="Large models — each GPU downloads only its own layers">${SHARD_ONLY_POOL_PRESETS.map(p => `<option value="${esc(p.repo)}">${esc(p.label)}</option>`).join('')}</optgroup>`);
    part('c-pipeline_model_select').html = opts.join('');
  }
  const DRAFT_PRESETS = [
    { repo: 'Qwen/Qwen3-0.6B', label: 'Qwen/Qwen3-0.6B · for Qwen3 models (~350 MB 4-bit)' },
    { repo: 'Qwen/Qwen2.5-0.5B-Instruct', label: 'Qwen/Qwen2.5-0.5B-Instruct · for Qwen2.5 models' },
    { repo: 'meta-llama/Llama-3.2-1B-Instruct', label: 'meta-llama/Llama-3.2-1B-Instruct · for Llama 3.1/3.3' },
    { repo: 'google/gemma-3-1b-it', label: 'google/gemma-3-1b-it · for Gemma 3 models' },
  ];
  const draftSel = $<HTMLSelectElement>('c-pipeline_draft_select');
  if (draftSel) {
    const cur = settings.pipeline_draft_dir || '';
    const draftSnaps = [...snaps].sort((a, b) => (a.size_bytes - b.size_bytes) || a.label.localeCompare(b.label));
    const opts = ['<option value="">Auto (EAGLE-3 / Native MTP / Auto-Draft)</option>'];
    const inSnaps = cur && draftSnaps.some(s => s.path === cur);
    const inPresets = cur && DRAFT_PRESETS.some(p => p.repo === cur);
    if (cur && !inSnaps && !inPresets) {
      const short = /^[\w.-]+\/[\w.-]+$/.test(cur) ? `Auto-download: ${cur}` : `Custom: ${cur.split(/[\\/]/).filter(Boolean).slice(-2).join('/') || cur}`;
      opts.push(`<option value="${esc(cur)}">${esc(short)}</option>`);
    }
    if (draftSnaps.length) {
      opts.push(`<optgroup label="On this machine">${draftSnaps.map(item => `<option value="${esc(item.path)}">${esc(formatLocalModelOption(item))}</option>`).join('')}</optgroup>`);
    }
    opts.push(`<optgroup label="Tiny draft models (auto-downloaded on demand)">${DRAFT_PRESETS.map(p => `<option value="${esc(p.repo)}">${esc(p.label)}</option>`).join('')}</optgroup>`);
    part('c-pipeline_draft_select').html = opts.join('');
    draftSel.value = cur;
  }
  fillSelect('c-cluster_model_select', ggufs, settings.cluster_model || '', 'No .gguf files detected — click Choose file…', 'Choose a local .gguf model…');
}

export async function refreshLocalModels() {
  if (loadingLocalModels) return;
  loadingLocalModels = true;
  try {
    const found = await fetchLocalModels();
    localModelsCache = {
      snapshots: Array.isArray(found?.snapshots) ? found.snapshots : [],
      ggufs: Array.isArray(found?.ggufs) ? found.ggufs : [],
    };
    renderLocalModelSelects();
  } catch {
    // Non-fatal: the Choose folder / file buttons still work directly.
  } finally {
    loadingLocalModels = false;
  }
}

// Wires this view's controls; app.ts calls it once, in page order.
export function mountPoolModels() {
  $('pool-tabs').addEventListener('click', e => {
    const btn = (e.target as HTMLElement).closest<HTMLElement>('[data-pool-tab]');
    if (btn) { showPoolTab(btn.dataset.poolTab); poolPaneControl.expand(); }
  });
  wireTablistKeys($('pool-tabs'), btn => { showPoolTab(btn.dataset.poolTab); poolPaneControl.expand(); });
}
