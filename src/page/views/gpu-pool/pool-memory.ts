// GPU Pool › Memory & privacy: the network the selected model runs on, how much memory this
// device gives, how private prompts stay, and what this GPU lends.
import { esc } from '../../shared/ui/escape-html.ts';
import { button } from '../../components/button.ts';
import { $, into, part } from '../../components/dom.ts';
import { machineName, savingCluster } from './pool-models.ts';
import type { PoolSnapshot } from './pool-snapshot.ts';

export function renderPoolMemory(view: PoolSnapshot) {
  const {
    settings, pipeline, validSwarms, swarmOptsHtml, lendMode, selectedSwarm, capGb, sysGb,
    publicSwarmEnforced, desiredAllCloud, desiredShielded, desiredShieldTier,
  } = view;
  const swarmSel = $<HTMLSelectElement>('c-pipeline_swarm');
  if (swarmSel) {
    part('c-pipeline_swarm').html = swarmOptsHtml;
    if (!savingCluster.has('pipeline_swarm')) {
      swarmSel.value = validSwarms.includes(selectedSwarm) ? selectedSwarm : 'auto';
    }
  }

  if (!pipeline) return;
  for (const key of ['pipeline_shielded', 'pipeline_all_cloud', 'pipeline_symmetric_access', 'pipeline_ram_offload']) {
    if (!savingCluster.has(key) && $(`c-${key}`)) {
      // RAM offload is on unless its owner turned it off.
      $<HTMLInputElement>(`c-${key}`).checked = key === 'pipeline_shielded'
        ? desiredShielded
        : key === 'pipeline_all_cloud'
          ? desiredAllCloud
          : key === 'pipeline_ram_offload'
            ? settings.pipeline_ram_offload !== false
            : Boolean(settings[key]);
    }
  }
  if ($('c-pipeline_shielded')) $<HTMLInputElement>('c-pipeline_shielded').disabled = publicSwarmEnforced && !desiredAllCloud;
  if ($('c-pipeline_all_cloud')) $<HTMLInputElement>('c-pipeline_all_cloud').disabled = false;
  const privSelect = $<HTMLSelectElement>('pool-privacy-select');
  if (privSelect && !savingCluster.has('pipeline_shielded') && !savingCluster.has('pipeline_all_cloud') && !savingCluster.has('pipeline_privacy_shield')) {
    const privVal = desiredAllCloud ? 'all_cloud' : desiredShielded ? desiredShieldTier : 'off';
    privSelect.value = privVal;
    privSelect.dataset.mode = (privVal === 'off' || privVal === 'all_cloud') ? 'off' : 'shield';
    const offOpt = privSelect.querySelector<HTMLOptionElement>('option[value="off"]');
    if (offOpt) offOpt.disabled = publicSwarmEnforced;
    const cloudOpt = privSelect.querySelector<HTMLOptionElement>('option[value="all_cloud"]');
    if (cloudOpt) cloudOpt.disabled = false;
  }
  const shieldedNote = $('pool-shielded-note');
  if (shieldedNote) {
    shieldedNote.textContent = desiredAllCloud
      ? (publicSwarmEnforced
        ? 'All Cloud is ON — 100% of layers run on remote Public Swarm GPUs (0 local RAM/VRAM, 0 local downloads; full prompts and replies are processed on remote GPUs).'
        : 'All Cloud is ON — 100% of layers run on your paired remote GPUs (0 local layers, 0 local RAM/VRAM, 0 local downloads; full prompts and replies are processed remotely).')
      : publicSwarmEnforced
        ? 'Opening and closing layers run locally by default on Public Swarm so helpers receive intermediate hidden-state activations rather than raw text (best-effort defense, not cryptographic encryption). Switch to All Cloud (0 local) to run 100% on remote GPUs.'
        : desiredShielded
          ? 'Opening and closing layers run locally so remote helpers only receive intermediate hidden-state activations rather than raw prompt or reply text (best-effort defense, not cryptographic encryption).'
          : 'Shield is OFF — only allowed for your own paired GPUs; remote helpers receive later activations and output tokens. Choose Standard, Enhanced, or Maximum to keep opening and closing layers local.';
  }
  for (const key of ['pipeline_privacy_shield']) {
    if (!savingCluster.has(key) && document.activeElement !== $(`c-${key}`)) $<HTMLSelectElement | HTMLInputElement>(`c-${key}`).value = settings[key] ?? 'standard';
  }
  const shardCapInput = $<HTMLInputElement>('c-pipeline_max_shard_cache_gb');
  if (shardCapInput && !savingCluster.has('pipeline_max_shard_cache_gb') && document.activeElement !== shardCapInput) {
    shardCapInput.value = String(settings.pipeline_max_shard_cache_gb ?? 50);
  }
  const memInput = $<HTMLInputElement>('c-pipeline_max_vram_gb');
  if (memInput && !savingCluster.has('pipeline_max_vram_gb') && document.activeElement !== memInput) {
    memInput.value = capGb > 0 ? String(capGb) : '';
  }
  const presetsEl = $('pool-mem-presets');
  if (presetsEl) {
    const autoLabel = pipeline.unified_memory && sysGb > 0 ? `Auto (${Math.floor(sysGb * 0.75)} GB)` : 'Auto';
    const candidates = pipeline.unified_memory && sysGb > 0
      ? [...new Set([Math.max(4, Math.floor(sysGb * 0.25)), Math.max(8, Math.floor(sysGb * 0.5)), Math.max(12, Math.floor(sysGb * 0.75))].filter(g => g < sysGb))]
      : [8, 16, 24];
    const buttons = [
      button({ tip: 'Let the pool decide how much memory to use', label: autoLabel, kind: 'bare', pressed: capGb === 0, data: { memCap: 0 } }),
      ...candidates.map(gb => button({ tip: `Use at most ${gb} GB of memory`, label: `${gb} GB`, kind: 'bare', pressed: capGb === gb, data: { memCap: gb } })),
    ];
    part('pool-mem-presets').html = buttons.join('');
  }
  const memHint = $('pool-mem-cap-hint');
  if (memHint) {
    memHint.textContent = pipeline.unified_memory && sysGb > 0
      ? `${sysGb} GB unified memory — caps RAM used for both running & lending layers`
      : '0 / blank = Auto (full GPU VRAM). Limits memory used for running & lending layers.';
  }
  into($('pool-lending-summary')).html = pipeline.helping.length
    ? `<strong>Currently lending:</strong> ${esc(pipeline.helping.map(h => `layers ${h.start_layer ?? '?'}–${h.end_layer ?? '?'} of ${h.model ?? 'model'} for ${machineName(h.peer_id)}`).join('; '))}`
    : lendMode === 'public'
      ? 'Advertising this GPU to the Public Swarm (max 1 public session; prompts never leave the requester).'
      : lendMode === 'private'
        ? 'Ready to serve middle layers for your paired devices and Friends swarms.'
        : 'Off — use the Lend GPU menu in the toolbar to contribute this GPU.';
}
