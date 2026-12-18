// GPU Pool › Memory & privacy: the network the selected model runs on, how much memory this
// device gives, how private prompts stay, and what this GPU lends.
import { esc } from '../../shared/ui/escape-html.ts';
import { button } from '../../components/button.ts';
import { checkboxChoice } from '../../components/switch.ts';
import { $, into, part } from '../../components/dom.ts';
import { machineName, savingCluster } from './pool-models.ts';
import type { PoolSnapshot } from './pool-snapshot.ts';

export function renderPoolMemory(view: PoolSnapshot) {
  const {
    settings, pipeline, validSwarms, swarmOptsHtml, lendMode, selectedSwarm, capGb, sysGb,
    publicSwarmEnforced, desiredAllCloud, desiredShielded,
  } = view;
  const swarmSel = $<HTMLSelectElement>('c-pipeline_swarm');
  if (swarmSel) {
    part('c-pipeline_swarm').html = swarmOptsHtml;
    if (!savingCluster.has('pipeline_swarm')) {
      swarmSel.value = validSwarms.includes(selectedSwarm) ? selectedSwarm : 'auto';
    }
  }

  if (!pipeline) return;
  const gpusGroup = $('pool-gpus-group');
  const envGpus = Array.isArray(pipeline.env?.gpus) ? pipeline.env.gpus : [];
  if (gpusGroup) {
    const showMultiGpu = envGpus.length > 1;
    gpusGroup.hidden = !showMultiGpu;
    if (showMultiGpu && !savingCluster.has('pipeline_gpu_devices')) {
      const rawDevices = String(settings.pipeline_gpu_devices || '').trim();
      const selectedSet = rawDevices
        ? new Set(rawDevices.split(',').map(s => Number.parseInt(s.trim(), 10)).filter(n => Number.isFinite(n) && n >= 0))
        : null;
      part('pool-gpus-select').html = envGpus.map(g => {
        const totalGb = Math.round((Number(g.vram_mb) || 0) / 1024);
        const freeGb = typeof g.free_vram_mb === 'number' ? Math.round(g.free_vram_mb / 1024) : null;
        const desc = freeGb !== null ? `${totalGb} GB VRAM (${freeGb} GB free)` : `${totalGb} GB VRAM`;
        return checkboxChoice({
          label: `GPU ${g.index} · ${g.name}`,
          description: desc,
          tip: `Use and lend GPU ${g.index} (${g.name}) in GPU Pool`,
          checked: !selectedSet || selectedSet.has(Number(g.index)),
          data: { poolGpuIndex: String(g.index) },
        });
      }).join('');
      const hint = $('pool-gpus-select-hint');
      if (hint) {
        hint.textContent = 'Only checked GPUs are visible to GPU Pool workers. Unchecked GPUs stay completely free for gaming or other apps.';
      }
    }
  }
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
  if (privSelect && !savingCluster.has('pipeline_shielded') && !savingCluster.has('pipeline_all_cloud')) {
    const privVal = desiredAllCloud ? 'all_cloud' : desiredShielded ? 'standard' : 'off';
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
        ? 'All Cloud is ON — 100% of layers run on remote Public Swarm GPUs (0 local RAM/VRAM, 0 local downloads; full prompts and replies are sent directly to remote GPUs).'
        : 'All Cloud is ON — 100% of layers run on your paired remote GPUs (0 local layers, 0 local RAM/VRAM, 0 local downloads; full prompts and replies are sent directly to remote GPUs).')
      : publicSwarmEnforced
        ? 'Split processing (Head + Tail) runs opening and closing layers locally so helpers do not receive plaintext directly, but a motivated helper can still reconstruct most or all of the chat from activations. Use trusted helpers or a local model for sensitive chats.'
        : desiredShielded
          ? 'Split processing (Head + Tail) keeps opening and closing layers local so helpers receive activations rather than plaintext directly; helpers can still reconstruct text from activations, so use trusted devices for sensitive chats.'
          : 'One-sided split (paired devices only) — remote helpers run the closing layers and receive output tokens directly.';
  }
  const shardCapInput = $<HTMLInputElement>('c-pipeline_max_shard_cache_gb');
  if (shardCapInput && !savingCluster.has('pipeline_max_shard_cache_gb') && document.activeElement !== shardCapInput) {
    shardCapInput.value = String(settings.pipeline_max_shard_cache_gb ?? 50);
  }
  const selectedGpus = (() => {
    if (envGpus.length <= 1) return envGpus;
    const rawDevices = String(settings.pipeline_gpu_devices || '').trim();
    if (!rawDevices) return envGpus;
    const want = new Set(rawDevices.split(',').map(s => Number.parseInt(s.trim(), 10)).filter(n => Number.isFinite(n) && n >= 0));
    if (!want.size) return envGpus;
    const picked = envGpus.filter(g => want.has(Number(g.index)));
    return picked.length ? picked : envGpus;
  })();
  const selectedVramGb = selectedGpus.length
    ? Math.round(selectedGpus.reduce((s, g) => s + Number(g.vram_mb || 0), 0) / 1024)
    : (Number(pipeline.env?.vram_mb || 0) > 0 ? Math.round(Number(pipeline.env.vram_mb) / 1024) : 0);
  const selectedFreeGb = selectedGpus.length
    ? Math.round(selectedGpus.reduce((s, g) => s + Number(g.free_vram_mb ?? g.vram_mb ?? 0), 0) / 1024)
    : (typeof pipeline.env?.free_vram_mb === 'number' ? Math.round(pipeline.env.free_vram_mb / 1024) : selectedVramGb);
  const memInput = $<HTMLInputElement>('c-pipeline_max_vram_gb');
  if (memInput && !savingCluster.has('pipeline_max_vram_gb') && document.activeElement !== memInput) {
    memInput.value = capGb > 0 ? String(capGb) : '';
  }
  const presetsEl = $('pool-mem-presets');
  if (presetsEl) {
    const snap = (v: number, total: number) => {
      const step = total >= 32 ? 4 : total >= 16 ? 2 : 1;
      return Math.max(step, Math.round(v / step) * step);
    };
    const isUnified = Boolean(pipeline.unified_memory && sysGb > 0);
    const totalGb = isUnified ? sysGb : selectedVramGb;
    const autoGb = isUnified ? Math.floor(sysGb * 0.75) : selectedFreeGb;
    const autoLabel = autoGb > 0 ? `Auto (${autoGb} GB)` : 'Auto';
    const candidates = totalGb > 0
      ? [...new Set([snap(totalGb * 0.25, totalGb), snap(totalGb * 0.5, totalGb), snap(totalGb * 0.75, totalGb)].filter(g => g > 0 && g < totalGb))]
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
      : selectedVramGb > 0
        ? `${selectedVramGb} GB selected VRAM (${selectedFreeGb} GB free) — 0 / blank = Auto (all available VRAM). Limits memory used for running & lending layers.`
        : '0 / blank = Auto (full GPU VRAM). Limits memory used for running & lending layers.';
  }
  into($('pool-lending-summary')).html = pipeline.helping.length
    ? `<strong>Currently lending:</strong> ${esc(pipeline.helping.map(h => `layers ${h.start_layer ?? '?'}–${h.end_layer ?? '?'} of ${h.model ?? 'model'} for ${machineName(h.peer_id)}`).join('; '))}`
    : lendMode === 'public'
      ? 'Advertising this GPU to the Public Swarm (max 1 public session at a time).'
      : lendMode === 'private'
        ? 'Ready to serve middle layers for your paired devices and Friends swarms.'
        : 'Off — use the Lend GPU menu in the toolbar to contribute this GPU.';
}
