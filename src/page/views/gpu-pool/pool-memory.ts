// GPU Pool › Memory & privacy: the network the selected model runs on, how much memory this
// device gives, how private prompts stay, and what this GPU lends.
import { esc } from '../../shared/ui/escape-html.ts';
import { badge } from '../../components/badge.ts';
import { button } from '../../components/button.ts';
import { $, into, part } from '../../components/dom.ts';
import { plural } from '../../lib/format.ts';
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
  const rawConfigs = (settings.pipeline_gpu_configs && typeof settings.pipeline_gpu_configs === 'object' && !Array.isArray(settings.pipeline_gpu_configs))
    ? settings.pipeline_gpu_configs
    : {};
  const hasConfigs = Object.keys(rawConfigs).length > 0;
  const rawDevices = String(settings.pipeline_gpu_devices || '').trim();
  const legacySelectedSet = rawDevices
    ? new Set(rawDevices.split(',').map(s => Number.parseInt(s.trim(), 10)).filter(n => Number.isFinite(n) && n >= 0))
    : null;
  if (gpusGroup) {
    const showGpuCards = envGpus.length > 0;
    gpusGroup.hidden = !showGpuCards;
    const globalMemGroup = $('pool-global-mem-group');
    if (globalMemGroup) globalMemGroup.hidden = showGpuCards;
    if (showGpuCards && !savingCluster.has('pipeline_gpu_configs') && !savingCluster.has('pipeline_gpu_devices')) {
      part('pool-gpus-select').html = envGpus.map(g => {
        const key = String(g.index);
        const cfg = hasConfigs ? rawConfigs[key] : null;
        const useChecked = hasConfigs ? (cfg?.use !== false) : (!legacySelectedSet || legacySelectedSet.has(Number(g.index)));
        const cardLend = hasConfigs ? (cfg?.lend || 'off') : (useChecked ? lendMode : 'off');
        const cardCap = hasConfigs && Number(cfg?.max_vram_gb || 0) > 0 ? String(cfg.max_vram_gb) : '';
        const totalGb = Math.round((Number(g.vram_mb) || 0) / 1024);
        const freeGb = typeof g.free_vram_mb === 'number' ? Math.round(g.free_vram_mb / 1024) : null;
        const desc = freeGb !== null ? `${totalGb} GB VRAM (${freeGb} GB free)` : `${totalGb} GB VRAM`;
        const lendOnlyBadge = !useChecked && cardLend !== 'off' ? ` ${badge('Lending only')}` : '';
        return `<div class="gpu-card-row" data-gpu-row="${esc(key)}">
          <label class="gpu-card-row__use" data-tip="Enable GPU ${esc(key)} (${esc(g.name)}) — unchecking turns off local use and lending">
            <input type="checkbox" data-gpu-use="${esc(key)}"${useChecked ? ' checked' : ''}>
            <span class="gpu-card-row__info"><strong>GPU ${esc(key)} · ${esc(g.name)}${lendOnlyBadge}</strong><span class="muted">${esc(desc)}</span></span>
          </label>
          <div class="gpu-card-row__controls">
            <label class="gpu-card-row__field"><span>Lend</span>
              <select class="select-sm" data-gpu-lend="${esc(key)}" aria-label="Lend mode for GPU ${esc(key)}" data-tip="Who may borrow GPU ${esc(key)} (${esc(g.name)})">
                <option value="off"${cardLend === 'off' ? ' selected' : ''}>Off</option>
                <option value="own"${cardLend === 'own' ? ' selected' : ''}>My Devices</option>
                <option value="private"${cardLend === 'private' ? ' selected' : ''}>Friends</option>
                <option value="public"${cardLend === 'public' ? ' selected' : ''}>Public</option>
              </select>
            </label>
            <label class="gpu-card-row__field"><span>Cap</span>
              <input type="number" class="gpu-card-row__cap" data-gpu-cap="${esc(key)}" min="0" max="${esc(totalGb || 4096)}" step="1" value="${esc(cardCap)}" placeholder="${esc(totalGb > 0 ? String(totalGb) : 'Auto')}" aria-label="Memory cap in GB for GPU ${esc(key)}">
              <span class="muted">GB</span>
            </label>
          </div>
        </div>`;
      }).join('');
      const hint = $('pool-gpus-select-hint');
      if (hint) {
        const lentRows = envGpus.map(g => {
          const key = String(g.index);
          const cfg = hasConfigs ? rawConfigs[key] : null;
          const use = hasConfigs ? (cfg?.use !== false) : (!legacySelectedSet || legacySelectedSet.has(Number(g.index)));
          const lend = hasConfigs ? (cfg?.lend || 'off') : (use ? lendMode : 'off');
          const totalGb = Math.round((Number(g.vram_mb) || 0) / 1024);
          const cap = hasConfigs && Number(cfg?.max_vram_gb || 0) > 0 ? Math.min(totalGb || Number(cfg.max_vram_gb), Number(cfg.max_vram_gb)) : totalGb;
          return { key, lend, gb: cap };
        }).filter(r => r.lend !== 'off');
        const lentGb = lentRows.reduce((s, r) => s + r.gb, 0);
        const summary = lentRows.length
          ? `Advertising to pool: ${plural(lentRows.length, 'GPU')} · ${lentGb} GB (${lentRows.map(r => `GPU ${r.key}`).join(' + ')}).`
          : 'Not lending any GPU (all Off).';
        hint.textContent = `${summary} Unchecking a GPU turns off both local use and lending.`;
      }
    }
  }
  for (const key of ['pipeline_shielded', 'pipeline_all_cloud', 'pipeline_symmetric_access', 'pipeline_ram_offload', 'pipeline_helper_cached_only']) {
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
    if (!envGpus.length) return [];
    if (hasConfigs) {
      const picked = envGpus.filter(g => {
        const c = rawConfigs[String(g.index)];
        return c?.use !== false || c?.lend === 'own' || c?.lend === 'private' || c?.lend === 'public';
      });
      return picked.length ? picked : envGpus;
    }
    if (envGpus.length <= 1 || !legacySelectedSet || !legacySelectedSet.size) return envGpus;
    const picked = envGpus.filter(g => legacySelectedSet.has(Number(g.index)));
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
  const allowedModelsInput = $<HTMLInputElement>('c-pipeline_helper_models');
  if (allowedModelsInput && !savingCluster.has('pipeline_helper_models') && document.activeElement !== allowedModelsInput) {
    const list = Array.isArray(settings.pipeline_helper_models) ? settings.pipeline_helper_models : [];
    allowedModelsInput.value = list.join(', ');
  }
  into($('pool-lending-summary')).html = pipeline.helping.length
    ? `<strong>Currently lending:</strong> ${esc(pipeline.helping.map(h => `layers ${h.start_layer ?? '?'}–${h.end_layer ?? '?'} of ${h.model ?? 'model'} for ${machineName(h.peer_id)}`).join('; '))}`
    : lendMode === 'public'
      ? 'Advertising this GPU to the Public Swarm (max 1 public session at a time).'
      : lendMode === 'private'
        ? 'Ready to serve layers for your paired devices and Friends swarms.'
        : lendMode === 'own'
          ? 'Ready for your own paired devices only — friends and public peers cannot use this GPU.'
          : 'Off — use the Lend GPU menu in the toolbar to contribute this GPU.';
}
