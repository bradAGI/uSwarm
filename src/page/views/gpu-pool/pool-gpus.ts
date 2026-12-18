// Split model GPUs & layers + inline Split settings panels (rendered inside Library's inspector).
import { esc } from '../../shared/ui/escape-html.ts';
import { badge } from '../../components/badge.ts';
import { button } from '../../components/button.ts';
import { percent } from '../../components/download-strip.ts';
import { icon } from '../../components/icon.ts';
import { selectInput } from '../../components/form-field.ts';
import { checkboxChoice } from '../../components/switch.ts';
import { getState } from '../../store/store.ts';
import { machineName } from './pool-models.ts';
import { sortableTable } from '../../components/data-table.ts';
import { numberSort, rankSort, textSort } from '../../shared/ui/table-sort.ts';
import type { PoolSnapshot } from './pool-snapshot.ts';

// One GPU of the pool: its role, which machine, the layers it holds (a piece map and their
// range), its share of the work and what can be done with it.
interface GpuRow { role: string; name: string; detail: string; slices: any[]; peer: boolean; layers: string; share: string; action: string }
const ROLE_ORDER = rankSort(['head', 'local', 'helper', 'public']);
// Layers by the first one a GPU holds, then by what the column says of one that holds none yet;
// the share by its percentage, then by what the column says.
const firstLayer = (row: GpuRow) => [numberSort(row.slices[0]?.start_layer) ?? Number.MAX_SAFE_INTEGER, row.layers];
const shareOf = (row: GpuRow) => [numberSort(row.slices[0]?.share_pct) ?? -1, row.share.replace(/<[^>]*>/g, '').trim()];
const GPU_COLUMNS = [
  { key: 'gpu', label: 'GPU', sort: (row: GpuRow) => textSort(row.name) },
  { key: 'role', label: 'Role', head: 'fit', sort: (row: GpuRow) => ROLE_ORDER(row.role) },
  { key: 'layers', label: 'Layers', head: 'pool-col-layers', title: 'The layers each GPU holds, as a map of the model', sort: firstLayer },
  { key: 'share', label: 'Share', head: 'fit', title: 'Its share of the work', sort: shareOf },
  { key: 'action', label: 'Action', head: 'fit', plain: true },
];

export function buildPoolGpusHtml(view: PoolSnapshot): string {
  const {
    cluster, pipeline, selectedEntry, selectedSwarm, stages, localHw, memTag, peersForSwarm,
    isSelActive, selRunning, selWaiting, selStarting, selStartingHelpers, plannedStages,
    totalLayers, localStages, plannedLocalStages, plannedLocalReady, allCloudOn, shieldedOn,
    shieldPillLabel, headSlices, selHelperStates, headDlPct, engine,
  } = view;
  const pieceBarHtml = (slices, peer = false) => {
    const segs = slices.map(s => {
      const left = Math.max(0, Math.min(100, ((Number(s.start_layer) || 0) / Math.max(1, totalLayers)) * 100));
      const width = Math.max(3, Math.min(100 - left, (((Number(s.end_layer) || 0) - (Number(s.start_layer) || 0)) / Math.max(1, totalLayers)) * 100));
      const isPeer = s.peer !== undefined ? Boolean(s.peer) : peer;
      const pendingCls = s.pending ? ' pending' : '';
      return `<span class="piece-seg${isPeer ? ' peer' : ''}${pendingCls}" data-left="${esc(percent(left))}" data-fill="${esc(percent(width))}"></span>`;
    }).join('');
    return `<div class="piece-bar" aria-hidden="true">${segs}</div>`;
  };

  const headLayersText = allCloudOn
    ? '0 layers (All Cloud)'
    : localStages.length
      ? `Layers ${localStages.map(s => `${s.start_layer}–${s.end_layer}`).join(' & ')}`
      : plannedLocalReady
        ? `Ready · Layers ${plannedLocalStages.map(s => `${s.start_layer}–${s.end_layer}`).join(' & ')}`
        : selStarting && headDlPct !== null
          ? `Downloading ${headDlPct}%`
          : selStarting && pipeline?.starting?.phase === 'loading'
            ? (plannedLocalStages.length ? `Loading ${plannedLocalStages.map(s => `${s.start_layer}–${s.end_layer}`).join(' & ')}…` : 'Loading onto GPU…')
            : selWaiting && pipeline?.waiting
              ? `Holding ${pipeline.waiting.local_gb}/${pipeline.waiting.needed_gb} GB`
              : shieldedOn ? 'First & last layers' : 'First layers';
  const headMeta = allCloudOn
    ? '<span class="muted">Cloud relay</span>'
    : shieldedOn
      ? `<span class="privacy-pill" title="Input &amp; output layers stay on your device so helpers receive intermediate activations rather than raw text (use trusted helpers for sensitive chats)">${esc(shieldPillLabel)}</span>`
      : (localStages[0]?.share_pct ? `${Math.round(localStages[0].share_pct)}% share` : '<span class="muted">Local</span>');

  const gpuRows: GpuRow[] = [
    { role: allCloudOn ? 'Local' : 'Head', name: 'This device', detail: allCloudOn ? 'Relay only (0 GB used)' : `${localHw} (${memTag})`, slices: headSlices, peer: false, layers: headLayersText, share: headMeta, action: '' },
  ];

  const selSwarmPeers = peersForSwarm(selectedSwarm);
  const selModelLow = String(selectedEntry?.repo || getState().selectedPoolRepo || '').toLowerCase();
  const isWarmPeer = p => Boolean(selModelLow && Array.isArray(p.cached_models) && p.cached_models.some(r => selModelLow.includes(String(r).toLowerCase())));
  const shownGpuPeerIds = new Set();

  if (selectedSwarm === 'auto' || selectedSwarm === 'private') {
    for (const m of cluster.machines) {
      shownGpuPeerIds.add(m.peer_id);
      const st = selRunning ? stages.find(s => s.peer_id === m.peer_id) : null;
      const ps = !st && selStarting ? plannedStages.find(s => (s.role === 'remote' || s.role === 'remote-head') && s.peer_id === m.peer_id) : null;
      const peerObj = selSwarmPeers.find(p => p.peer_id === m.peer_id);
      const isCloudHead = (st?.role === 'remote-head') || (ps?.role === 'remote-head');
      const slices = st ? [st] : ps ? [{ ...ps, pending: ps.status !== 'ready' }] : [];
      const joiningUs = selStarting && m.connected && (selStartingHelpers.has(m.peer_id) || selStartingHelpers.size === 0);
      const layersLabel = st
        ? `Layers ${st.start_layer}–${st.end_layer}`
        : ps?.status === 'ready'
          ? `Ready · Layers ${ps.start_layer}–${ps.end_layer}`
          : joiningUs
            ? (selHelperStates[m.peer_id] || (pipeline?.starting?.phase === 'loading' ? 'Loading middle layers…' : 'Joining this pool…'))
            : selRunning && m.connected
              ? 'Standby'
              : m.connected
                ? 'Auto-assigned'
                : 'Offline';
      const meta = [
        st?.share_pct ? `${Math.round(st.share_pct)}% share` : '',
        peerObj && isWarmPeer(peerObj) ? badge('Warm', { ok: true }) : '',
      ].filter(Boolean).join(' ');
      gpuRows.push({
        role: isCloudHead ? 'Head' : 'Helper', name: machineName(m.peer_id), detail: `${peerObj?.label || 'Paired device'}${peerObj ? ` (${peerObj.vram_gb} GB)` : ''}`,
        slices, peer: true, layers: layersLabel, share: meta,
        action: button({ tip: 'Stop using this machine in the pool', label: 'Forget', small: true, data: { forget: m.peer_id } }),
      });
    }
  }

  for (const p of selSwarmPeers) {
    if (shownGpuPeerIds.has(p.peer_id)) continue;
    shownGpuPeerIds.add(p.peer_id);
    const st = selRunning ? stages.find(s => s.peer_id === p.peer_id) : null;
    const ps = !st && selStarting ? plannedStages.find(s => (s.role === 'remote' || s.role === 'remote-head') && s.peer_id === p.peer_id) : null;
    const slices = st ? [st] : ps ? [{ ...ps, pending: ps.status !== 'ready' }] : [];
    const joiningUs = selStarting && (selStartingHelpers.has(p.peer_id) || (selStartingHelpers.size === 0 && p.busy));
    const layersLabel = st
      ? `Layers ${st.start_layer}–${st.end_layer}`
      : ps?.status === 'ready'
        ? `Ready · Layers ${ps.start_layer}–${ps.end_layer}`
        : joiningUs
          ? (selHelperStates[p.peer_id] || (pipeline?.starting?.phase === 'loading' ? 'Loading middle layers…' : 'Joining this pool…'))
          : p.busy
            ? 'Helping another pool'
            : (selRunning || selStarting)
              ? 'Standby · not needed'
              : 'Auto-assigned';
    const meta = [
      st?.share_pct ? `${Math.round(st.share_pct)}% share` : esc(p.group),
      isWarmPeer(p) ? badge('Warm', { ok: true }) : '',
    ].filter(Boolean).join(' ');
    gpuRows.push({ role: 'Helper', name: p.name, detail: `${p.label} (${p.vram_gb} GB)`, slices, peer: true, layers: layersLabel, share: meta, action: '' });
  }

  if (shownGpuPeerIds.size === 0 && (selectedSwarm === 'auto' || selectedSwarm === 'public')) {
    gpuRows.push({ role: 'Public', name: 'Public Swarm GPUs', detail: 'auto-joins idle GPUs for this model', slices: [], peer: true, layers: 'Waiting for peers', share: '<span class="muted">None online</span>', action: '' });
  }

  const tableHtml = sortableTable({ id: 'pool-gpus-table', className: 'table--stack', columns: GPU_COLUMNS, rows: gpuRows, row: row => `<tr>
    <td class="pool-gpu-name" title="${esc(`${row.name} · ${row.detail}`)}"><strong>${esc(row.name)}</strong> <span class="muted">· ${esc(row.detail)}</span></td>
    <td class="fit pool-gpu-role">${esc(row.role)}</td>
    <td class="pool-col-layers"><span class="pool-gpu-layers-cell">${pieceBarHtml(row.slices, row.peer)}<span class="pool-gpu-layers">${esc(row.layers)}</span></span></td>
    <td class="fit pool-gpu-meta">${row.share}</td>
    <td class="fit">${row.action}</td>
  </tr>` });

  const canRemove = Boolean(selectedEntry && !selRunning && !selWaiting && !(isSelActive && pipeline?.status === 'starting'));
  const footHtml = selectedEntry && engine ? `<div class="pool-pane-foot">
    <span class="state" data-tone="${esc(engine.tone)}">${esc(engine.label)}</span>
    <span class="pool-pane-foot__note">${esc(engine.note)}</span>
    ${engine.privacyDrift ? button({ tip: 'Restart the pool so the new settings take effect', label: 'Restart to apply', small: true, kind: 'primary', data: { poolRestart: true } }) : ''}
    ${canRemove ? button({ tip: 'Take this model out of splits', label: 'Remove', small: true, id: 'pool-remove-model', data: { poolAction: 'remove', poolRepo: selectedEntry.repo } }) : ''}
  </div>` : '';

  return `<div class="pool-gpu-list">${tableHtml}</div>${footHtml}`;
}

// Inline split & privacy settings rendered in Library's inspector for a selected split row.
export function buildPoolSplitSettingsHtml(view: PoolSnapshot): string {
  const { settings, groups, selectedEntry, selectedSwarm, publicSwarmEnforced, desiredAllCloud, desiredShielded } = view;
  if (!selectedEntry) return '';
  const swarmOptions = [
    { value: 'auto', label: 'Public + My Devices (Auto)', selected: selectedSwarm === 'auto' },
    { value: 'public', label: 'Public Swarm only', selected: selectedSwarm === 'public' },
    { value: 'private', label: 'My paired devices only', selected: selectedSwarm === 'private' },
    ...groups.map(g => ({ value: g.group_id, label: `Friends: ${g.name}`, selected: selectedSwarm === g.group_id })),
  ];
  const privValue = desiredAllCloud ? 'all_cloud' : desiredShielded ? 'standard' : 'off';
  const privOptions = [
    { value: 'standard', label: 'Split (Head + Tail local)', selected: privValue === 'standard' },
    { value: 'off', label: 'One-sided (paired devices only)', selected: privValue === 'off', disabled: publicSwarmEnforced },
    { value: 'all_cloud', label: 'All Cloud (0 local layers)', selected: privValue === 'all_cloud' },
  ];
  const quantValue = String(Number(settings.pipeline_quantize_bits) || 0);
  const quantOptions = [
    { value: '0', label: 'Auto (native FP8/BF16, auto-INT4 when VRAM is tight)', selected: quantValue === '0' },
    { value: '4', label: 'INT4 (~½ VRAM — fits tight GPUs)', selected: quantValue === '4' },
    { value: '8', label: 'INT8 (compact 8-bit weights)', selected: quantValue === '8' },
  ];
  return `<div class="form pool-inline-form">
    <label for="model-split-swarm">Network for this split</label>
    ${selectInput({ id: 'model-split-swarm', ariaLabel: 'Network for this split', options: swarmOptions, data: { splitSetting: 'pipeline_swarm', poolRepo: selectedEntry.repo } })}
    <label for="model-split-mode">Layer split mode</label>
    ${selectInput({ id: 'model-split-mode', ariaLabel: 'Layer split mode', options: privOptions, data: { splitSetting: 'split_mode' } })}
    <label for="model-split-quant">Weight precision</label>
    ${selectInput({ id: 'model-split-quant', ariaLabel: 'Weight precision', options: quantOptions, data: { splitSetting: 'pipeline_quantize_bits' } })}
    <label>Options</label>
    <div class="choices">
      ${checkboxChoice({ tip: 'Keep rarely used experts in system RAM so a large mixture-of-experts model fits', label: 'Offload cold MoE experts to system RAM', description: 'Costs nothing when the model fits in GPU memory.', checked: settings.pipeline_ram_offload !== false, data: { splitSetting: 'pipeline_ram_offload' } })}
      ${checkboxChoice({ tip: 'Machines that lend GPUs may use the pooled model too', label: 'Give contributing machines access to the pooled model', description: 'Every helper serving layers automatically sees the pooled model in its own Chat and API.', checked: Boolean(settings.pipeline_symmetric_access), data: { splitSetting: 'pipeline_symmetric_access' } })}
    </div>
    <label>Hardware &amp; cache</label>
    <div class="inline">${button({ label: 'Open GPU Pool settings', html: icon('pool'), small: true, tip: 'Configure GPU lending, memory cap, shard cache, backend, and cluster logger', data: { poolNav: 'pool' } })}</div>
  </div>`;
}
