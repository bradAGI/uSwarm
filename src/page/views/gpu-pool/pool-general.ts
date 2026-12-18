// Split model General view: the selected split's layers as one piece map, and its facts (status,
// speed, memory, network, privacy, transport). Rendered inside Library's inspector for split rows.
import { esc } from '../../shared/ui/escape-html.ts';
import { button } from '../../components/button.ts';
import { copyButton } from '../../components/copy-button.ts';
import { percent } from '../../components/download-strip.ts';
import { emptyState } from '../../components/empty-state.ts';
import { icon } from '../../components/icon.ts';
import { stateChip } from '../../components/state-chip.ts';
import { fmtSize, plural } from '../../lib/format.ts';
import { facts } from '../models/model-facts.ts';
import { findLivePoolMatch, machineName, swarmDisplayName } from './pool-models.ts';
import { getState } from '../../store/store.ts';
import type { PoolSnapshot } from './pool-snapshot.ts';

export function buildPoolPiecesHtml(view: PoolSnapshot): string {
  const {
    pipeline, selectedEntry, stages, selRunning, selStarting,
    plannedStages, totalLayers, allCloudOn, shieldedOn, headSlices,
  } = view;
  if (!pipeline || !selectedEntry) return '';
  const remoteStages = selRunning ? stages.filter(s => s.role === 'remote' || s.role === 'remote-head') : [];
  const allSegs = selStarting && plannedStages.length
    ? plannedStages.map(s => ({ ...s, peer: s.role === 'remote' || s.role === 'remote-head', pending: s.status !== 'ready' }))
    : [
        ...headSlices.map(s => ({ ...s, peer: false })),
        ...remoteStages.map(s => ({ ...s, peer: true })),
      ];
  const segHtml = allSegs.map(s => {
    const left = Math.max(0, Math.min(100, ((Number(s.start_layer) || 0) / Math.max(1, totalLayers)) * 100));
    const width = Math.max(2, Math.min(100 - left, (((Number(s.end_layer) || 0) - (Number(s.start_layer) || 0)) / Math.max(1, totalLayers)) * 100));
    return `<span class="piece-seg${s.peer ? ' peer' : ''}${s.pending ? ' pending' : ''}" data-left="${esc(percent(left))}" data-fill="${esc(percent(width))}"></span>`;
  }).join('');
  const coveredLayers = selRunning
    ? stages.reduce((sum, s) => sum + Math.max(0, (Number(s.end_layer) || 0) - (Number(s.start_layer) || 0)), 0)
    : plannedStages.filter(s => s.status === 'ready').reduce((sum, s) => sum + Math.max(0, (Number(s.end_layer) || 0) - (Number(s.start_layer) || 0)), 0);
  const sp = pipeline?.starting?.progress;
  const genDownloading = selStarting && sp && sp.total_files > 0;
  const genDlPct = genDownloading
    ? (sp.bytes_total > 0
        ? Math.min(99, Math.max(1, Math.round((sp.bytes_done / sp.bytes_total) * 100)))
        : Math.min(99, Math.round((sp.done_files / Math.max(1, sp.total_files)) * 100)))
    : 0;
  const barHtml = selStarting && plannedStages.length
    ? `<div class="piece-bar" aria-hidden="true">${segHtml}</div>`
    : genDownloading
      ? `<div class="piece-bar" aria-hidden="true"><span class="piece-seg peer" data-left="0" data-fill="${esc(percent(genDlPct))}"></span></div>`
      : `<div class="piece-bar" aria-hidden="true">${segHtml}</div>`;
  const genDlEtaRaw = genDownloading
    ? (sp.eta_s > 0 ? Math.ceil(sp.eta_s) : (sp.bps > 0 && sp.bytes_total > sp.bytes_done ? Math.ceil((sp.bytes_total - sp.bytes_done) / sp.bps) : 0))
    : 0;
  const genEtaSec = genDlEtaRaw > 0 ? genDlEtaRaw + 30 : 0;
  const genEtaStr = genEtaSec > 0
    ? ` · ~${genEtaSec < 60 ? `${genEtaSec}s` : genEtaSec < 3600 ? `${Math.floor(genEtaSec / 60)}m ${genEtaSec % 60}s` : `${Math.floor(genEtaSec / 3600)}h ${Math.floor((genEtaSec % 3600) / 60)}m`} to ready`
    : '';
  const readyPrefix = plannedStages.length ? `${coveredLayers}/${totalLayers} ready` : '';
  const dlSubject = sp?.label || (allCloudOn ? 'Cloud GPUs' : 'Head');
  const pieceMeta = selRunning
    ? `${coveredLayers}/${totalLayers} layers · ${plural(stages.length || 1, 'stage')}`
    : genDownloading
      ? `${readyPrefix ? `${readyPrefix} · ` : ''}${dlSubject} ${genDlPct}% (${fmtSize(sp.bytes_done || 0)}${sp.bytes_total > 0 ? `/${fmtSize(sp.bytes_total)}` : ''}${sp.bps > 0 ? ` · ${fmtSize(sp.bps)}/s` : ''})${genEtaStr}`
      : selStarting
        ? `${readyPrefix ? `${readyPrefix} · ` : ''}${pipeline?.starting?.phase === 'loading' ? 'Loading weights (~30s)…' : 'Probing GPUs…'}`
        : `${totalLayers} layers · ${allCloudOn ? 'All Cloud' : (shieldedOn ? 'Split (Head + Tail)' : 'One-sided split')}`;
  return `<div class="pool-general-pieces"><span class="pool-general-pieces-label">Layers</span>${barHtml}<span class="pool-general-pieces-meta">${esc(pieceMeta)}</span></div>`;
}

export function buildPoolGeneralHtml(view: PoolSnapshot): string {
  const {
    settings, pipeline, selectedEntry, stages, localVramGb, peersForSwarm, isSelActive,
    selRunning, selStarting, selWaiting, selPreset, allCloudOn, shieldedOn, shieldPillLabel, engine,
  } = view;
  if (!pipeline || !selectedEntry || !engine) {
    return emptyState('Select a split above to inspect its layer map, memory, and privacy status.', { block: true, iconName: 'pool', headline: 'Nothing selected' });
  }
  const { tone: pTone, label: pLabel, note: statusNote, privacyDrift } = engine;
  const piecesHtml = buildPoolPiecesHtml(view);

  const onlineSwarmPeers = peersForSwarm(selectedEntry.swarm);
  const remoteAvailGb = onlineSwarmPeers.reduce((sum, p) => sum + (Number(p.vram_gb) || 0), 0);
  const totalAvailGb = allCloudOn ? remoteAvailGb : (localVramGb + remoteAvailGb);
  const rawNeed = selPreset?.gb || pipeline?.waiting?.needed_gb || 0;
  const neededGb = (selRunning && stages.some(s => s.quantized_bits === 4) && rawNeed > 0) ? Math.max(1, Math.round(rawNeed * 0.5)) : rawNeed;
  const gpuLabel = allCloudOn ? plural(onlineSwarmPeers.length, 'cloud GPU') : plural(1 + onlineSwarmPeers.length, 'GPU');
  const vramFact = neededGb > 0
    ? `${totalAvailGb} / ${neededGb} GB (${gpuLabel} online)`
    : `${totalAvailGb} GB (${gpuLabel} online)`;
  const statusFact = `${stateChip(pLabel, pTone)} <span class="muted">${esc(statusNote)}</span>`
    + (privacyDrift ? ` ${button({ tip: 'Restart the pool so the new privacy setting takes effect', label: 'Restart to apply', kind: 'bare', className: 'link-btn', data: { poolRestart: true } })}` : '');
  const privFact = allCloudOn
    ? `<span class="muted">All Cloud (0 local layers · full prompts &amp; replies run on ${selectedEntry.swarm === 'public' ? 'Public Swarm GPUs' : 'remote GPUs'})</span>`
    : shieldedOn
      ? `<span class="privacy-pill">${esc(shieldPillLabel)}</span> <span class="muted">Opening &amp; closing layers run locally (helpers receive activations rather than plaintext directly, but can still reconstruct text — use trusted helpers for sensitive chats)</span>`
      : '<span class="muted">One-sided split (1 local layer · paired devices only; remote GPUs see output tokens)</span>';
  const topoFact = selRunning
    ? `${pipeline.direct_transport ? 'Direct TLS' : pipeline.ring_chained ? 'Ring QUIC' : 'Star QUIC'}${pipeline.ring_rtt_ms != null ? ` · ${Math.round(pipeline.ring_rtt_ms)} ms RTT` : ''}`
    : 'Auto: ring over QUIC, or direct TLS';
  const specFact = selRunning
    ? (pipeline.speculative_mode && pipeline.speculative_mode !== 'off'
        ? (pipeline.speculative_mode === 'dflash2' ? 'DFlash2' : pipeline.speculative_mode === 'dflash' ? 'DFlash' : pipeline.speculative_mode === 'mtp' ? 'Native MTP' : pipeline.speculative_mode === 'eagle3' ? 'EAGLE-3' : pipeline.speculative_mode)
        : 'Off')
    : 'Auto (DFlash2 / Native MTP / EAGLE-3 / Draft)';
  const wireFact = selRunning && pipeline.wire_dtype
    ? String(pipeline.wire_dtype).toUpperCase()
    : String(settings.pipeline_wire_dtype || 'auto').toUpperCase();
  const offloadStages = selRunning ? stages.filter(s => s.moe_offload) : [];
  const offloadFact = offloadStages.length
    ? (() => {
        const ramGb = (offloadStages.reduce((sum, s) => sum + (Number(s.moe_offload.ram_mb) || 0), 0) / 1024).toFixed(1);
        const first = offloadStages[0].moe_offload;
        const hits = offloadStages.reduce((sum, s) => sum + (Number(s.moe_offload.hits) || 0), 0);
        const misses = offloadStages.reduce((sum, s) => sum + (Number(s.moe_offload.misses) || 0), 0);
        const hitPart = hits + misses > 0 ? ` · ${Math.round((hits / (hits + misses)) * 100)}% found in GPU` : '';
        return `<span class="mono">${esc(String(first.gpu_slots_per_layer))} of ${esc(String(first.experts_per_layer))} experts in GPU · ${esc(ramGb)} GB in RAM${esc(hitPart)}</span>`;
      })()
    : (settings.pipeline_ram_offload !== false
        ? '<span class="muted">On when a mixture-of-experts model outgrows GPU memory</span>'
        : '<span class="muted">Off</span>');
  const endpointFact = selRunning && pipeline.url
    ? `<span class="mono">${esc(pipeline.url)}</span> ${copyButton(pipeline.url, { kind: 'inline' })}`
    : '<span class="muted">Not started</span>';

  const liveMatch = !selRunning ? findLivePoolMatch(selectedEntry.repo) : null;
  const liveFact = liveMatch
    ? `${stateChip('Live', 'ok')} <span>${esc(liveMatch.name)} on ${esc(liveMatch.source)}${liveMatch.tps ? ` · ${esc(String(liveMatch.tps))} tok/s` : ''}</span> ${button({ tip: `Open ${liveMatch.name} in Chat without downloading`, label: 'Open in Chat', kind: 'inline', data: { poolOpenChat: liveMatch.modelId } })}`
    : null;

  const runFacts: [string, string][] = [];
  if (selRunning) {
    const selfId = getState().node?.peer_id;
    const shares = Array.isArray(pipeline.payout_shares) ? pipeline.payout_shares : [];
    runFacts.push(['Payout split', shares.length
      ? shares.map(s => `${esc(s.peer_id === selfId ? 'This device' : machineName(s.peer_id))} <span class="mono">${esc(String(s.share_pct))}%</span> <span class="muted">(${esc(plural(Number(s.layers) || 0, 'layer'))})</span>`).join(' · ')
      : '<span class="muted">This device alone</span>']);
    runFacts.push(['Replicas', esc(plural(Number(pipeline.replicas) || 1, 'replica'))]);
    runFacts.push(['Failovers', Number(pipeline.failover_count) > 0
      ? `<span class="mono">${esc(String(pipeline.failover_count))}</span> <span class="muted">helpers replaced since the pool started</span>`
      : '<span class="muted">None</span>']);
    const tuner = pipeline.tuner;
    runFacts.push(['Tuner', tuner
      ? `<span class="mono">${esc([
          tuner.link_mbps ? `${tuner.link_mbps} Mbit/s link` : '',
          tuner.accept_rate !== null && tuner.accept_rate !== undefined ? `${Math.round(tuner.accept_rate * 100)}% drafts accepted` : '',
          tuner.spec_k ? `${tuner.spec_k} draft tokens` : '',
          tuner.microbatch_depth_b16 ? `micro-batch ${tuner.microbatch_depth_b16}` : '',
        ].filter(Boolean).join(' · ') || 'Measuring…')}</span>`
      : '<span class="muted">—</span>']);
  }

  const canStart = !isSelActive && pipeline.status !== 'starting';
  const canStop = selRunning || selStarting || selWaiting;
  const canRemove = !selRunning && !selWaiting && !(isSelActive && pipeline.status === 'starting');
  const actionStrip = `<div class="strip">
    ${canStart ? button({ label: 'Start split', html: icon('play'), kind: 'primary', small: true, tip: 'Run this model across the pooled GPUs', data: { poolAction: 'start', poolRepo: selectedEntry.repo } }) : ''}
    ${canStop ? button({ label: 'Stop split', html: icon('stop'), small: true, tip: 'Stop this multi-GPU split', data: { poolAction: 'stop' } }) : ''}
    ${liveMatch ? button({ label: 'Open live model in Chat', html: icon('chat'), small: true, tip: `Chat with ${liveMatch.name} on ${liveMatch.source} without downloading`, data: { poolOpenChat: liveMatch.modelId } }) : ''}
    <span class="spacer"></span>
    ${button({ label: 'GPU Pool hardware', html: icon('pool'), small: true, tip: 'Inspect available GPUs, lending, shard cache, and cluster tuning', data: { poolNav: 'pool' } })}
    ${canRemove ? button({ label: 'Remove', small: true, tip: 'Take this split out of Library', data: { poolAction: 'remove', poolRepo: selectedEntry.repo } }) : ''}
  </div>`;

  return piecesHtml + actionStrip + facts([
    ['Status', statusFact],
    ...(liveFact ? [['Also live', liveFact] as [string, string]] : []),
    ['Model', `<span class="mono">${esc(selectedEntry.repo)}</span>`],
    ['Speed', selRunning && pipeline.metrics?.tokens_per_second ? `<span class="mono"><strong>${esc(String(pipeline.metrics.tokens_per_second))} tok/s</strong></span>` : '<span class="muted">—</span>'],
    ['First token', selRunning && pipeline.metrics?.first_token_ms ? `<span class="mono">${esc(String(Math.round(pipeline.metrics.first_token_ms)))} ms</span>` : '<span class="muted">—</span>'],
    ['VRAM pool', esc(vramFact)],
    ['RAM offload', offloadFact],
    ['Network', esc(swarmDisplayName(selectedEntry.swarm))],
    ['Privacy', privFact],
    ['Topology', esc(topoFact)],
    ['Speculative', esc(specFact)],
    ['Wire format', `<span class="mono">${esc(wireFact)}</span>`],
    ['Local endpoint', endpointFact],
    ...runFacts,
    ['Runtime', esc(pipeline.env?.label || 'Auto')],
  ]);
}
