// Pure placement math for one replica: whether to quantize to INT4, which probed helpers to use and
// in what ring order, and which layers run on the head, on each helper and (shielded) on a local tail.

import { computeLayerSplits, computeShieldedLayerSplits } from '../pipeline-wire.ts';
import { orderHelpersByRingTsp, ringCycleRttMs, selectMinHopHelpers } from '../pipeline-tuner.ts';
import { effectiveModelBytes } from './model-dir.ts';
import { privacyShieldProfile } from './privacy-shield.ts';

// `headInfo` is the head worker's profile (null in all-cloud mode) and `probed` the helpers'
// ({ peerId, client, info, rttMs, host, hosts }). `standby` lists probed helpers left out, whose
// streams the caller closes.
export function planLayers({ modelInfo, headInfo, probed, quantizeBits, autoSelect, explicitSplit, stagesPerReplica, useAllCloud, shielded, privacyShield, directRing }) {
  // Minimum-hop greedy packer + Pairwise-RTT Ring TSP:
  // 1. When auto-selecting, pack the FEWEST high-VRAM/low-RTT peers that fit the model (even 0 remote
  //    hops if Head fits alone!), closing extra streams so we never pay unnecessary WAN hops.
  // 2. Order multi-helper rings via exact shortest Hamiltonian cycle (TSP) to eliminate cross-region zig-zags.
  let effectiveQuantizeBits = quantizeBits;
  let modelBytes = effectiveModelBytes(modelInfo, effectiveQuantizeBits);
  // Auto-INT4 when FP8/BF16 weights are tight for remote helper VRAM (cuts VRAM, download size, & bandwidth 2x!).
  if (!effectiveQuantizeBits && modelInfo.totalBytes > 0 && probed.length > 0) {
    const int4Bytes = effectiveModelBytes(modelInfo, 4);
    const remoteVramBytes = probed.reduce((s, r) => s + Math.max(0, Number(r.info?.vram_mb) || 0) * 1024 * 1024, 0);
    const allQuantCapable = [...(headInfo ? [headInfo] : []), ...probed.map(r => r.info)].every(p => p?.backend === 'torch' || p?.backend === 'mlx');
    if (allQuantCapable && int4Bytes > 0 && int4Bytes < modelBytes * 0.75 && remoteVramBytes > 0 && remoteVramBytes * 0.82 < modelBytes) {
      effectiveQuantizeBits = 4;
      modelBytes = int4Bytes;
    }
  }
  let orderedRemotes;
  let standby = [];
  if (autoSelect && !explicitSplit && !stagesPerReplica && probed.length > 0 && modelBytes >= 64 * 1024 * 1024) {
    const packHeadInfo = headInfo || { vram_mb: 0, bandwidth_gbps: 0 };
    let hopPlan = selectMinHopHelpers({ headInfo: packHeadInfo, helperProfiles: probed, modelBytes, maxHelpers: 4 });
    // Auto-INT4 hop reduction: if quantizeBits is auto (0) and INT4 drops the hop count (e.g. 4 stages -> 1-2 stages!),
    // prefer INT4 so we cut both WAN hops AND memory bandwidth in half.
    if (!effectiveQuantizeBits && hopPlan.selected.length >= 2 && modelInfo.totalBytes > 0) {
      const int4Bytes = effectiveModelBytes(modelInfo, 4);
      if (int4Bytes > 0 && int4Bytes < modelBytes * 0.75) {
        const int4Plan = selectMinHopHelpers({ headInfo: packHeadInfo, helperProfiles: probed, modelBytes: int4Bytes, maxHelpers: 4 });
        if (int4Plan.selected.length < hopPlan.selected.length) {
          effectiveQuantizeBits = 4;
          modelBytes = int4Bytes;
          hopPlan = int4Plan;
        }
      }
    }
    orderedRemotes = hopPlan.selected;
    standby = hopPlan.standby;
  } else {
    orderedRemotes = orderHelpersByRingTsp(probed);
  }
  const profiles = useAllCloud ? orderedRemotes.map(r => r.info) : [headInfo, ...orderedRemotes.map(r => r.info)];
  const shieldProf = privacyShieldProfile(privacyShield);
  // Head-and-Tail Shielded Privacy Mode keeps BOTH opening layers + embed_tokens AND closing
  // layers + lm_head + sampling locally on Head (when enough layers exist & no manual split).
  // If the model has early Per-Layer Embedding (PLE) layers (e.g. Qwen4 `ple_layer_ids: [2]`),
  // keep those layers on Head too so raw `token_ids` NEVER leave this device!
  const useShielded = !useAllCloud && Boolean(shielded) && orderedRemotes.length > 0 && !explicitSplit && modelInfo.numLayers >= orderedRemotes.length + 2;
  const rawPleIds = Array.isArray(modelInfo.config?.ple_layer_ids) ? modelInfo.config.ple_layer_ids.map(Number).filter(Number.isInteger) : [];
  const earlyPleMax = rawPleIds.filter(pid => pid > 0 && pid <= Math.floor(modelInfo.numLayers / 2)).reduce((m, pid) => Math.max(m, pid), 0);
  const effMinHeadLayers = Math.max(shieldProf.minHeadLayers, earlyPleMax);
  const splitOpts = {
    modelBytes,
    ...(useShielded ? {
      minHeadLayers: effMinHeadLayers,
      minTailLayers: shieldProf.minTailLayers,
      ...(modelInfo.shardOnly ? { maxLocalLayers: effMinHeadLayers + shieldProf.minTailLayers } : {}),
    } : {}),
  };
  const shieldedPlan = useShielded ? computeShieldedLayerSplits(modelInfo.numLayers, profiles, splitOpts) : null;
  let effectiveExplicitSplit = explicitSplit;
  if (!useAllCloud && !useShielded && !effectiveExplicitSplit && modelInfo.shardOnly && orderedRemotes.length > 0 && modelInfo.numLayers > orderedRemotes.length + 1) {
    const remoteVramBytes = orderedRemotes.reduce((s, r) => s + Math.max(0, Number(r.info?.vram_mb) || 0) * 1024 * 1024, 0);
    const remoteShareBytes = modelBytes > 0 ? modelBytes * ((modelInfo.numLayers - 1) / modelInfo.numLayers) : 0;
    if (remoteVramBytes === 0 || remoteVramBytes * 0.85 >= remoteShareBytes) {
      effectiveExplicitSplit = 1;
    }
  }
  const unshieldedSplits = (!shieldedPlan && orderedRemotes.length > 0)
    ? computeLayerSplits(modelInfo.numLayers, profiles, effectiveExplicitSplit, splitOpts)
    : null;
  const headSplit = useAllCloud
    ? null
    : orderedRemotes.length === 0
      ? { start_layer: 0, end_layer: modelInfo.numLayers }
      : shieldedPlan ? shieldedPlan.head : unshieldedSplits[0];
  const remoteSplits = orderedRemotes.length === 0
    ? []
    : useAllCloud
      ? unshieldedSplits
      : shieldedPlan ? shieldedPlan.middles : unshieldedSplits.slice(1);
  const tailSplit = shieldedPlan ? shieldedPlan.tail : null;
  const estimatedRingRttMs = directRing !== false
    ? ringCycleRttMs(orderedRemotes)
    : orderedRemotes.reduce((sum, r) => sum + r.rttMs, 0);
  return {
    effectiveQuantizeBits,
    modelBytes,
    orderedRemotes,
    standby,
    shieldProf,
    useShielded,
    headSplit,
    remoteSplits,
    tailSplit,
    estimatedRingRttMs,
  };
}
