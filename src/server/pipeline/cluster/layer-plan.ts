// Pure placement maths for a pipeline: whether to quantize to INT4, which probed helpers to use and
// in what ring order, which layers run on the head, on each helper and (shielded) on a local tail,
// how helpers split into parallel replicas, and each peer's share of the payout.

import { orderHelpersByRingTsp, ringCycleRttMs, selectMinHopHelpers } from '../pipeline-tuner.ts';
import { effectiveModelBytes, isMoeModel } from './model-dir.ts';
import { ClusterError } from '../../cluster/cluster-error.ts';
import { privacyShieldProfile } from './privacy-shield.ts';

// `headInfo` is the head worker's profile (null in all-cloud mode) and `probed` the helpers'
// ({ peerId, client, info, rttMs, host, hosts }). `standby` lists probed helpers left out, whose
// streams the caller closes.
export function planLayers({ modelInfo, headInfo, probed, quantizeBits, autoSelect, explicitSplit, stagesPerReplica, useAllCloud, shielded, privacyShield, directRing, ramOffload = true }) {
  // Minimum-hop greedy packer + Pairwise-RTT Ring TSP:
  // 1. When auto-selecting, pack the FEWEST high-VRAM/low-RTT peers that fit the model (even 0 remote
  //    hops if Head fits alone!), closing extra streams so we never pay unnecessary WAN hops.
  // 2. Order multi-helper rings via exact shortest Hamiltonian cycle (TSP) to eliminate cross-region zig-zags.
  const allowRamOffload = Boolean(ramOffload) && isMoeModel(modelInfo);
  let effectiveQuantizeBits = quantizeBits;
  let modelBytes = effectiveModelBytes(modelInfo, effectiveQuantizeBits);
  // Auto-INT4 when FP8/BF16 weights are tight for VRAM (cuts VRAM, download size, & PCIe offload DMA 2x!).
  if (!effectiveQuantizeBits && modelInfo.totalBytes > 0 && (probed.length > 0 || (allowRamOffload && headInfo))) {
    const int4Bytes = effectiveModelBytes(modelInfo, 4);
    const vramPoolBytes = probed.length > 0
      ? probed.reduce((s, r) => s + Math.max(0, Number(r.info?.vram_mb) || 0) * 1024 * 1024, 0)
      : Math.max(0, Number(headInfo?.vram_mb) || 0) * 1024 * 1024;
    const allQuantCapable = [...(headInfo ? [headInfo] : []), ...probed.map(r => r.info)].every(p => p?.backend === 'torch' || p?.backend === 'mlx');
    if (allQuantCapable && int4Bytes > 0 && int4Bytes < modelBytes * 0.75 && vramPoolBytes > 0 && vramPoolBytes * 0.82 < modelBytes) {
      effectiveQuantizeBits = 4;
      modelBytes = int4Bytes;
    }
  }
  let orderedRemotes;
  let standby = [];
  if (autoSelect && !explicitSplit && !stagesPerReplica && probed.length > 0 && modelBytes >= 64 * 1024 * 1024) {
    const packHeadInfo = headInfo || { vram_mb: 0, bandwidth_gbps: 0 };
    let hopPlan = selectMinHopHelpers({ headInfo: packHeadInfo, helperProfiles: probed, modelBytes, maxHelpers: 4, allowRamOffload });
    // Auto-INT4 hop reduction: if quantizeBits is auto (0) and INT4 drops the hop count (e.g. 4 stages -> 1-2 stages!),
    // prefer INT4 so we cut both WAN hops AND memory bandwidth in half.
    if (!effectiveQuantizeBits && hopPlan.selected.length >= 2 && modelInfo.totalBytes > 0) {
      const int4Bytes = effectiveModelBytes(modelInfo, 4);
      if (int4Bytes > 0 && int4Bytes < modelBytes * 0.75) {
        const int4Plan = selectMinHopHelpers({ headInfo: packHeadInfo, helperProfiles: probed, modelBytes: int4Bytes, maxHelpers: 4, allowRamOffload });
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
  // Head-and-Tail split mode keeps BOTH opening layers + embed_tokens AND closing
  // layers + lm_head + sampling locally on Head. Fail closed if split mode was requested
  // and cannot be honored (never silently downgrade to one-sided unshielded execution).
  const wantShielded = !useAllCloud && Boolean(shielded) && orderedRemotes.length > 0;
  if (wantShielded && explicitSplit) {
    throw new ClusterError(400, 'Manual split_layer cannot be combined with Head-and-Tail split mode; disable split mode (paired devices only) or omit split_layer');
  }
  if (wantShielded && modelInfo.numLayers < orderedRemotes.length + 2) {
    throw new ClusterError(400, `Cannot run Head-and-Tail split for a ${modelInfo.numLayers}-layer model across ${orderedRemotes.length} helpers (need at least ${orderedRemotes.length + 2} layers)`);
  }
  const useShielded = wantShielded;
  const rawPleIds = Array.isArray(modelInfo.config?.ple_layer_ids) ? modelInfo.config.ple_layer_ids.map(Number).filter(Number.isInteger) : [];
  const earlyPleMax = rawPleIds.filter(pid => pid > 0 && pid <= Math.floor(modelInfo.numLayers / 2)).reduce((m, pid) => Math.max(m, pid), 0);
  const effMinHeadLayers = Math.max(shieldProf.minHeadLayers, earlyPleMax);
  const splitOpts = {
    modelBytes,
    allowRamOffload,
    ...(useShielded ? {
      minHeadLayers: effMinHeadLayers,
      minTailLayers: shieldProf.minTailLayers,
      ...(modelInfo.shardOnly ? { maxLocalLayers: effMinHeadLayers + shieldProf.minTailLayers } : {}),
    } : {}),
  };
  const shieldedPlan = useShielded ? computeShieldedLayerSplits(modelInfo.numLayers, profiles, splitOpts) : null;
  if (shieldedPlan && rawPleIds.length) {
    const remotePle = rawPleIds.find(pid => shieldedPlan.middles.some(m => pid >= m.start_layer && pid < m.end_layer));
    if (remotePle !== undefined) {
      throw new ClusterError(400, `Model requires per-layer token embeddings at layer ${remotePle}, which would fall on a remote helper; run locally or use All-Cloud mode with trusted helpers`);
    }
  }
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

// Compute contiguous [start_layer, end_layer) assignments across N stages proportional to each
// stage's effective compute weight (memory bandwidth), while strictly respecting per-GPU VRAM caps
// whenever `modelBytes` is known so a fast 24 GB GPU (e.g. RTX 3090) never OOMs next to a 128 GB Mac!
export function computeLayerSplits(numLayers, stageProfiles, explicitSplitLayer = 0, { modelBytes = 0, allowRamOffload = false } = {}) {
  const n = stageProfiles.length;
  if (!Number.isInteger(numLayers) || numLayers < 1) throw new Error('numLayers must be a positive integer');
  if (n < 1) throw new Error('At least one stage is required');
  if (n === 1) return [{ start_layer: 0, end_layer: numLayers }];
  if (n > numLayers) throw new Error(`Cannot split ${numLayers} layers across ${n} stages`);

  // Optional manual split for Stage 0 (works for 2-stage and multi-helper swarms alike).
  if (Number.isInteger(explicitSplitLayer) && explicitSplitLayer >= 1 && explicitSplitLayer <= numLayers - (n - 1)) {
    if (n === 2) {
      return [
        { start_layer: 0, end_layer: explicitSplitLayer },
        { start_layer: explicitSplitLayer, end_layer: numLayers },
      ];
    }
    const remLayers = numLayers - explicitSplitLayer;
    const remBytes = modelBytes > 0 ? Math.round(modelBytes * (remLayers / numLayers)) : 0;
    const rest = computeLayerSplits(remLayers, stageProfiles.slice(1), 0, { modelBytes: remBytes, allowRamOffload });
    return [
      { start_layer: 0, end_layer: explicitSplitLayer },
      ...rest.map(r => ({ start_layer: r.start_layer + explicitSplitLayer, end_layer: r.end_layer + explicitSplitLayer })),
    ];
  }

  // Weight each stage by empirically measured GPU memory bandwidth (`measured_gbps`) first,
  // falling back to static `bandwidth_gbps` then `vram_mb`, with headroom discounts for
  // Stage 0 (embed_tokens) and the final stage (lm_head + optional MTP/EAGLE-3 head).
  const weights = stageProfiles.map((p, idx) => {
    const measured = Number(p?.measured_gbps) > 0 ? Number(p.measured_gbps) : 0;
    const bw = measured > 0 ? measured : (Number(p?.bandwidth_gbps) > 0 ? Number(p.bandwidth_gbps) : 0);
    const vram = Number(p?.vram_mb) > 0 ? Number(p.vram_mb) : 0;
    const base = bw > 0 ? bw : (vram > 0 ? vram / 100 : 100);
    const endFactor = idx === n - 1 ? 0.88 : (idx === 0 ? 0.95 : 1.0);
    return Math.max(1, base * endFactor);
  });

  // Optional VRAM-safe per-stage layer caps (keeping 15% headroom for KV cache & activations,
  // plus extra headroom on the final stage for lm_head + MTP head + cuBLAS workspaces).
  const bytesPerLayer = modelBytes > 0 ? modelBytes / numLayers : 0;
  let caps = stageProfiles.map(() => numLayers);
  if (bytesPerLayer > 0 && stageProfiles.every(p => Number(p?.vram_mb) > 0)) {
    const strictCaps = stageProfiles.map((p, idx) => {
      const usableFrac = idx === n - 1 ? 0.78 : 0.85;
      return Math.max(1, Math.floor((Number(p.vram_mb) * usableFrac * 1024 * 1024) / bytesPerLayer));
    });
    const baseCaps = stageProfiles.map(p => Math.max(1, Math.floor((Number(p.vram_mb) * 0.85 * 1024 * 1024) / bytesPerLayer)));
    if (strictCaps.reduce((a, b) => a + b, 0) >= numLayers) {
      caps = strictCaps;
    } else if (baseCaps.reduce((a, b) => a + b, 0) >= numLayers) {
      caps = baseCaps;
    } else if (allowRamOffload) {
      const offloadCaps = stageProfiles.map(p => {
        const vramMb = Number(p.vram_mb) * 0.85;
        const ramMb = p?.ram_offload !== false && Number(p?.ram_mb) > 0 ? Number(p.ram_mb) * 0.75 : 0;
        return Math.max(1, Math.floor(((vramMb + ramMb) * 1024 * 1024) / bytesPerLayer));
      });
      if (offloadCaps.reduce((a, b) => a + b, 0) >= numLayers) caps = offloadCaps;
    }
  }

  // Water-filling: reserve 1 layer per stage first, then allocate remaining layers by bandwidth
  // without exceeding any GPU's VRAM cap.
  const counts = new Array(n).fill(1);
  let left = numLayers - n;
  while (left > 0) {
    const eligible = [];
    for (let i = 0; i < n; i++) {
      if (counts[i] < caps[i]) eligible.push(i);
    }
    if (!eligible.length) break;
    const wSum = eligible.reduce((s, i) => s + weights[i], 0);
    let added = 0;
    const remainders = [];
    for (const i of eligible) {
      const share = (weights[i] / wSum) * left;
      const room = caps[i] - counts[i];
      const give = Math.min(room, Math.floor(share));
      counts[i] += give;
      added += give;
      if (counts[i] < caps[i]) remainders.push({ idx: i, frac: share - Math.floor(share), weight: weights[i] });
    }
    left -= added;
    if (left > 0 && added === 0) {
      remainders.sort((a, b) => b.frac - a.frac || b.weight - a.weight);
      for (const r of remainders) {
        if (left <= 0) break;
        if (counts[r.idx] < caps[r.idx]) {
          counts[r.idx]++;
          left--;
        }
      }
    }
  }

  const splits = [];
  let cursor = 0;
  for (const count of counts) {
    splits.push({ start_layer: cursor, end_layer: cursor + count });
    cursor += count;
  }
  return splits;
}

// Head-and-Tail Shielded layer split: keeps BOTH the opening layers + embed_tokens AND the closing
// layers + lm_head + sampling on the requester's local Head device, while remote helpers only run
// middle transformer layers (so remote peers NEVER receive plaintext prompts or output tokens!).
// Returns `{ head: { start_layer, end_layer }, middles: [{ start_layer, end_layer }...], tail: { start_layer, end_layer } }`.
export interface ShieldedSplitOptions {
  minHeadLayers?: number;
  minTailLayers?: number;
  maxLocalLayers?: number;
  modelBytes?: number;
  allowRamOffload?: boolean;
}

export function computeShieldedLayerSplits(numLayers, stageProfiles, opts: ShieldedSplitOptions = {}) {
  const n = stageProfiles.length;
  if (!Number.isInteger(numLayers) || numLayers < 3) {
    throw new Error('Shielded Head-and-Tail mode requires at least 3 layers');
  }
  if (n < 2) throw new Error('Shielded mode requires Head plus at least 1 remote helper');
  if (n + 1 > numLayers) {
    throw new Error(`Cannot shield-split ${numLayers} layers across Head+Tail and ${n - 1} helpers`);
  }

  // First compute total layer budget per machine using empirical bandwidth + VRAM-safe caps.
  const baseSplits = computeLayerSplits(numLayers, stageProfiles, 0, opts);
  const counts = baseSplits.map(s => s.end_layer - s.start_layer);
  // Ensure Head has at least `minHead + minTail` layers (fail closed if the model cannot fit them).
  const minHeadReq = Math.max(1, Number(opts.minHeadLayers) || 1);
  const minTailReq = Math.max(1, Number(opts.minTailLayers) || 1);
  const maxHeadPossible = numLayers - (n - 1);
  const targetLocalMin = minHeadReq + minTailReq;
  if (targetLocalMin > maxHeadPossible) {
    throw new Error(`Cannot fit ${minHeadReq} local head + ${minTailReq} local tail layers in a ${numLayers}-layer model with ${n - 1} helper(s)`);
  }
  while (counts[0] < targetLocalMin) {
    let donor = -1;
    let bestSpare = 1;
    for (let i = 1; i < n; i++) {
      if (counts[i] > bestSpare) {
        bestSpare = counts[i];
        donor = i;
      }
    }
    if (donor < 0) break;
    counts[donor] -= 1;
    counts[0] += 1;
  }
  if (counts[0] < targetLocalMin) {
    throw new Error(`Insufficient local layer budget (${counts[0]} < ${targetLocalMin}) for Head-and-Tail split`);
  }
  // When Head is downloading shards remotely over a residential WAN (`maxLocalLayers`), keep Head+Tail
  // lean at the privacy shield floor whenever remote helpers have VRAM headroom to absorb the rest.
  const maxLocalReq = Number(opts.maxLocalLayers) || 0;
  if (maxLocalReq > 0 && counts[0] > Math.max(targetLocalMin, maxLocalReq)) {
    const modelBytes = Number(opts.modelBytes) || 0;
    const bytesPerLayer = modelBytes > 0 ? modelBytes / numLayers : 0;
    const remoteCaps = stageProfiles.map((p, i) => {
      if (i === 0) return counts[0];
      const vramMb = Number(p?.vram_mb) || 0;
      if (bytesPerLayer > 0 && vramMb > 0) {
        return Math.max(1, Math.floor((vramMb * 1024 * 1024 * 0.85) / bytesPerLayer));
      }
      return numLayers;
    });
    const targetMax = Math.max(targetLocalMin, maxLocalReq);
    while (counts[0] > targetMax) {
      let receiver = -1;
      let mostHeadroom = 0;
      for (let i = 1; i < n; i++) {
        const headroom = remoteCaps[i] - counts[i];
        if (headroom > mostHeadroom) {
          mostHeadroom = headroom;
          receiver = i;
        }
      }
      if (receiver < 0) break;
      counts[0] -= 1;
      counts[receiver] += 1;
    }
  }
  const headCount = Math.min(counts[0] - 1, Math.max(minHeadReq, Math.floor(counts[0] / 2)));
  const tailCount = counts[0] - headCount;

  const head = { start_layer: 0, end_layer: headCount };
  const middles = [];
  let cursor = headCount;
  for (let i = 1; i < n; i++) {
    middles.push({ start_layer: cursor, end_layer: cursor + counts[i] });
    cursor += counts[i];
  }
  const tail = { start_layer: cursor, end_layer: cursor + tailCount };
  return { head, middles, tail };
}

// Exact layer × speed swarm ratio split across all peers hosting layers of a pipeline.
// Combines multiple stages owned by the same peer (e.g. Head + Tail in shielded mode), weights
// each stage by `layers * clamp(sqrt(speed_gbps / mean_speed), 0.5, 2.0)` when speeds are known,
// and guarantees `sum(share_bps) === 10000` (100.00%) with zero rounding drift.
export function computePayoutShares(stages) {
  const valid = [];
  for (const s of stages) {
    const layers = Math.max(0, Number(s.end_layer) - Number(s.start_layer));
    if (!layers || !s.peer_id) continue;
    const speed = Number(s.measured_gbps || s.bandwidth_gbps || 0);
    valid.push({ peer_id: s.peer_id, layers, speed: Number.isFinite(speed) && speed > 0 ? speed : 0 });
  }
  if (!valid.length) return [];
  const allHaveSpeed = valid.every(v => v.speed > 0);
  const meanSpeed = allHaveSpeed ? valid.reduce((sum, v) => sum + v.speed, 0) / valid.length : 0;

  const byPeer = new Map();
  let totalWeight = 0;
  for (const v of valid) {
    const speedFactor = allHaveSpeed && meanSpeed > 0
      ? Math.max(0.5, Math.min(2.0, Math.sqrt(v.speed / meanSpeed)))
      : 1;
    const weight = v.layers * speedFactor;
    const cur = byPeer.get(v.peer_id) ?? { layers: 0, weight: 0, speedSum: 0, speedCount: 0 };
    cur.layers += v.layers;
    cur.weight += weight;
    if (v.speed > 0) {
      cur.speedSum += v.speed;
      cur.speedCount += 1;
    }
    byPeer.set(v.peer_id, cur);
    totalWeight += weight;
  }
  if (!totalWeight) return [];
  const entries = [...byPeer.entries()].map(([peer_id, info]) => {
    const exact = (info.weight * 10000) / totalWeight;
    return {
      peer_id,
      layers: info.layers,
      speed_gbps: info.speedCount ? Number((info.speedSum / info.speedCount).toFixed(1)) : 0,
      bps: Math.floor(exact),
      frac: exact - Math.floor(exact),
    };
  });
  let rem = 10000 - entries.reduce((sum, e) => sum + e.bps, 0);
  const byRem = [...entries].sort((a, b) => b.frac - a.frac || b.layers - a.layers);
  for (let i = 0; i < rem; i++) byRem[i].bps += 1;
  return entries.map(({ peer_id, layers, speed_gbps, bps }) => ({
    peer_id,
    layers,
    speed_gbps,
    share_bps: bps,
    share_pct: Number((bps / 100).toFixed(2)),
  }));
}

// Partitions available helpers into parallel replicas when more GPUs are attached than needed
// to hold one copy of the model — preventing unnecessary serial WAN hops so aggregate tok/s
// scales monotonically as compute is added.
// Returns an array of helper groups, e.g. `[[h1], [h2]]` (2 parallel 2-stage replicas) vs `[[h1, h2]]` (1 3-stage pipeline).
export function planReplicas(helpers, stagesPerReplica = 0) {
  if (!helpers.length) return [];
  // stagesPerReplica includes Stage 0 on head, so each replica uses `helpersPerReplica = stagesPerReplica - 1` remote helpers.
  const perReplica = Number.isInteger(stagesPerReplica) && stagesPerReplica >= 2 ? stagesPerReplica - 1 : helpers.length;
  if (perReplica >= helpers.length) return [[...helpers]];
  const groups = [];
  for (let i = 0; i + perReplica <= helpers.length; i += perReplica) {
    groups.push(helpers.slice(i, i + perReplica));
  }
  return groups;
}
