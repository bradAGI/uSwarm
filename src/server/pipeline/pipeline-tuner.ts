// Self-optimizing performance tuner for Sidecar's multi-peer Pipeline Cluster.
// Maximizes tok/sec across heterogeneous hardware (Apple Metal / NVIDIA CUDA / AMD ROCm / CPU)
// and arbitrary network locations (0.5 ms LAN, 10 ms Metro, 30 ms Regional, 80+ ms Cross-Country).
//
// Pure functions + stateful per-replica runtime tuner:
//   1. `orderStagesByRtt(helpersWithRtt)` — orders remote stages by ascending measured iroh RTT
//      to minimize ring latency and avoid straggler hops.
//   2. `effectiveComputeWeight(profile)` — prefers real empirically measured GPU memory bandwidth
//      (`measured_gbps` from the 15 ms worker micro-bench) over static device guesses.
//   3. `optimalSpeculativeK({ ringRttMs, draftMsPerTok, verifyBaseMs, verifyPerTokMs, acceptRate })`
//      — picks exact k* in {0, 2, 3, 4, 5, 6, 8, 10} maximizing expected tok/s under current RTT & GPU timings.
//   4. `selectWireDtype({ mode, seqLen, hiddenSize, linkMbps })` — picks lossless BF16 vs MXFP8
//      based on exact wire transfer time vs link speed.
//   5. `selectPrefillChunkSize({ linkMbps, hiddenSize })` — picks chunk size minimizing TTFT across
//      slow home uploads vs 1 Gbps fiber vs 10GbE LAN.

const CANDIDATE_KS = [0, 2, 3, 4, 5, 6, 8, 10];
// Switch from lossless BF16 to MXFP8 whenever BF16 wire transfer would exceed 0.6 ms on the measured link.
const MXFP8_THRESHOLD_MS = 0.6;

// Effective memory bandwidth (GB/s) for proportional layer weighting: prefers empirical probe.
export function effectiveBandwidthGbps(profile) {
  const measured = Number(profile?.measured_gbps);
  if (Number.isFinite(measured) && measured > 0) return measured;
  const est = Number(profile?.bandwidth_gbps);
  if (Number.isFinite(est) && est > 0) return est;
  const vram = Number(profile?.vram_mb);
  return Number.isFinite(vram) && vram > 0 ? Math.max(20, vram / 100) : 100;
}

// Orders helpers by ascending measured RTT (with highest bandwidth breaking ties) so the pipeline
// enters closest low-latency nodes first and minimizes total ring latency.
export function orderHelpersByRtt(helperProfiles) {
  return [...helperProfiles].sort((a, b) => {
    const rttDiff = (a.rttMs ?? Infinity) - (b.rttMs ?? Infinity);
    if (Math.abs(rttDiff) > 2) return rttDiff;
    return effectiveBandwidthGbps(b.info) - effectiveBandwidthGbps(a.info);
  });
}

function ipPrefix16(host) {
  if (!host || typeof host !== 'string') return null;
  const m = /^(\d+\.\d+)\.\d+\.\d+$/.exec(host.trim());
  return m ? m[1] : null;
}

// Estimates one-way-scaled RTT between two remote helpers when pairwise ping data isn't available.
export function estimatePairwiseRttMs(a, b, pairwiseRtt = null) {
  if (!a || !b) return 20;
  if (a.peerId && b.peerId && pairwiseRtt) {
    const direct = pairwiseRtt instanceof Map
      ? (pairwiseRtt.get(a.peerId)?.get?.(b.peerId) ?? pairwiseRtt.get(`${a.peerId}:${b.peerId}`) ?? pairwiseRtt.get(`${b.peerId}:${a.peerId}`))
      : (pairwiseRtt[a.peerId]?.[b.peerId] ?? pairwiseRtt[`${a.peerId}:${b.peerId}`] ?? pairwiseRtt[`${b.peerId}:${a.peerId}`]);
    if (Number.isFinite(direct) && direct >= 0) return direct;
  }
  const hostA = a.host || a.hosts?.[0] || null;
  const hostB = b.host || b.hosts?.[0] || null;
  if (hostA && hostB && hostA === hostB) return 0.5;
  const pA = ipPrefix16(hostA);
  const pB = ipPrefix16(hostB);
  if (pA && pB && pA === pB) return 1.5;
  const rA = Number.isFinite(a.rttMs) ? a.rttMs : 30;
  const rB = Number.isFinite(b.rttMs) ? b.rttMs : 30;
  // Triangle-inequality midpoint: nodes at similar RTT from Head in different regions still pay ~0.5*(rA+rB),
  // while nodes on the same coast/continent pay closer to |rA - rB| + small floor.
  return Math.max(1.0, Math.abs(rA - rB) + 0.35 * Math.min(rA, rB));
}

// Total closed-ring RTT (Head -> seq[0] -> seq[1] -> ... -> seq[k-1] -> Head).
// Each directed hop pays ~0.5 * pair_rtt; returning to Head completes the loop.
export function ringCycleRttMs(orderedHelpers, pairwiseRtt = null) {
  if (!orderedHelpers.length) return 0;
  if (orderedHelpers.length === 1) return Number.isFinite(orderedHelpers[0].rttMs) ? orderedHelpers[0].rttMs : 20;
  let total = 0.5 * (Number.isFinite(orderedHelpers[0].rttMs) ? orderedHelpers[0].rttMs : 20);
  for (let i = 0; i < orderedHelpers.length - 1; i++) {
    total += 0.5 * estimatePairwiseRttMs(orderedHelpers[i], orderedHelpers[i + 1], pairwiseRtt);
  }
  total += 0.5 * (Number.isFinite(orderedHelpers.at(-1).rttMs) ? orderedHelpers.at(-1).rttMs : 20);
  return Number(total.toFixed(2));
}

// Shortest Hamiltonian cycle (TSP) over Head -> helpers -> Head to eliminate cross-region zig-zags.
// Exact permutation search for k <= 7 (<= 5040 permutations, < 1 ms); nearest-neighbor + 2-opt above.
export function orderHelpersByRingTsp(helperProfiles, pairwiseRtt = null) {
  const n = helperProfiles.length;
  if (n <= 1) return [...helperProfiles];
  const base = orderHelpersByRtt(helperProfiles);
  if (n === 2) {
    // Compare both directions (same cycle cost if symmetric, prefer closer/faster first).
    const fwd = ringCycleRttMs([base[0], base[1]], pairwiseRtt);
    const rev = ringCycleRttMs([base[1], base[0]], pairwiseRtt);
    return rev + 0.2 < fwd ? [base[1], base[0]] : [base[0], base[1]];
  }
  if (n <= 7) {
    let bestOrder = base;
    let bestCost = ringCycleRttMs(base, pairwiseRtt);
    const arr = [...base];
    const used = new Array(n).fill(false);
    const cur = [];
    const dfs = () => {
      if (cur.length === n) {
        const c = ringCycleRttMs(cur, pairwiseRtt);
        if (c < bestCost - 0.05) {
          bestCost = c;
          bestOrder = [...cur];
        }
        return;
      }
      for (let i = 0; i < n; i++) {
        if (used[i]) continue;
        used[i] = true;
        cur.push(arr[i]);
        dfs();
        cur.pop();
        used[i] = false;
      }
    };
    dfs();
    return bestOrder;
  }
  // Greedy nearest-neighbor + 2-opt for large rings (n > 7)
  const remaining = [...base];
  const route = [remaining.shift()];
  while (remaining.length) {
    const last = route.at(-1);
    let bestIdx = 0;
    let bestD = Infinity;
    for (let i = 0; i < remaining.length; i++) {
      const d = estimatePairwiseRttMs(last, remaining[i], pairwiseRtt);
      if (d < bestD) { bestD = d; bestIdx = i; }
    }
    route.push(remaining.splice(bestIdx, 1)[0]);
  }
  let improved = true;
  while (improved) {
    improved = false;
    let curCost = ringCycleRttMs(route, pairwiseRtt);
    for (let i = 0; i < route.length - 1; i++) {
      for (let j = i + 1; j < route.length; j++) {
        const cand = [...route.slice(0, i), ...route.slice(i, j + 1).reverse(), ...route.slice(j + 1)];
        const c = ringCycleRttMs(cand, pairwiseRtt);
        if (c < curCost - 0.05) {
          route.splice(0, route.length, ...cand);
          curCost = c;
          improved = true;
        }
      }
    }
  }
  return route;
}

// Minimum-hop greedy peer packer:
// 1. If Head alone holds the model safely (`bypass: 'local-single-node'`), return 0 remote hops!
// 2. Otherwise pick the FEWEST helpers (k = 1..maxHelpers) whose usable VRAM + Head's usable VRAM
//    fits `modelBytes * kvHeadroom`, minimizing closed-ring TSP RTT (ties broken by aggregate GB/s).
// 3. Remaining helpers are returned as `standby` for instant failover without adding WAN hops.
export interface MinHopOptions {
  headInfo?: Record<string, any> | null;
  helperProfiles?: any[];
  modelBytes?: number;
  headSafetyFactor?: number;
  helperSafetyFactor?: number;
  kvHeadroom?: number;
  maxHelpers?: number;
  pairwiseRtt?: any;
}

export function selectMinHopHelpers({
  headInfo,
  helperProfiles = [],
  modelBytes = 0,
  headSafetyFactor = 0.80,
  helperSafetyFactor = 0.85,
  kvHeadroom = 1.05,
  maxHelpers = 4,
  pairwiseRtt = null,
}: MinHopOptions = {}) {
  const usableBytes = (info, factor) => {
    const mb = Number(info?.vram_mb);
    return Number.isFinite(mb) && mb > 0 ? mb * 1024 * 1024 * factor : 0;
  };
  const headCap = usableBytes(headInfo, headSafetyFactor);
  const needed = modelBytes > 0 ? modelBytes * kvHeadroom : 0;
  const pool = [...helperProfiles];

  if (needed > 0 && headCap >= needed) {
    return { selected: [], standby: pool, ringRttMs: 0, bypass: 'local-single-node' };
  }
  if (!pool.length) {
    return { selected: [], standby: [], ringRttMs: 0, bypass: null };
  }
  if (needed <= 0) {
    const ordered = orderHelpersByRingTsp(pool.slice(0, maxHelpers), pairwiseRtt);
    return {
      selected: ordered,
      standby: pool.slice(maxHelpers),
      ringRttMs: ringCycleRttMs(ordered, pairwiseRtt),
      bypass: null,
    };
  }

  // Evaluate subsets by ascending hop count k = 1..min(maxHelpers, pool.length)
  // so we NEVER add a 3rd or 4th WAN hop when 1 or 2 bigger/closer peers already fit!
  const capped = pool.slice(0, Math.min(pool.length, 10));
  const maxK = Math.min(maxHelpers, capped.length);
  for (let k = 1; k <= maxK; k++) {
    let bestSubset = null;
    let bestRtt = Infinity;
    let bestBw = -1;

    const comb = [];
    const pick = (start, vramSum) => {
      if (comb.length === k) {
        if (headCap + vramSum < needed) return;
        const ordered = orderHelpersByRingTsp(comb, pairwiseRtt);
        const rtt = ringCycleRttMs(ordered, pairwiseRtt);
        const bw = ordered.reduce((s, h) => s + effectiveBandwidthGbps(h.info), 0);
        if (rtt < bestRtt - 0.5 || (Math.abs(rtt - bestRtt) <= 0.5 && bw > bestBw)) {
          bestRtt = rtt;
          bestBw = bw;
          bestSubset = ordered;
        }
        return;
      }
      for (let i = start; i <= capped.length - (k - comb.length); i++) {
        comb.push(capped[i]);
        pick(i + 1, vramSum + usableBytes(capped[i].info, helperSafetyFactor));
        comb.pop();
      }
    };
    pick(0, 0);

    if (bestSubset) {
      const chosenIds = new Set(bestSubset.map(h => h.peerId));
      const standby = pool.filter(h => !chosenIds.has(h.peerId));
      return { selected: bestSubset, standby, ringRttMs: bestRtt, bypass: null };
    }
  }

  // No subset fits all weights (e.g. needs INT4/offload): pack biggest-VRAM / lowest-RTT up to maxHelpers
  const ranked = [...pool].sort((a, b) => {
    const vDiff = usableBytes(b.info, helperSafetyFactor) - usableBytes(a.info, helperSafetyFactor);
    if (Math.abs(vDiff) > 2 * 1024 ** 3) return vDiff;
    return (a.rttMs ?? Infinity) - (b.rttMs ?? Infinity);
  });
  const selected = orderHelpersByRingTsp(ranked.slice(0, maxHelpers), pairwiseRtt);
  const chosenIds = new Set(selected.map(h => h.peerId));
  return {
    selected,
    standby: pool.filter(h => !chosenIds.has(h.peerId)),
    ringRttMs: ringCycleRttMs(selected, pairwiseRtt),
    bypass: null,
  };
}

// Adaptive EAGLE-3 / Native MTP speculative tree geometry tuned to live ring RTT & accept rate.
// Verifying 12-20 tree tokens in ONE forward pass costs ~0 extra WAN hops and nearly identical GPU
// time in the memory-bandwidth-bound regime while multiplying accepted tokens/RTT by 2.5x-3.5x on WAN!
export function optimalSpeculativeTree({
  ringRttMs = 0,
  acceptRate = 0.7,
  maxNodes = 20,
} = {}) {
  const cap = Math.max(4, Math.min(32, Math.floor(maxNodes)));
  if (ringRttMs >= 25) {
    // Regional / cross-country WAN: wide & deep tree to maximize tokens per RTT!
    const width = acceptRate >= 0.78 ? 3 : 4;
    const depth = acceptRate >= 0.78 ? 6 : 5;
    return { width, depth, max_nodes: Math.min(cap, 20) };
  }
  if (ringRttMs >= 6) {
    // Metro WAN: medium branching tree
    return { width: 3, depth: 5, max_nodes: Math.min(cap, 14) };
  }
  // LAN: compact tree so draft overhead stays < 0.8 ms
  return { width: 2, depth: 4, max_nodes: Math.min(cap, 8) };
}

// Expected accepted tokens per speculative verification pass for draft length k and geometric
// per-token acceptance probability `a`:
//   E[tokens] = 1 + sum_{i=1..k} a^i = (1 - a^(k+1)) / (1 - a)   (or k + 1 when a == 1)
export function expectedSpecTokens(k, acceptRate) {
  if (k <= 0) return 1;
  const a = Math.max(0, Math.min(1, acceptRate));
  if (a >= 0.9999) return k + 1;
  return (1 - Math.pow(a, k + 1)) / (1 - a);
}

// Closed-form optimizer choosing k* that maximizes expected single-user tok/s for the exact
// measured (ringRttMs, draftMsPerTok, verifyBaseMs, verifyPerTokMs, acceptRate).
export function optimalSpeculativeK({
  ringRttMs = 0,
  draftMsPerTok = 1.5,
  verifyBaseMs = 5,
  verifyPerTokMs = 0.25,
  acceptRate = 0.7,
  maxK = 10,
}) {
  let bestK = 0;
  let bestTps = 0;
  for (const k of CANDIDATE_KS) {
    if (k > maxK) continue;
    const expectedTok = expectedSpecTokens(k, acceptRate);
    // k=0 is plain 1-token decode (no draft overhead, 1-token verify).
    const stepMs = k === 0
      ? Math.max(0.1, verifyBaseMs + ringRttMs)
      : Math.max(0.1, k * draftMsPerTok + verifyBaseMs + k * verifyPerTokMs + ringRttMs);
    const tps = (expectedTok * 1000) / stepMs;
    if (tps > bestTps * 1.03 || (k === 0 && bestTps === 0)) {
      bestTps = tps;
      bestK = k;
    }
  }
  return bestK;
}

// Picks wire activation format (`bf16`, `int8`, `int4`, or `mxfp8`) to maximize speed without unnecessary loss.
// On PyTorch CUDA/ROCm/CPU stages, per-token GPU INT8 is ~47x faster than CPU MXFP8 with identical 50% bandwidth savings.
// Per-group (G=32) INT4 cuts wire payload by 3.56x vs BF16 for slow home uploads or explicit low-bandwidth mode.
export function selectWireDtype({ mode = 'auto', seqLen = 1, hiddenSize = 1024, linkMbps = 180, preferInt8 = false, allowInt4 = false }) {
  if (mode === 'bf16' || mode === 'mxfp8' || mode === 'int8' || mode === 'int4') {
    if (mode === 'int4' && hiddenSize % 32 !== 0) return preferInt8 ? 'int8' : 'bf16';
    return mode;
  }
  const compact = preferInt8 ? 'int8' : 'mxfp8';
  // MXFP8 requires hidden_size divisible by 32; per-token INT8 works on any hidden_size.
  if (compact === 'mxfp8' && hiddenSize % 32 !== 0) return 'bf16';
  const effectiveMbps = Math.max(5, linkMbps);
  // On slow residential uploads (< 40 Mbps) with multi-token bursts, OR wide mHC activations (>= 4096)
  // during multi-token prefill (seqLen >= 8), drop to per-group INT4 (2x smaller than INT8, 3.56x vs BF16).
  if (allowInt4 && hiddenSize % 32 === 0 && ((seqLen >= 4 && effectiveMbps <= 40) || (seqLen >= 8 && hiddenSize >= 4096))) {
    return 'int4';
  }
  // Always use compact 8-bit on multi-position prefill/verify/batch frames (halves transfer & marshaling time).
  if (seqLen > 1) return compact;
  // For single-token decode: use lossless BF16 unless transfer time on this link exceeds 0.6 ms
  // (e.g., 70B+ hidden_size >= 8192 over slow home upload or iroh 1.2.0 bridge).
  const bf16Bits = seqLen * hiddenSize * 16;
  const transferMs = bf16Bits / (effectiveMbps * 1000);
  return transferMs > MXFP8_THRESHOLD_MS ? compact : 'bf16';
}

// Adaptive prefill chunk size minimizing time-to-first-token (TTFT) across link speeds.
export function selectPrefillChunkSize({ linkMbps = 180, hiddenSize = 1024 }) {
  // Target ~15-25 ms wire transfer per prefill micro-chunk so downstream stages overlap quickly.
  const mxfp8BitsPerTok = hiddenSize * 8.25;
  const targetBits = Math.max(5, linkMbps) * 1000 * 20; // 20 ms budget
  const raw = Math.floor(targetBits / Math.max(1, mxfp8BitsPerTok));
  if (raw <= 128) return 128;
  if (raw <= 256) return 256;
  if (raw <= 512) return 512;
  return 1024;
}

// 2D Hybrid TP x PP topology planner:
// Groups ultra-low-latency local peers (Thunderbolt 4/5 / JACCL / NVLink / 100GbE: rttMs <= 0.4ms
// & same backend supporting TP) into local Tensor-Parallel "super-stages" (for monotonic single-user
// speedup!), while Pipeline-Parallelizing across higher-latency LAN/WAN peers.
export function planHybridTopology(nodes) {
  // nodes: [{ peerId, rttMs, linkMbps, info: { backend, supports_tp, measured_gbps, vram_mb } }]
  const superStages = [];
  const used = new Set();
  for (let i = 0; i < nodes.length; i++) {
    if (used.has(i)) continue;
    const base = nodes[i];
    const group = [base];
    used.add(i);
    if (base.info?.supports_tp) {
      for (let j = i + 1; j < nodes.length; j++) {
        if (used.has(j)) continue;
        const cand = nodes[j];
        const sameBackend = cand.info?.backend === base.info?.backend;
        const ultraFastLink = (cand.rttMs ?? Infinity) <= 0.4 && (cand.linkMbps ?? 0) >= 10_000;
        if (sameBackend && cand.info?.supports_tp && ultraFastLink && group.length < 4) {
          group.push(cand);
          used.add(j);
        }
      }
    }
    const combinedBw = group.reduce((s, n) => s + effectiveBandwidthGbps(n.info), 0);
    const combinedVram = group.reduce((s, n) => s + Number(n.info?.vram_mb || 8192), 0);
    superStages.push({
      mode: group.length > 1 ? 'tp' : 'pp',
      tp_size: group.length,
      members: group,
      effective_gbps: Number(combinedBw.toFixed(1)),
      vram_mb: combinedVram,
      rttMs: Math.max(...group.map(n => n.rttMs ?? 0)),
    });
  }
  return superStages;
}

// Online runtime tuner tracked per PipelineReplica using exponential moving averages (EMA).
// Optimal overlapping micro-batch pipeline depth D to saturate WAN links:
// D = clamp(ceil(ringRttMs / stageMs) + 1, 2, 6), bounded by activeUsers / 2 so each lane has >= 2 users.
export function recommendedMicrobatchDepth({
  ringRttMs = 0,
  stageMs = 25,
  activeUsers = 1,
  stageCount = 1,
  maxDepth = 6,
} = {}) {
  if (stageCount < 2 || activeUsers < 4 || ringRttMs < 6) return 1;
  const effStage = Math.max(8, Number(stageMs) || 25);
  const target = Math.ceil(ringRttMs / effStage) + 1;
  const byUsers = Math.max(2, Math.floor(activeUsers / 2));
  return Math.max(2, Math.min(maxDepth, byUsers, Math.max(stageCount, target)));
}

export class PipelineTuner {
  #ringRttMs;
  #linkMbps;
  #draftMsPerTok = 1.5;
  #verifyBaseMs = 5.0;
  #verifyPerTokMs = 0.25;
  #acceptRate = 0.72;
  #specSamples = 0;

  constructor({ initialRttMs = 1, initialLinkMbps = 180 } = {}) {
    this.#ringRttMs = Math.max(0.2, initialRttMs);
    this.#linkMbps = Math.max(10, initialLinkMbps);
  }

  recordPlainStep({ totalMs, payloadBytes = 0, computeHintMs = null }) {
    const alpha = 0.2;
    if (computeHintMs !== null && computeHintMs >= 0) {
      this.#verifyBaseMs = (1 - alpha) * this.#verifyBaseMs + alpha * computeHintMs;
      const netMs = Math.max(0.1, totalMs - computeHintMs);
      this.#ringRttMs = (1 - alpha) * this.#ringRttMs + alpha * netMs;
    } else {
      // Split conservatively between compute and RTT when stage timings aren't broken out.
      this.#verifyBaseMs = (1 - alpha) * this.#verifyBaseMs + alpha * (totalMs * 0.65);
      this.#ringRttMs = (1 - alpha) * this.#ringRttMs + alpha * (totalMs * 0.35);
    }
    if (payloadBytes >= 8192 && totalMs > 0.5) {
      const mbps = (payloadBytes * 8) / (totalMs * 1000);
      if (mbps > 5 && mbps < 100_000) {
        this.#linkMbps = (1 - 0.15) * this.#linkMbps + 0.15 * mbps;
      }
    }
  }

  recordSpecStep({ k, accepted, draftMs, verifyTotalMs, payloadBytes = 0 }) {
    if (k <= 0) return;
    const alpha = 0.25;
    const obsRate = accepted / k;
    this.#acceptRate = this.#specSamples === 0 ? obsRate : (1 - alpha) * this.#acceptRate + alpha * obsRate;
    this.#specSamples++;
    if (draftMs > 0) {
      this.#draftMsPerTok = (1 - alpha) * this.#draftMsPerTok + alpha * (draftMs / k);
    }
    if (verifyTotalMs > 0) {
      const extraPerTok = Math.max(0.05, (verifyTotalMs - this.#verifyBaseMs - this.#ringRttMs) / k);
      this.#verifyPerTokMs = (1 - alpha) * this.#verifyPerTokMs + alpha * extraPerTok;
    }
    if (payloadBytes >= 8192 && verifyTotalMs > 0.5) {
      const mbps = (payloadBytes * 8) / (verifyTotalMs * 1000);
      if (mbps > 5 && mbps < 100_000) {
        this.#linkMbps = (1 - 0.15) * this.#linkMbps + 0.15 * mbps;
      }
    }
  }

  chooseSpeculativeK(maxK = 8) {
    // Probe with k=4 on the very first few steps so we observe real acceptRate before deciding to turn off.
    if (this.#specSamples < 2) return Math.min(4, maxK);
    return optimalSpeculativeK({
      ringRttMs: this.#ringRttMs,
      draftMsPerTok: this.#draftMsPerTok,
      verifyBaseMs: this.#verifyBaseMs,
      verifyPerTokMs: this.#verifyPerTokMs,
      acceptRate: this.#acceptRate,
      maxK,
    });
  }

  chooseSpeculativeTree(maxNodes = 20) {
    return optimalSpeculativeTree({
      ringRttMs: this.#ringRttMs,
      acceptRate: this.#specSamples > 0 ? this.#acceptRate : 0.68,
      maxNodes,
    });
  }

  // Returns true when single-user WAN latency is high enough that firing a double-buffered
  // lookahead frame while the previous speculative frame is in flight hides ~40-50% of RTT.
  shouldAsyncLookahead({ topProb = 1.0, chainLen = 4, hasDraftLookahead = false } = {}) {
    if (this.#ringRttMs < 15) return false;
    if (chainLen < 2) return false;
    if (hasDraftLookahead) {
      // With MTP/EAGLE-3 draft continuation tokens, fire proactively unless accept rate collapsed.
      return this.#specSamples < 2 || this.#acceptRate >= 0.45;
    }
    // N-gram fallback: fire when either draft leaf probability is solid OR recent accept rate is high.
    return topProb >= 0.35 || (this.#specSamples >= 2 && this.#acceptRate >= 0.62);
  }

  chooseWireDtype(mode, seqLen, hiddenSize, { preferInt8 = false, allowInt4 = false } = {}) {
    return selectWireDtype({ mode, seqLen, hiddenSize, linkMbps: this.#linkMbps, preferInt8, allowInt4 });
  }

  choosePrefillChunkSize(hiddenSize) {
    return selectPrefillChunkSize({ linkMbps: this.#linkMbps, hiddenSize });
  }

  chooseMicrobatchDepth(activeUsers, stageCount = 2) {
    const perStageMs = this.#verifyBaseMs / Math.max(1, stageCount);
    return recommendedMicrobatchDepth({
      ringRttMs: this.#ringRttMs,
      stageMs: perStageMs,
      activeUsers,
      stageCount,
    });
  }

  snapshot() {
    return {
      ring_rtt_ms: Number(this.#ringRttMs.toFixed(1)),
      link_mbps: Math.round(this.#linkMbps),
      accept_rate: this.#specSamples > 0 ? Number(this.#acceptRate.toFixed(2)) : null,
      spec_k: this.chooseSpeculativeK(),
      spec_tree: this.chooseSpeculativeTree(),
      microbatch_depth_b16: this.chooseMicrobatchDepth(16, 2),
    };
  }
}
