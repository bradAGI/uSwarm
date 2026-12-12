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

// Picks wire activation format (`bf16`, `int8`, or `mxfp8`) to maximize speed without unnecessary loss.
// On PyTorch CUDA/ROCm/CPU stages, per-token GPU INT8 is ~47x faster than CPU MXFP8 with identical 50% bandwidth savings.
export function selectWireDtype({ mode = 'auto', seqLen = 1, hiddenSize = 1024, linkMbps = 180, preferInt8 = false }) {
  if (mode === 'bf16' || mode === 'mxfp8' || mode === 'int8') return mode;
  const compact = preferInt8 ? 'int8' : 'mxfp8';
  // MXFP8 requires hidden_size divisible by 32; per-token INT8 works on any hidden_size.
  if (compact === 'mxfp8' && hiddenSize % 32 !== 0) return 'bf16';
  // Always use compact 8-bit on multi-position prefill/verify/batch frames (halves transfer & marshaling time).
  if (seqLen > 1) return compact;
  // For single-token decode: use lossless BF16 unless transfer time on this link exceeds 0.6 ms
  // (e.g., 70B+ hidden_size >= 8192 over slow home upload or iroh 1.2.0 bridge).
  const bf16Bits = seqLen * hiddenSize * 16;
  const effectiveMbps = Math.max(5, linkMbps);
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
export class PipelineAutoTuner {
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

  chooseWireDtype(mode, seqLen, hiddenSize, { preferInt8 = false } = {}) {
    return selectWireDtype({ mode, seqLen, hiddenSize, linkMbps: this.#linkMbps, preferInt8 });
  }

  choosePrefillChunkSize(hiddenSize) {
    return selectPrefillChunkSize({ linkMbps: this.#linkMbps, hiddenSize });
  }

  snapshot() {
    return {
      ring_rtt_ms: Number(this.#ringRttMs.toFixed(1)),
      link_mbps: Math.round(this.#linkMbps),
      accept_rate: this.#specSamples > 0 ? Number(this.#acceptRate.toFixed(2)) : null,
      spec_k: this.chooseSpeculativeK(),
    };
  }
}
