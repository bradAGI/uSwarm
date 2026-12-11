# Multi-Peer Pipeline Cluster Architecture

> Design spec & empirical spike findings for serving large models (32B–671B) across multiple heterogeneous Sidecar peers (**Apple Metal**, **NVIDIA CUDA**, **AMD ROCm**) over LAN and WAN.

---

## 1. Why Pipeline Parallelism (and Not `llama.cpp` RPC or Tensor Parallelism)

- **Whole-model peers always win first.** Sidecar routes to a single peer whenever one fits the model. Split inference activates only when no single node holds the model.
- **Why not Tensor Parallelism over WAN:** Requires ~2 all-reduces per transformer layer (~160 network round-trips per token on a 70B model). Great inside a single Thunderbolt/100GbE/NVLink box; unusable over internet ping.
- **Why not `llama.cpp` RPC over WAN:** `rpc-server` is chatty at the tensor-op level, unencrypted, and streams gigabytes of weights across the network at boot. Keep `server/cluster.js` (`llama.cpp` RPC) for trusted LANs.
- **Why Pipeline Parallelism + Speculative Decoding:**
  - Each peer holds contiguous layers (`layers[start:end]`), downloaded directly from `.safetensors` shards (instant boot, zero weight streaming).
  - Only tiny hidden-state activations cross the wire (`8–16 KB/token` for 70B — ~2.6M× smaller than the ~21 GB of weights read locally from VRAM).
  - **Speculative verification (`k=6` draft tokens in one pass)** amortizes WAN ping across ~4–6 tokens per round trip, lifting single-user WAN speed from ~10–15 tok/s to **35–80+ tok/s** on metro/regional fiber.
  - **Monotonic GPU scaling:** Never lengthen a WAN pipeline past the minimum `K` GPUs needed to fit the model. Use additional GPUs for **horizontal replicas** (linear multi-user throughput), **disaggregated prefill**, and **parallel speculative drafting** (lower single-user latency).

---

## 2. Empirical Spike Benchmarks (Apple M5 Max, `Qwen/Qwen3-0.6B`)

All core primitives were prototyped and measured on real weights before writing production code:

### A. Partial-Layer Memory & Cross-Vendor Interop
- **Zero wasted weight RAM:** Lazy shard-selective `safetensors` loading (`mlx_stage.py` ~245 LOC; `torch_stage.py` ~459 LOC) achieved **peak memory == active memory to the byte**:
  - Middle stage (`layers[7:21]`): **-63.1%** active memory on 0.6B (~**48–49%** per stage on 32B–70B where embeddings are <3%).
  - MLX 4-bit Q4 (`group_size=64`): **-82.3%** active memory vs BF16 full model.
  - Peak host RSS on PyTorch dropped **2.84×** (`324 MB` vs Hugging Face `AutoModelForCausalLM`'s `923 MB`).
- **Live Cross-Vendor Handoff (`Apple MLX Stage 0 → PyTorch CUDA/ROCm Stage 1`):**
  - Passed with **0.125 max logit diff** — literally **1 ULP of BF16** (within-vendor split diff = `0.000000`).
  - PyTorch uses the unified `cuda` device API for both NVIDIA CUDA and AMD ROCm (`config._attn_implementation = "sdpa"` dispatches FlashAttention-2 on NVIDIA, Composable Kernel/AOTriton on AMD, and Metal SDPA on Apple).

### B. Speculative Verification (`k=6`) & KV-Cache Rollback
- **MLX (`k=6` vs `k=1`):** Stage 0 took `1.81 ms → 1.89 ms` (**+4.5% wall time for 6× tokens**); 2-process Q4 + MXFP8 + local sampling hit **1,687 eff tok/s** (**5.17×–5.80×** speedup).
- **PyTorch (`StaticStageKVCache` + `torch.compile`):** `9.87 ms → 12.06 ms` (**4.96×** speedup), with O(1) `truncate(new_len)` (`seq_len = new_len`) requiring zero reallocation or graph recompilation.
- **KV rollback verified 100%:** Feeding 6 draft tokens (3 right + 3 wrong), calling `truncate(pos + 3)`, and continuing matched unsplit generation **32/32 tokens** with `0.0` logit drift.

### C. Activation Wire Compression (Outlier Channel Discovery)
- **Do NOT use naive per-token symmetric INT8:** Qwen3 layer-14 has a **10,265× outlier channel** (`ch 35 = 6496.0` vs median `0.63`), crushing naive per-token INT8 to **2/32** greedy match.
- **Winner — Native OCP `MXFP8` (`group_size=32`, E4M3 + E8M0):** **48.4% wire byte reduction** with **32/32 (100%) exact greedy match** (`0.32` step-0 logit diff).
- **Never ship full vocab logits:** Qwen3 (`vocab=151,936`) logits are `304 KB/tok` (`1.82 MB` per `k=6` batch). The final stage must sample locally.

### D. Transport (`@number0/iroh` 1.2.0) & Local IPC
- Actual iroh QUIC loopback wire + crypto latency: **0.16 ms**; opening a secondary bi-stream (`openBi`): **0.11 ms**.
- **Measured bottleneck in `@number0/iroh` 1.2.0:** Its N-API binding requires JS `Array<number>` (`Uint8Array`/`Buffer` throw), capping loopback throughput at **22.6 MB/s (~181 Mbps)** and adding `1.28 ms` @ 8 KB / `10.16 ms` @ 64 KB with `8–53 ms` Node event-loop stalls on large chunks.
- **Pragmatic transport decision:**
  1. **Slice 1 (now):** Use Sidecar's existing authenticated iroh connection with a dedicated secondary `openBi()` binary stream (`setPriority(10)` on control), **capped at 32–64 KB chunks** (keeps event-loop lag ~2 ms; 181 Mbps already exceeds most home WAN uplinks) and pre-allocated `for`-loop conversion (10× faster than `Array.from`).
  2. **Upgrade when available:** Switch to zero-copy `Uint8Array` once upstream `n0-computer/iroh-ffi` PR #282 ships on npm.
  3. **LAN escape hatch (only if needed later):** A tiny standalone Rust `iroh-tensor-proxy` bridging POSIX shared memory (**3.0 µs one-way** up to 98 KB, **21× faster** than UDS) to native Rust `iroh` QUIC streams.

---

## 3. Universal 4-Verb Stage Protocol & Unified Cross-Vendor Pool

Apple Silicon (`mlx`), NVIDIA (`cuda`), AMD (`rocm`), and CPU all participate in **one single unified pool** over the exact same Hugging Face `.safetensors` repository revisions — never split into separate vendor pools:
- **`workers/pipeline/stage_torch.py`** uses zero-memory `meta`-device `AutoModelForCausalLM.from_config()` + selective `safetensors.safe_open`, supporting virtually every Hugging Face CausalLM family automatically — verified bit-exact across **Qwen4 & Qwen4-MoE** (Hyper-Connections `hc_count` + `hyper_connection_mixer` + GatedDeltaNet `linear_attention` + `indexed_attention` + 3D MRoPE + `ple_input_ids`), **Qwen3.5 & Qwen3.5-MoE**, **Qwen3 & Qwen3-MoE**, **Qwen2/2.5**, **Llama 3/4**, **Gemma 2 & Gemma 3**, **Mixtral**, **DeepSeek-V3 MLA+MoE**, and **Phi-3/4** (plus Mistral, Cohere, Olmo2, Granite, StarCoder2, and VLM text backbones).
- **`workers/pipeline/stage_mlx.py`** lazily slices `mlx_lm` models with `strict=True` weight verification, and `stage_server.py --backend auto` transparently falls back to PyTorch MPS on Apple Silicon for any exotic checkpoint layout — guaranteeing 100% unified pool compatibility across all hardware.

Every backend runs as an owned child process speaking 4 verbs over Unix socket:

```text
open(model_dir, start_layer, end_layer, dtype, max_seq_len)
forward(session_id, shm_in, seq_len, pos_offset, truncate_to?, draft_spec?) -> shm_out | sample_result
truncate(session_id, new_len)
close(session_id)
```

### Wire Rules
- **Select dtype by frame size (negotiated at session open):**
  - Single-token decode (`seq_len == 1`): raw **BF16** (`uint16` bit-view — tiny, lossless, zero extra Metal dispatch).
  - Multi-position frames (`seq_len > 1` — chunked prefill & speculative `k=6` verify): **MXFP8** (`group_size=32`, fused into the stage forward graph to avoid a second GPU command submission).
- **Zero-Logit Speculative Verification (Shared-Seed Coupled Sampling):**
  - Head node sends `draft_token_ids`, sampling params, and a `seed` alongside the `k` hidden states.
  - Final stage computes logits locally, samples with the same per-position seed (exact target distribution), and returns only `accepted_count` + `correction_token` (~24 bytes).
  - **Piggybacked truncation:** Each `forward` header carries `truncate_to` so speculative rollbacks cost **zero extra network round-trips**.
- **Direct stage-to-stage ring:** `Asker → Stage 1 → Stage 2 → Asker` over direct iroh QUIC paths only (relayed hops disqualified).

---

## 4. Packaging (Zero Electron Bloat)

Never bundle MLX or PyTorch inside the Sidecar desktop installer. Provision an isolated worker venv on first opt-in inside Sidecar's data directory via `uv`:
- **Apple Silicon:** `uv pip install mlx-lm safetensors numpy` (~407 MB on disk).
- **Linux / Windows (NVIDIA & AMD):** `uv pip install --torch-backend=auto torch transformers safetensors numpy` (auto-detects CUDA, ROCm, or CPU).

---

## 5. Phased Implementation Plan

### Slice 1 — Own Machines, Exact Revision, 2 Stages (First Vertical Slice)
- **Scope:** Paired `own_machines` only, 2 stages (`MLX → MLX`, `MLX → PyTorch`, `PyTorch → PyTorch`), **identical HF repository revision** across stages (preserves Sidecar's exact `hf-revision` fingerprint and reproducible failover).
- **Integration:** Head node exposes a standard local OpenAI-compatible HTTP endpoint (`/v1/models`, `/v1/chat/completions`), registered just like `server/cluster-engine.js` so chat, catalog, and sharing work automatically.
- **Wire:** Secondary iroh `openBi()` stream with 64 KB chunk cap, BF16 hidden states, local sampling on the final stage.
- **Acceptance gate:** Split output matches unsplit output on both `MLX → MLX` and `MLX → PyTorch`.

### Slice 2 — Maximum WAN Speed
- Add **MXFP8 chunked prefill** (512-token micro-chunks) and **head-node speculative decoding (`k=6`)** with shared-seed coupled sampling + piggybacked `truncate_to`.
- Add **per-layer `.safetensors` shard downloads** via Sidecar's existing P2P/HF downloader (`model.safetensors.index.json`).
- Add **continuous micro-batching** per stage for multi-user throughput.

### Slice 3 — Resilience & Private Groups
- Add **replay failover** (head retains token IDs and replays prefix prefill into a standby stage if a peer drops mid-stream).
- Open pipeline clusters to **Private Groups** (trusted circles).
- *(Public strangers remain out of scope until per-stage activation verification, privacy mitigation, and hop-split receipts/x402 billing are designed.)*
