# Encrypted Cross-Vendor Pipeline Clusters

Pool heterogeneous **Apple Silicon (MLX)**, **NVIDIA (CUDA)**, and **AMD (ROCm)** machines into one unified model — over fast LAN or across the public internet.

> [!NOTE]
> **Whole-model peers always win first.** µSwarm routes to a single machine whenever one fits the model (paying network latency only once). Pipeline clusters activate when a model (e.g. 32B–671B) exceeds any single device's VRAM.

---

## Architecture Overview

Unlike tensor parallelism (~160 all-reduce round-trips per token on a 70B model) or unencrypted `llama.cpp` RPC, µSwarm splits transformer layers into contiguous stages (`layers[a:b)`) across peers:

```text
Standard mode:
  Head [0..a)  ──►  Helper 1 [a..b)  ──►  Helper 2 [b..N) + lm_head  ──►  sampled token (~24 B)

Head-and-Tail Shielded mode (zero prompt/token exposure to helpers):
  Head [0..a)  ──►  Helper 1 [a..b)  ──►  Head Tail [b..N) + lm_head  (prompts & outputs stay local)
```

Only tiny hidden-state activations cross the network (`~8–16 KB/token` for 70B — millions of times smaller than reading 21+ GB of weights locally from VRAM).

---

## Unified Cross-Vendor Pool & Model Support

Apple Metal (`mlx`), NVIDIA (`cuda`), AMD (`rocm`), and CPU nodes participate in **one unified pool** over identical Hugging Face `.safetensors` repository revisions — preserving µSwarm's exact `hf-revision` fingerprint.

- **Supported model families:** Verified bit-exact across **Kimi K2 / K2.5** (block-scaled FP8 `weight_scale_inv` & `compressed-tensors` pack-quantized INT4 + on-load FP8→INT4 repacking), **DeepSeek-V3 / R1 (MLA + MoE)**, **Qwen4 & Qwen4-MoE** (Hyper-Connections, GatedDeltaNet linear attention, indexed attention, 3D MRoPE, PLE), **Qwen3 / 3.5 / MoE**, **Qwen2 / 2.5**, **Llama 3 / 4**, **Gemma 2 / 3**, **Mixtral**, **Phi-3 / 4**, Mistral, Cohere, Olmo2, Granite, StarCoder2, and VLM text backbones.
- **Per-vendor backends:**
  - `workers/pipeline/stage_mlx.py` — lazy shard-selective `mlx_lm` stages with **4-bit Q4 (`group_size=64`)** quantization (-82.3% memory vs BF16) and dedicated Metal GPU thread affinity.
  - `workers/pipeline/stage_torch.py` — zero-memory `meta`-device `AutoModelForCausalLM.from_config()` + selective `safetensors.safe_open`, unified CUDA/ROCm SDPA (FlashAttention-2 / AOTriton / Composable Kernel), **CUDA/ROCm FP8 (`torchao`) & INT4** weight quantization, and `StaticStageKVCache` with O(1) rollback.
  - `stage_server.py --backend auto` automatically falls back to PyTorch MPS on Apple Silicon for checkpoints outside `mlx_lm`, ensuring 100% unified cross-vendor compatibility.
- **Cross-vendor parity:** Verified live (`Apple MLX → PyTorch CUDA/ROCm`) at **0.125 max logit diff** (1 ULP of BF16; `0.000000` within-vendor).

---

## Privacy, Co-op Access & Economics

### Head-and-Tail Shielded Mode
When enabled, the requester's device keeps both the **head layers** (`embed_tokens` + early layers) and the **tail layers** (final layers + `lm_head` + sampling). Remote helpers execute only middle transformer layers on hidden-state activations and **never see raw prompt text or generated output tokens**.

### Symmetric Co-op Access
When you contribute layers to a pipeline pool, the coordinator opens a bidirectional co-op stream (`SP02`) and automatically registers a local OpenAI-compatible bridge on your machine. Every layer contributor immediately gets full Chat and `/v1/chat/completions` access to the pooled model.

### Proportional Payout Shares
When a pooled model earns credits or optional x402 USDC payouts, µSwarm computes exact `10,000`-bps proportional shares weighted by each peer's served layer count and active parameter bytes.

---

## Transport & Speed Optimizations

| Optimization | What it solves |
|---|---|
| **Pinned TLS 1.3 Direct Tensor Lane** | Mutual fingerprint-pinned TLS 1.3 TCP lane directly between Python stage workers (**14.22 Gbps** loopback), bypassing JS N-API overhead; falls back automatically to encrypted **iroh QUIC** streams through strict NATs. |
| **Empirical DRAM-Bandwidth Layer Split** | Probes each node's actual memory bandwidth (`GB/s`) and VRAM before assigning layer ranges so faster GPUs carry proportionally more layers. |
| **Per-Group `int4` / `int8` / `mxfp8` Wire Compression** | Cuts activation payloads by **50%** (`int8` / `mxfp8`) or **72%** (`int4`, `group_size=32`, 3.56× smaller for slow residential uploads, cross-vendor CUDA/ROCm/MLX). Single-token decode stays raw BF16 on fast links. |
| **Fused Triton Kernels & Per-FFN/MoE CUDA Graphs** | Pure-Triton `causal_conv1d` (zero C++ build for Qwen4 / Qwen3.5 / Mamba / Jamba), fused Triton W4A16 INT4 & FP8 dense/MoE kernels (incl. `compressed-tensors` INT4), full-stage & per-block CUDA Graphs across all architectures (`mlp` / `block_sparse_moe` / `feed_forward` / `ffn`), pinned non-blocking H2D/D2H buffers, and per-GPU OS process isolation (zero Python GIL contention). |
| **Multi-Stage KV Prefix Caching + Pooled KV Slabs** | Caches prefilled prompt & conversation KV snapshots across every stage (`StaticStageKVCache`, hybrid `DynamicCache`, and MLX `KVCache`/`QuantizedKVCache`/`ArraysCache`) with reusable GPU KV slabs (zero per-session allocation), optional **FP8/INT8 KV Cache** (`SIDECAR_TORCH_KV_BITS=8`, `SIDECAR_MLX_KV_BITS`), and exact-boundary hybrid SSM suffix stepping — delivering **5×–20× faster TTFT** on multi-turn chat and coding agents. |
| **Pipelined Chunked Prefill Across Stages** | Splits long prompts into adaptive chunks and overlaps Stage 0 chunk `i+1` with Stage 1..N chunk `i` over full-duplex Direct TLS 1.3 or per-stage FIFO iroh QUIC queues, setting `prefill_only` on non-final chunks to skip `lm_head` & sampling completely. |
| **Confidence-Gated Adaptive MTP / EAGLE-3 + Tree Drafting** | Dynamically shortens speculative rollouts when confidence drops (`<0.25`) and extends up to `k=10` on high-confidence code/JSON (`>=0.78`), with multi-branch **Tree Drafting** (`ingest_and_draft_tree`) and **Always-On WAN Lookahead** on both PyTorch CUDA (`stage_torch.py`) and Apple Metal / Linux **`mlx[cuda12]`/`mlx[cuda13]`** (`stage_mlx.py`, supporting Qwen3.5, Qwen4, DeepSeek-V3/R1, and GLM-4.5 MTP heads). |
| **Fused Single-Launch Triton MoE + GPU-Native MXFP8 Wire** | Computes INT4 MoE `gate_proj` + `up_proj` + `SiLU(gate)*up` in ONE Triton kernel reading `x` once (zero `x_pairs` expansion, zero intermediate `[T*K, 2*I]` VRAM buffer), and encodes/decodes OCP **MXFP8** directly on GPU via `torch.float8_e4m3fn` + `torch.ldexp` with zero CPU round-trip. |
| **2D Local Tensor Parallel + WAN Pipeline Parallel** | Supports 1-click **`tp_size=2..4`** inside fast local islands (`buildLocalTpWorkerCommand`) — **PyTorch NCCL** (`torch.distributed.run`) sharding across `self_attn`/`attn`/`attention` & `mlp`/`feed_forward`/`ffn` (`gate/up/down` & `w1/w3/w2`), and **MLX `jaccl` (Thunderbolt 5 RDMA + `MLX_METAL_FAST_SYNCH=1`) / `ring`** (`mlx.distributed_run`) across local Macs — while keeping WAN hops strictly pipeline-parallel. |
| **Speculative Decoding + Always-On WAN Lookahead** | Supports Native MTP, EAGLE-3 trees, external draft models, and Prompt-Lookup N-gram drafting with **shared-seed coupled sampling** (zero logits sent over wire), piggybacked `truncate_to` KV rollback, and **Always-On Async Double-Buffered WAN Lookahead** (hiding WAN RTT across consecutive steps). |
| **RTT-Adaptive WAN Micro-Batch Overlap** | Keeps 1 unified GPU batch on fast LAN (`<6 ms` RTT, up to `16` concurrent requests) and pipelines 2–3 concurrent micro-batches over full-duplex TLS on WAN (`>=6 ms` RTT) so Stage 0 computes Batch B while Stage 1 computes Batch A. |
| **Per-Layer `.safetensors` Shard Pulls** | Parses `model.safetensors.index.json` (`src/server/pipeline/pipeline-shards.ts`) and downloads only the shards needed for each peer's assigned layer slice — cutting disk & setup time by 50–75%. |
| **Petals-Style Hot Failover** | Tracks token history across sessions so a dropped helper can be swapped with a standby peer mid-stream. |

---

## Measured Benchmarks

End-to-end measurements across an **Apple M5 Max** (MLX Q4) and a cloud **NVIDIA L40S 48 GB** (CUDA `torchao-fp8`, `1,441.7 GB/s` DRAM on Modal) over a real **43.1 ms** public internet link (`Qwen/Qwen3-0.6B`, chosen to isolate protocol overhead):

| Scenario | Topology | Speed | Notes |
|---|---|---|---|
| **LAN direct tensor lane** | Pinned TLS 1.3 loopback | **14.22 Gbps** | Zero-copy framing |
| **LAN batched (`B=8`)** | 2-stage Apple MLX Q4 | **1,480.5 tok/s** | Continuous GPU batching |
| **LAN cross-vendor (`B=8`)** | Apple MLX → PyTorch | **669.0 tok/s** | 1-ULP BF16 parity |
| **Real WAN BF16 (`B=1`)** | Mac MLX ↔ L40S BF16 (`43.1 ms` RTT) | **10.3 tok/s** | `95 ms` TTFT (`23.2 tok/s` 1-tok/ping ceiling) |
| **Real WAN quantized (`B=1`)** | Mac MLX Q4 ↔ L40S FP8 (`43.1 ms` RTT) | **12.6 tok/s** | +22% faster than BF16 (`91 ms` TTFT) |
| **Real WAN Shielded (`B=1`)** | Mac `[0..5)` → L40S `[5..23)` → Mac `[23..28)` | **12.0 tok/s** | Zero raw prompt/output sent to cloud GPU |
| **Real WAN speculative (`B=1`, `k=5`)** | Mac MLX Q4 ↔ L40S FP8 (`43.1 ms` RTT) | **38.4 tok/s** | `67%` accept, `72 ms` TTFT (**3.73×** plain WAN) |
| **Real WAN speculative (`B=1`, `k=8`)** | Mac MLX Q4 ↔ L40S FP8 (`43.1 ms` RTT) | **43.4 tok/s** | `57%` accept, `76 ms` TTFT (**4.22×** plain WAN; **1.87×** past 1-tok/ping ceiling) |
| **Real WAN batched (`B=8`, overlapped)** | Mac MLX Q4 ↔ L40S FP8 (`2×4` overlap) | **105.1 tok/s** | +10% over non-overlapped `1×8` (`95.7 tok/s`) |
| **Real WAN batched (`B=16`)** | Mac MLX Q4 ↔ L40S FP8 (overlapped) | **212.0 tok/s** | **20.6×** single-user plain WAN |

---

## Zero-CLI GPU Worker Setup

µSwarm never bundles PyTorch or MLX inside the Electron installer. Under **Settings → Cluster**, µSwarm automatically detects your GPU (**Apple Silicon MLX**, **NVIDIA CUDA** — including RTX 3090/4090/5090 — **AMD ROCm**, or CPU) and provisions an isolated Python 3.12 runtime inside `<dataDir>/pipeline-venv` in **one click** (or automatically when you turn on helper mode or start a pipeline):

- Downloads standalone `uv` (verified via GitHub Releases SHA-256) if not already installed — **no pre-installed Python or terminal commands required**
- **Apple Silicon:** installs `mlx-lm safetensors numpy` (~407 MB)
- **Windows / Linux (NVIDIA & AMD):** installs `torch --torch-backend=auto transformers safetensors numpy` plus optional `torchao` (Ampere `sm_86` GPUs like the RTX 3090 automatically use native INT8/INT4 kernels; Ada/Hopper GPUs use FP8/INT4) and — on Linux NVIDIA GPUs — automatically installs **`mlx[cuda12]` / `mlx[cuda13]` + `mlx-lm`** for native `mlx-cuda` acceleration alongside PyTorch
- Can be uninstalled cleanly in one click from **Settings → Cluster**

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [LAN RPC Clusters (`llama.cpp`)](15-cluster.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [Settings](17-settings.md) →
