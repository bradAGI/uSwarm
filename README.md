<p align="center">
  <img src="docs/assets/uswarm.jpg" alt="µSwarm — BitTorrent for Open-Weight AI · P2P GPU Swarms" width="100%" />
</p>

<h1 align="center">µSwarm</h1>

<p align="center">
  <strong>Open-source peer-to-peer client for open-weight AI — BitTorrent model distribution &amp; private cross-vendor GPU pooling.</strong>
</p>

<p align="center">
  <a href="docs/README.md">Documentation</a> ·
  <a href="docs/03-install.md">Quickstart</a> ·
  <a href="docs/15-pipeline-cluster.md">GPU Swarms</a> ·
  <a href="docs/06-api.md">API Reference</a> ·
  <a href="skills/uswarm/SKILL.md">Agent Skill</a> ·
  <a href="https://github.com/bradAGI/uswarm/releases">Releases</a>
</p>

> [!NOTE]
> **µSwarm** *(formerly Sidecar)* is under active development. Wire protocols, settings, and APIs may evolve between releases.

**µSwarm** is a lightweight, open-source desktop P2P utility for running and distributing **open-weight AI models**. Pull and seed **138,000+ open-weight models over standard BitTorrent** (with direct Hugging Face BEP-19 web-seeds and SHA-256 verification), connect the local inference engines you already run (`llama-server`, `mlx_lm.server`, `vLLM`, `LM Studio`, `radiance`), and pool your own or community **Apple Silicon (MLX) + NVIDIA CUDA + AMD ROCm** GPUs into private or public inference swarms — all behind drop-in **OpenAI & Anthropic** APIs on localhost.

---

## Quickstart

### 1. Install

Download **µSwarm** for **macOS (Apple Silicon)**, **Windows (x64, arm64)**, or **Linux (AppImage, x64 and arm64)** from [GitHub Releases](https://github.com/bradAGI/uswarm/releases), or run from source (**Node.js 22.18+**):

```bash
git clone https://github.com/bradAGI/uswarm.git
cd uswarm
npm install

npm run desktop                                  # Desktop app (API on :47600)
npm start -- --engine http://localhost:8080/v1   # Headless CLI (UI + API on :8000)
```

> [!TIP]
> macOS releases are ad-hoc signed. If Gatekeeper blocks first launch, clear quarantine once:
> ```bash
> xattr -cr /Applications/uSwarm.app
> ```

### 2. Call Any Local or Swarm Model

Point any OpenAI SDK, Anthropic SDK, or coding agent (Claude Code, Cursor, Codex, etc.) at your local µSwarm node. Requests run locally whenever you hold the model, or route automatically across your devices, private swarms, or the public network.

```python
from openai import OpenAI

# Desktop app listens on :47600 · CLI (`npm start`) listens on :8000
client = OpenAI(base_url="http://127.0.0.1:47600/v1", api_key="uswarm")

reply = client.chat.completions.create(
    model="hf:Qwen/Qwen3-32B",
    messages=[{"role": "user", "content": "Explain pipelined LLM inference in one sentence."}],
)
print(reply.choices[0].message.content)
```

Streaming, reasoning traces, tool calling, vision inputs, embeddings, and Anthropic `/v1/messages` work out of the box. See the [API Reference](docs/06-api.md) or load the [µSwarm Agent Skill](skills/uswarm/SKILL.md).

---

## Core Capabilities

| Capability | How it works |
|---|---|
| **Pure BitTorrent Model Seeding** | Browse and pull **138,000+ verified model magnets** (GGUF, MLX, Safetensors, LoRA) with live P2P **Seeds / Leechers** scraped directly via **BEP-15 UDP tracker** and **BEP-33 Mainline DHT** (zero centralized API calls), direct **Hugging Face BEP-19 HTTP web-seeds**, SHA-256 verification, **per-model seed on/off toggles**, and **live per-torrent upload & download speed caps**. |
| **Cross-Vendor GPU Layer Swarms** | Split giant `.safetensors` models (**Qwen4 / Qwen3 / Qwen3.5**, **DeepSeek-V3/R1**, **Kimi-K2.5**, **Llama 3/4**, **Gemma 2/3**, **Mixtral**, **Mamba / Jamba**) across mixed **Apple MLX**, **NVIDIA CUDA (`stage_torch` & native `mlx-cuda`)**, and **AMD ROCm** GPUs over pinned **TLS 1.3** (`14.2 Gbps`) with encrypted **iroh QUIC** fallback. Each machine downloads **only its own layer shards**, isolates each GPU in its own process (zero Python GIL contention), lets **Apple Macs and Linux NVIDIA GPUs pool the exact same `mlx-community/*-4bit` model**, and respects your unified-memory / VRAM cap. |
| **Universal Speed Stack** | Works generically across dense, MoE, and hybrid linear-attention models: **Multi-Stage KV Prefix Caching + Reusable GPU KV Slab Pool** (10×–34× faster multi-turn & coding-agent TTFT), **Pipelined Chunked Prefill Across Stages** (`prefill_only` skips `lm_head` on non-final chunks while overlapping Stage 0 & Stage 1), **Confidence-Gated Adaptive MTP / EAGLE-3 Drafting (`k=2..10`)** + **Tree Drafting on both Torch & MLX**, **Single-Launch Multi-State Triton GatedDeltaNet** + **Pure-Triton `causal_conv1d`** + **Short-Context Bit-Exact QSA Indexer Bypass** (lazy long-context flush), **Zero-Copy Fused Projections** (QKV, SSM `in_proj`, `GatedResidual`, & MoE dense/router) + **Fused Triton Grouped & Gated RMSNorm**, **Fused Single-Launch Triton INT4 MoE Gate+Up+SiLU & W4A16/FP8** kernels, **Full-Stage & Per-FFN/MoE CUDA Graphs** (incl. MTP MLP), **FP8 / INT8 KV Cache on PyTorch & MLX**, **Native `mlx[cuda12]`/`mlx[cuda13]` on NVIDIA Linux**, **Local NCCL & Thunderbolt JACCL/Ring Tensor Parallel** (`tp_size=2..4`), and **GPU-Native `int4` / `int8` / `mxfp8` Wire Compression**. |
| **Shielded Privacy, All-Cloud & Co-op Access** | In **Head-and-Tail Shielded** mode (default on public swarms), your machine runs the opening embedding layers and final sampling layers locally — remote helpers only execute middle layers and **never see raw prompts or answers**. Need zero local RAM/VRAM or downloads? Switch to **All Cloud (0 local layers)** to run 100% on paired or public swarm GPUs. Contributors automatically get symmetric local API access to the pooled model. |
| **Zero-Coordinator P2P & Swarm Ratio** | Peers discover each other via **BitTorrent Mainline DHT**, **Nostr relays**, **authenticated peer exchange**, and remembered peers, with invite-only **Private Swarms** and 6-digit **My Devices** pairing. Usage is governed by a free, classic BitTorrent-style **Swarm Ratio** backed by signed receipts (no wallet or crypto required; optional Base USDC settlement is hidden under Settings). |

---

## Performance

- **Single-peer / local hosting (0 hops):** Network ping is paid **once** before the first token — tokens stream at **100% of native GPU speed**.
- **LAN tensor lane (pinned TLS 1.3):** Measured **14.22 Gbps** (~95–98% of local multi-GPU speed).
- **Works across heterogeneous hardware:** Mix **Apple Silicon (M1–M5 MLX)**, **NVIDIA CUDA (RTX 3090/4090/5090, T4, L4, L40S, H100)**, and **AMD ROCm** GPUs in the same swarm — each device downloads only its assigned layer shards.

### `Qwen/Qwen4-35B-A3B` (40L Hybrid MoE) — LAN vs. Real Cross-Country & Transatlantic WAN

Measured on real **us-east ↔ us-west (`81.2 ms` RTT)** and **us-east ↔ eu-west (`94.2 ms` RTT)** internet links running µSwarm's `stage_torch.py` worker (`40/40` fused Triton INT4 MoE layers, `40/40` per-FFN/MoE + MTP CUDA Graphs, single-launch multi-state Triton GatedDeltaNet + `causal_conv1d`, short-context QSA bypass, zero-copy fused projections, Triton RMSNorm, per-GPU process isolation, Native MTP, and Always-On MTP Async WAN Lookahead):

| Hardware & Precision | Hops / Cost | Plain (`B=1`) LAN / WAN | Native MTP Code (`B=1`) LAN / WAN | Batched (`B=16–32`) LAN / WAN | Notes |
|---|---|---|---|---|---|
| **`2× NVIDIA L40S` (48 GB, Auto-INT4)** | 1 hop · `$3.90/hr` | **`25.84`** / **`7.65 tok/s`** | **`91.14`** *(k=4: `71.47`)* / **`36.48 tok/s`** *(Prose: `39.81` / `16.17`)* | **`571.1`** / **`98.8 tok/s`** | **`94.2 ms` transatlantic WAN** (`us-east ↔ eu-west`) · **`parity=True`** · **KV prefix TTFT: `58.3 ms` LAN (`30.7×`) / `819 ms` WAN (`10.5×`)** · **`11.4–12.9 GB` VRAM/GPU** · Same-DC home WAN (`29 ms` RTT): **`21.1–26.6 tok/s`** (`357–481 ms` TTFT) |
| **`2× NVIDIA L4` (24 GB, Auto-INT4)** | 1 hop · `$1.60/hr` | **`10.35`** / **`5.60 tok/s`** | **`36.31`** *(k=4: `30.36`)* / **`21.43 tok/s`** *(Prose: `17.46` / `11.12`)* | **`234.7`** / **`96.5 tok/s`** | **`81.2 ms` cross-country WAN** (`us-east ↔ us-west`) · **`59%` Code / `64%` Prose of LAN** across 81 ms RTT (`parity=True`) · **KV prefix TTFT: `145.5 ms` LAN (`34.2×`) / `434 ms` WAN (`13.7×`)** · **`11.5–13.0 GB` VRAM/GPU** |
| **`4× NVIDIA L4` (24 GB, FP8)** | 3 hops · `$3.20/hr` | `7.56` / `2.39 tok/s` | `12.23` / `5.95 tok/s` | `25.4` / — | `149.3 ms` 3-hop WAN · Auto-INT4 `2× L4` beats this by **3.6× WAN Code / 9.2× LAN `B=32`** at half the GPUs |

### Head-to-Head: µSwarm vs. EXO (`2× NVIDIA L4`, `Qwen3.5-35B-A3B` 4-bit)

Measured apples-to-apples on the exact same **`2× NVIDIA L4` (`$1.60/hr`, 2 isolated OS processes)** and **40-layer `Qwen3.5-35B-A3B` 4-bit** weights across **LAN (`0.10–0.26 ms`)** and **Real Cross-Country WAN (`us-east ↔ us-west`, `73–82 ms` RTT)**:

| Workload (`Qwen3.5-35B-A3B` 4-bit) | **EXO v0.3.70** *(Pipeline / Tensor)* | **µSwarm** *(MLX-CUDA / Torch)* | **µSwarm vs. Best EXO** |
|---|---:|---:|---:|
| **LAN Plain `B=1` Prose / Code** | `28.02` / `28.20` *(Tensor: `4.80`/`5.00`)* | **`29.61`** / **`29.75 tok/s`** *(MLX-CUDA; `int4` wire: `29.84`)* | **1.06×** *(faster TTFT, bit-exact greedy parity)* |
| **LAN Batched `B=8` / `B=16` / `B=32`** | `52.9` / `77.6` / `89.9 tok/s` | **`142.5`** / **`166.2`** *(MLX-CUDA)* / **`311.5 tok/s`** *(Torch)* | **2.1×–3.46× faster** · `3.7 GB` less VRAM at `B=32` |
| **Real WAN Plain `B=1` Prose / Code** | `8.34` / `8.05` *(Tensor: `0.09`)* | **`9.62`** / **`9.45 tok/s`** *(MLX-CUDA, `446ms` vs `868ms` TTFT)* | **1.15×–1.17×** *(~2× faster TTFT; **105×** vs Tensor)* |
| **Real WAN Code `B=1` (+Native MTP `k=4`)** | `8.05 tok/s` *(no MTP)* | **`11.35 tok/s`** *(Torch, `parity=True`)* | **1.41× faster** *(**126×** vs EXO Tensor)* |
| **Real WAN Batched `B=8` / `B=16` / `B=32`** | `18.1` / `26.8` / `41.8 tok/s` | **`63.9`** / **`99.4`** *(MLX-CUDA)* / **`161.6 tok/s`** *(Torch)* | **3.5×–3.87× faster** *(MLX-CUDA `D=4`: `140.9 tok/s` = 76% of LAN)* |

> [!NOTE]
> EXO's `v0.3.70` daemon disables `--bootstrap-peers` natively (LAN/mDNS only without an external VPN); for a fair WAN comparison above, EXO's `exo.worker.engines.mlx` (`mlx.distributed` ring) ran directly over the same `us-east ↔ us-west` TCP tunnel.

### How µSwarm Compares

| Capability | **µSwarm** | **EXO** | **Petals** | **llama.cpp RPC** |
|---|---|---|---|---|
| **Primary Focus** | **Internet P2P + LAN** cross-vendor swarms & BitTorrent seeding | **Local LAN / Thunderbolt** clusters of your own devices | Public internet P2P (PyTorch CUDA) | Simple **LAN** GGUF offloading |
| **Cross-Vendor Mixing** | **Apple MLX + NVIDIA (`stage_torch` & `mlx-cuda`) + AMD ROCm** in one swarm | Primarily homogeneous **Apple MLX** *(Mac & Linux nodes don't join each other)* | PyTorch CUDA only | GGUF (CUDA / Metal / Vulkan / CPU) |
| **WAN Speed Stack** | Auto-INT4 min-hop, Native MTP / EAGLE-3, Always-On WAN Lookahead, `int4`/`int8`/`mxfp8` wire, overlapped micro-batching | Built for LAN / TB5 RDMA *(proven `<50 µs` multi-Mac TB5 TP)* | Basic pipeline parallel + 8-bit | None (plaintext LAN RPC) |
| **Prompt Privacy** | **Head-and-Tail Shielded** + encrypted TLS 1.3 / iroh QUIC | Trusted own-device LAN only | Client-side embeddings & `lm_head` | Plaintext TCP |
| **Model Distribution** | **Built-in BitTorrent** (`138K+` magnets, HF web-seeds, SHA-256) + shard-only pulls | Hugging Face downloads | Hugging Face / server blocks | Manual GGUF downloads |

### Diverse & Cross-Vendor Hardware Swarms (Real WAN Runs)

| Hardware Mix | Model | Real WAN Link | Measured WAN Speed | Highlight |
|---|---|---|---|---|
| **Apple Silicon (MLX Q4) ↔ NVIDIA L40S (FP8)** | Cross-vendor split | `43.1 ms` RTT | **`43.4 tok/s`** (`B=1`) · **`212.0 tok/s`** (`B=16`) | **1.87×** past the `1000 / RTT` ceiling; **Head-and-Tail Shielded** matches unshielded with prompts 100% on Mac |
| **Apple Silicon (MLX) ↔ NVIDIA H100 (CUDA)** | Cross-vendor home Wi-Fi | `95.0 ms` RTT · `13.3 Mbps` up | **`30.7 tok/s`** (`B=1` speculative) | **3.1×** past the 1-token-per-ping ceiling over residential upload bandwidth |
| **`6× NVIDIA T4` (16 GB Turing, `$0.59/hr`)** | `Qwen3-32B` (65 GB) | `us-east ↔ us-west` (`124 ms` RTT, 5 hops) | **`2.5 tok/s`** (`B=1`) · **`10.2+ tok/s`** (`B=16`) | Fits a 65 GB model across six 16 GB budget GPUs (`10.7 GB` VRAM/GPU, 3/17 shards each, CUDA Graphs on) |
| **`2×` & `4× NVIDIA H100` (80 GB Hopper)** | `Qwen3-32B` (65 GB) | `30–62.5 ms` WAN | **`50.1 tok/s`** (`B=1` Code) · **`3,569–3,944 tok/s`** (`B=256–512`) | **143%** of single-GPU plain LAN (`B=1`); **~100% of LAN** (`B=256` at 30 ms WAN) |

---

## Documentation

| Section | Guides |
|---|---|
| **Learn** | [Getting Started](docs/03-install.md) · [Engines & Formats](docs/04-engines.md) · [How It Works](docs/01-how-it-works.md) · [FAQ](docs/19-faq.md) |
| **Scale & Network** | [GPU Swarms & Pipelines](docs/15-pipeline-cluster.md) · [LAN RPC Clusters](docs/14-cluster.md) · [Discovery & Private Swarms](docs/07-network.md) · [Peer Routing](docs/08-choosing-peers.md) |
| **Ratio & Safety** | [Swarm Ratio & Accounting](docs/09-economy.md) · [Optional USDC Settlement](docs/10-payments.md) · [Content Checks & Licenses](docs/11-safety-and-licenses.md) |
| **Reference & Ops** | [API Reference](docs/06-api.md) · [Command Line](docs/05-cli.md) · [Reference](docs/18-reference.md) · [Glossary](docs/02-glossary.md) · [Agent Skill (`SKILL.md`)](skills/uswarm/SKILL.md) · [Settings](docs/16-settings.md) · [Server Deployment](docs/12-server.md) · [Operator's Guide](docs/13-operators.md) · [Development](docs/20-development.md) · [Architecture](docs/21-architecture.md) |

See [docs/README.md](docs/README.md) for the complete documentation map.

---

## Contributing & Security

- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/20-development.md](docs/20-development.md) (`npm test` runs the full suite).
- **Security:** Report vulnerabilities privately via [SECURITY.md](SECURITY.md).
- **Changes:** See [CHANGELOG.md](CHANGELOG.md). Contributors follow the [code of conduct](CODE_OF_CONDUCT.md). AI tools can start from [llms.txt](llms.txt).

## Open-Weight Scope & Compliance

µSwarm is neutral, open-source developer software licensed under the [MIT License](LICENSE):

- **No central service, no hosted weights, no fees:** µSwarm trains zero models, ships zero model weights, operates no central inference servers or hosted trackers, and takes no transaction fees.
- **Private & license-checked by default:** Local models are never shared until you opt in. Public sharing checks model card licenses by default (`Apache-2.0`, `MIT`, etc.) and blocks sharing for licenses that forbid redistribution or hosted serving.
- **Inference-only & local privacy:** µSwarm performs inference only (no distributed training), enforces **Head-and-Tail Shielded** local prompt privacy on public GPU pools, and includes built-in pre-inference moderation hooks (`blocked-terms.txt` / safety models) and 1-click pause or private-only mode.
- **Operator responsibility:** Each node operator independently chooses which engines and open-weight models to download, seed, or serve, and is solely responsible for complying with model licenses, intellectual-property rights, export regulations, and applicable local/federal laws.

## License & Disclaimer

Released under the [MIT License](LICENSE).

This software is provided "as is", without warranty of any kind, express or implied, including but not limited to the warranties of merchantability, fitness for a particular purpose, and noninfringement. Users are solely responsible for complying with the licenses of any models they download, seed, or serve.

By running µSwarm, you acknowledge that:
- Your node publishes its network address on public Nostr relays and the BitTorrent DHT (unless disabled or restricted to private swarms), and connected peers exchange addresses with their peers.
- A prompt answered by a single whole-model peer is visible to that peer's machine (use local execution or **Head-and-Tail Shielded** GPU swarms when prompts must stay on your device).
- Every peer-served request produces a signed receipt shared across the network to compute swarm ratio and standing.
- Model outputs are not guaranteed to be accurate or safe; you use this software entirely at your own risk.
