<p align="center">
  <img src="docs/assets/uswarm.jpg" alt="µSwarm — BitTorrent for Open-Weight AI · P2P GPU Swarms" width="100%" />
</p>

<h1 align="center">µSwarm</h1>

<p align="center">
  <strong>Run larger AI models on the computers you already own.</strong>
</p>

<p align="center">
  <a href="docs/README.md">Documentation</a> ·
  <a href="docs/03-install.md">Install</a> ·
  <a href="docs/15-pipeline-cluster.md">GPU Pools</a> ·
  <a href="docs/06-api.md">API Reference</a> ·
  <a href="docs/07-build-on-uswarm.md">Build on µSwarm</a> ·
  <a href="skills/uswarm/SKILL.md">Agent Skill</a> ·
  <a href="PRIVACY.md">Privacy</a> ·
  <a href="https://github.com/bradAGI/uswarm/releases">Releases</a>
</p>

> [!NOTE]
> µSwarm is under active development. Wire protocols, settings and APIs may evolve between releases.

**µSwarm** connects your Macs and PCs so you can run an open-weight model across their GPUs. Start with a local model, pair your devices, or use a peer. Chat in the desktop app or connect an OpenAI or Anthropic client to the local API.

---

## Quickstart

### 1. Install

- **Desktop app:** download µSwarm from [GitHub Releases](https://github.com/bradAGI/uswarm/releases) for **Windows** (x64, arm64), **macOS** (Apple Silicon) or **Linux** (x64, arm64: AppImage, `.deb`, `.rpm`). Unsigned builds warn on first launch; [Install](docs/03-install.md#desktop-app-recommended) says how to proceed. The page and API are on port **47600**.
- **From source**, with **Node.js 22.18+**; the page and API are on port **8000**:

  ```bash
  git clone https://github.com/bradAGI/uswarm.git
  cd uswarm
  npm ci

  npm run desktop                                  # Desktop app (API on :47600)
  npm start -- --engine http://localhost:8080/v1   # Headless node (page + API on :8000)
  ```

- **Docker:** `docker compose up -d --build` serves the page and API on http://localhost:8001, published on loopback only ([Docker](docs/03-install.md#docker)).
- **Server:** `scripts/install.sh` installs a headless node as the `uswarm` command and service on Linux or macOS ([Run on a server](docs/12-server.md)).

For your first chat, download the suggested model during setup or add an existing engine in [Settings → Engines](docs/04-engines.md). To combine machines, pair them in **Friends & Devices** and open [GPU Pool](docs/15-pipeline-cluster.md).

**Before sending**, check where Chat will run. A peer serving the whole model receives your prompt and prior turns. Sharing your own models is optional. Use **Swarms** for private groups and **Public** for public access.

Chat asks before moving a local draft or existing history off device. Peer approval covers any peer serving the selected model. Clear the chat to revoke approval. Bulk sharing skips group-only models and models with unclear terms. If a save fails or history fills up, [export chats](docs/01-how-it-works.md#the-chat) before closing the tab.

### 2. Call any local or swarm model

Point any OpenAI SDK, Anthropic SDK or coding agent (Claude Code, Cursor, Codex…) at your local µSwarm node. A request runs locally when you hold the model, or routes across your devices, private groups or the public network.

```python
from openai import OpenAI

# Desktop app listens on :47600 · headless node (`npm start`) on :8000
client = OpenAI(base_url="http://127.0.0.1:47600/v1", api_key="uswarm")

reply = client.chat.completions.create(
    model="hf:Qwen/Qwen3-32B",
    messages=[{"role": "user", "content": "Explain pipelined LLM inference in one sentence."}],
)
print(reply.choices[0].message.content)
```

Streaming, reasoning traces, tool calling, vision inputs, embeddings and Anthropic `/v1/messages` work out of the box. See the [API Reference](docs/06-api.md), [Build on µSwarm](docs/07-build-on-uswarm.md), or load the [µSwarm Agent Skill](skills/uswarm/SKILL.md).

---

## Core Capabilities

| Capability | How it works |
|---|---|
| **BitTorrent model seeding** | Browse and pull model magnets (GGUF, MLX, Safetensors, LoRA) from the magnet index, with live **seeds / leechers** scraped over the **BEP-15 UDP tracker** and the **BEP-33 Mainline DHT**, **Hugging Face BEP-19 web seeds**, file-by-file checks against Hugging Face's digests, **per-model seeding switches** and **per-torrent upload and download caps** ([Install](docs/03-install.md)). |
| **Cross-vendor GPU Pools** | Split large `.safetensors` models (Qwen, DeepSeek, Kimi, Llama, Gemma, Mixtral, Mamba / Jamba) across mixed **Apple MLX**, **NVIDIA CUDA** (`stage_torch` and native `mlx-cuda`) and **AMD ROCm** GPUs over a pinned TLS lane, with **iroh QUIC** as the fallback. Each machine downloads **only its own layer shards**, runs each GPU in its own process, lets Macs and Linux NVIDIA machines pool the same `mlx-community/*-4bit` model, and respects your memory cap ([GPU Pools](docs/15-pipeline-cluster.md)). |
| **Speed stack** | Multi-stage KV prefix caching and a reusable GPU KV slab pool, pipelined chunked prefill across stages, confidence-gated MTP / EAGLE-3 drafting (`k=2..10`) with tree drafting on Torch and MLX, fused Triton kernels (GatedDeltaNet, `causal_conv1d`, RMSNorm, INT4 MoE, W4A16 / FP8), CUDA graphs, FP8 / INT8 KV cache, local NCCL and Thunderbolt tensor parallel (`tp_size=2..4`), and `int4` / `int8` / `mxfp8` wire compression. |
| **Split processing, All-Cloud and privacy controls** | In **Split (Head + Tail)** mode (default with remote helpers), your machine runs opening and closing layers while helpers run middle layers over TLS / iroh QUIC (helpers don't receive plaintext directly, though a motivated helper can still reconstruct text from activations — use local models or trusted devices for sensitive chats). **All-Cloud** (0 local layers) uses zero local memory or downloads and sends prompts directly to remote GPUs. Per-chat trust locks and local secret/PII redaction keep sensitive conversations off untrusted peers. |
| **Zero-coordinator P2P and Swarm Points** | Peers find each other through the **BitTorrent Mainline DHT**, **Nostr relays**, **peer exchange** and remembered peers, with invite-only **private groups** and your own machines paired by an 8-character code under **Friends & Devices**. Work is tracked as your **Swarm Ratio** (`shared ÷ used`) in **Swarm Points**, earned by serving and used by asking, each billed request backed by a receipt both sides sign. Swarm Points are non-monetary ratio units only: they are not money, have no cash value, and cannot be bought, transferred or cashed out ([Economy](docs/10-economy.md)). |

---

## Performance

### Why it's fast (even across the internet)

Splitting an LLM across remote GPUs normally hits two hard walls: **tensor parallelism** syncs after every layer (80+ network round-trips per token — ~0.1 tok/s on WAN), and **naive pipeline parallelism** still waits one round-trip per token (a hard `1000 / RTT` ceiling, capping an `80 ms` link around `12 tok/s` even with infinitely fast GPUs).

µSwarm breaks past both ceilings by stacking five techniques together:

1. **Multiple tokens per network round-trip (MTP / EAGLE-3 + WAN lookahead):** Instead of paying one ping per token, µSwarm drafts `k=2..10` candidate tokens using native Multi-Token Prediction / EAGLE-3 heads (plus tree drafting on Torch and MLX) and verifies them in a single forward pass with bit-exact greedy parity (`parity=True`). One `80–95 ms` round-trip yields several accepted tokens instead of one.
2. **Stage-boundary pipeline + compressed wire activations:** Models split into contiguous layer ranges (just 1 hop per stage boundary, not per layer). Hidden states are quantized on the wire (`int4` / `int8` / `mxfp8`, cutting activation bytes 4–8×) and streamed over a direct pinned-TLS TCP lane (~14.2 Gbps on LAN), falling back to iroh QUIC only when NAT requires it.
3. **No idle pipeline bubbles (overlapped micro-batching, chunked prefill & KV prefix caching):** Concurrent requests and long prompts pipeline stage-by-stage so every GPU computes while activations are in flight. Multi-stage KV prefix caching reuses shared prompts and chat history across turns (`10–34×` faster TTFT).
4. **Minimize hops first (auto-INT4 + local tensor parallel):** On WAN, fewer network hops beat more GPUs. Auto-INT4 packs models like 35B MoEs onto 2 GPUs (`~11–13 GB` VRAM each) instead of 4+, while multiple GPUs on the same machine (or Thunderbolt link) use local NCCL / Thunderbolt tensor parallel and per-GPU processes before crossing the network.
5. **Fast single-GPU kernels + shard-only startup:** Stages run CUDA graphs (FFN/MoE and MTP), fused Triton kernels (INT4 MoE, GatedDeltaNet, `causal_conv1d`, RMSNorm, W4A16/FP8), FP8/INT8 KV cache, native Apple MLX and `mlx-cuda`, and LRU host-RAM expert offloading when huge MoEs overflow VRAM. Each machine downloads **only the `.safetensors` shards for its own layers**.

### Measured runs

These figures are the maintainer's own measured runs on rented and personal hardware ([measured benchmarks](docs/15-pipeline-cluster.md#measured-benchmarks)); no script in this repository reproduces them, so treat them as examples of what the GPU Pool can do, not guarantees.

- **Single-peer / local hosting (0 hops):** network latency is paid **once** before the first token; tokens then stream at the GPU's own speed.
- **LAN tensor lane (pinned TLS):** measured **14.22 Gbps** (~95–98% of local multi-GPU speed).
- **Heterogeneous hardware:** mix **Apple Silicon (M1–M5, MLX)**, **NVIDIA CUDA (RTX 3090/4090/5090, T4, L4, L40S, H100)** and **AMD ROCm** GPUs in one pool; each device downloads only its layer shards.

### `Qwen/Qwen4-35B-A3B` (40L Hybrid MoE) — LAN vs. real cross-country and transatlantic WAN

Measured on real **us-east ↔ us-west (`81.2 ms` RTT)** and **us-east ↔ eu-west (`94.2 ms` RTT)** internet links with µSwarm's `stage_torch.py` worker (fused Triton INT4 MoE layers, per-FFN/MoE and MTP CUDA graphs, Triton GatedDeltaNet and `causal_conv1d`, short-context QSA bypass, zero-copy fused projections, Triton RMSNorm, per-GPU processes, native MTP and WAN lookahead). Hourly costs are the cloud GPUs' rental prices.

| Hardware & precision | Hops / cost | Plain (`B=1`) LAN / WAN | Native MTP code (`B=1`) LAN / WAN | Batched (`B=16–32`) LAN / WAN | Notes |
|---|---|---|---|---|---|
| **`2× NVIDIA L40S` (48 GB, auto-INT4)** | 1 hop · `$3.90/hr` | **`25.84`** / **`7.65 tok/s`** | **`91.14`** *(k=4: `71.47`)* / **`36.48 tok/s`** *(prose: `39.81` / `16.17`)* | **`571.1`** / **`98.8 tok/s`** | **`94.2 ms` transatlantic WAN** (`us-east ↔ eu-west`) · `parity=True` · KV prefix TTFT: `58.3 ms` LAN (`30.7×`) / `819 ms` WAN (`10.5×`) · `11.4–12.9 GB` VRAM/GPU · same-DC home WAN (`29 ms` RTT): `21.1–26.6 tok/s` (`357–481 ms` TTFT) |
| **`2× NVIDIA L4` (24 GB, auto-INT4)** | 1 hop · `$1.60/hr` | **`10.35`** / **`5.60 tok/s`** | **`36.31`** *(k=4: `30.36`)* / **`21.43 tok/s`** *(prose: `17.46` / `11.12`)* | **`234.7`** / **`96.5 tok/s`** | **`81.2 ms` cross-country WAN** (`us-east ↔ us-west`) · `59%` code / `64%` prose of LAN across 81 ms RTT (`parity=True`) · KV prefix TTFT: `145.5 ms` LAN (`34.2×`) / `434 ms` WAN (`13.7×`) · `11.5–13.0 GB` VRAM/GPU |
| **`4× NVIDIA L4` (24 GB, FP8)** | 3 hops · `$3.20/hr` | `7.56` / `2.39 tok/s` | `12.23` / `5.95 tok/s` | `25.4` / — | `149.3 ms` 3-hop WAN · auto-INT4 `2× L4` beats this by 3.6× WAN code / 9.2× LAN `B=32` at half the GPUs |

### Head-to-head: µSwarm vs. EXO (`2× NVIDIA L4`, `Qwen3.5-35B-A3B` 4-bit)

Measured on the same **`2× NVIDIA L4` (`$1.60/hr`, 2 isolated processes)** and the same 40-layer **`Qwen3.5-35B-A3B` 4-bit** weights, across **LAN (`0.10–0.26 ms`)** and **real cross-country WAN (`us-east ↔ us-west`, `73–82 ms` RTT)**:

| Workload (`Qwen3.5-35B-A3B` 4-bit) | **EXO v0.3.70** *(pipeline / tensor)* | **µSwarm** *(MLX-CUDA / Torch)* | **µSwarm vs. best EXO** |
|---|---:|---:|---:|
| **LAN plain `B=1` prose / code** | `28.02` / `28.20` *(tensor: `4.80`/`5.00`)* | **`29.61`** / **`29.75 tok/s`** *(MLX-CUDA; `int4` wire: `29.84`)* | **1.06×** *(faster TTFT, bit-exact greedy parity)* |
| **LAN batched `B=8` / `B=16` / `B=32`** | `52.9` / `77.6` / `89.9 tok/s` | **`142.5`** / **`166.2`** *(MLX-CUDA)* / **`311.5 tok/s`** *(Torch)* | **2.1×–3.46× faster** · `3.7 GB` less VRAM at `B=32` |
| **Real WAN plain `B=1` prose / code** | `8.34` / `8.05` *(tensor: `0.09`)* | **`9.62`** / **`9.45 tok/s`** *(MLX-CUDA, `446 ms` vs `868 ms` TTFT)* | **1.15×–1.17×** *(~2× faster TTFT; 105× vs tensor)* |
| **Real WAN code `B=1` (+ native MTP `k=4`)** | `8.05 tok/s` *(no MTP)* | **`11.35 tok/s`** *(Torch, `parity=True`)* | **1.41× faster** *(126× vs EXO tensor)* |
| **Real WAN batched `B=8` / `B=16` / `B=32`** | `18.1` / `26.8` / `41.8 tok/s` | **`63.9`** / **`99.4`** *(MLX-CUDA)* / **`161.6 tok/s`** *(Torch)* | **3.5×–3.87× faster** *(MLX-CUDA `D=4`: `140.9 tok/s` = 76% of LAN)* |

> [!NOTE]
> EXO `v0.3.70` disables `--bootstrap-peers` natively (LAN / mDNS only without an external VPN); for the WAN comparison above, EXO's `exo.worker.engines.mlx` (`mlx.distributed` ring) ran directly over the same `us-east ↔ us-west` TCP tunnel.

### How µSwarm compares

| Capability | **µSwarm** | **EXO** | **Petals** | **llama.cpp RPC** |
|---|---|---|---|---|
| **Primary focus** | **Internet P2P + LAN** cross-vendor pools and BitTorrent seeding | **Local LAN / Thunderbolt** clusters of your own devices | Public internet P2P (PyTorch CUDA) | Simple **LAN** GGUF offloading |
| **Cross-vendor mixing** | **Apple MLX + NVIDIA (`stage_torch` and `mlx-cuda`) + AMD ROCm** in one pool | Mainly homogeneous **Apple MLX** *(Mac and Linux nodes don't join each other)* | PyTorch CUDA only | GGUF (CUDA / Metal / Vulkan / CPU) |
| **WAN speed stack** | Auto-INT4 min-hop, native MTP / EAGLE-3, WAN lookahead, `int4`/`int8`/`mxfp8` wire, overlapped micro-batching | Built for LAN / TB5 RDMA *(proven `<50 µs` multi-Mac TB5 TP)* | Basic pipeline parallel + 8-bit | None (plaintext LAN RPC) |
| **Privacy controls** | Per-chat trust lock + local secret/PII redaction + encrypted TLS / iroh QUIC + Head-and-Tail split | Trusted own-device LAN only | Client-side embeddings and `lm_head` | Plaintext TCP |
| **Model distribution** | **Built-in BitTorrent** (magnet index, HF web seeds, digest checks) + shard-only pulls | Hugging Face downloads | Hugging Face / server blocks | Manual GGUF downloads |

µSwarm also runs a GGUF model across your own machines with llama.cpp RPC ([Cluster](docs/14-cluster.md)); its tunnel authenticates each connection but does not encrypt.

### Diverse and cross-vendor hardware (real WAN runs)

| Hardware mix | Model | Real WAN link | Measured WAN speed | Highlight |
|---|---|---|---|---|
| **Apple Silicon (MLX Q4) ↔ NVIDIA L40S (FP8)** | Cross-vendor split | `43.1 ms` RTT | **`43.4 tok/s`** (`B=1`) · **`212.0 tok/s`** (`B=16`) | **1.87×** past the `1000 / RTT` ceiling; **Head-and-Tail split** matches one-sided speed with opening/closing layers on the Mac |
| **Apple Silicon (MLX) ↔ NVIDIA H100 (CUDA)** | Cross-vendor home Wi-Fi | `95.0 ms` RTT · `13.3 Mbps` up | **`30.7 tok/s`** (`B=1` speculative) | **3.1×** past the one-token-per-ping ceiling over residential upload |
| **`6× NVIDIA T4` (16 GB Turing, `$0.59/hr`)** | `Qwen3-32B` (65 GB) | `us-east ↔ us-west` (`124 ms` RTT, 5 hops) | **`2.5 tok/s`** (`B=1`) · **`10.2+ tok/s`** (`B=16`) | Fits a 65 GB model across six 16 GB budget GPUs (`10.7 GB` VRAM/GPU, 3/17 shards each, CUDA graphs on) |
| **`2×` and `4× NVIDIA H100` (80 GB Hopper)** | `Qwen3-32B` (65 GB) | `30–62.5 ms` WAN | **`50.1 tok/s`** (`B=1` code) · **`3,569–3,944 tok/s`** (`B=256–512`) | **143%** of single-GPU plain LAN (`B=1`); ~100% of LAN at `B=256` over 30 ms WAN |

---

## Documentation

| Section | Guides |
|---|---|
| **Start** | [How it works](docs/01-how-it-works.md) · [Glossary](docs/02-glossary.md) · [Install](docs/03-install.md) · [Engines](docs/04-engines.md) |
| **Use it** | [The command line](docs/05-cli.md) · [API Reference](docs/06-api.md) · [Build on µSwarm](docs/07-build-on-uswarm.md) · [Agent Skill](skills/uswarm/SKILL.md) |
| **The network** | [Discovery and private groups](docs/08-network.md) · [Choosing peers](docs/09-choosing-peers.md) · [Credits and accounting](docs/10-economy.md) · [Safety and licenses](docs/11-safety-and-licenses.md) |
| **Run and scale** | [Run on a server](docs/12-server.md) · [Operator's guide](docs/13-operators.md) · [Cluster (llama.cpp RPC)](docs/14-cluster.md) · [GPU Pools](docs/15-pipeline-cluster.md) · [Settings](docs/16-settings.md) |
| **Reference** | [Peer protocol](docs/17-protocol.md) · [Reference](docs/18-reference.md) · [FAQ](docs/19-faq.md) |
| **Contribute** | [Development](docs/20-development.md) · [Architecture](docs/21-architecture.md) · [Repository guide](docs/24-repository-guide.md) |

See [docs/README.md](docs/README.md) for the complete documentation map. AI tools can start from [llms.txt](llms.txt).

---

## Contributing & Security

- **Contributing:** see [CONTRIBUTING.md](CONTRIBUTING.md) and [Development](docs/20-development.md). `npm run test:setup` once, then `npm test` runs the full suite; `npm run test:doctor` shows what your machine skips.
- **Security:** report vulnerabilities privately via [SECURITY.md](SECURITY.md).
- **Changes:** see [CHANGELOG.md](CHANGELOG.md). Contributors follow the [code of conduct](CODE_OF_CONDUCT.md).

## Open-Weight Scope & Compliance

µSwarm is neutral, open-source developer software licensed under the [MIT License](LICENSE):

- **No central service, no hosted weights, no fees:** µSwarm trains no models, ships no model weights, operates no central inference servers or hosted trackers, and is 100% free P2P with no payments or fees.
- **Private and license-checked by default:** local models are never shared until you opt in. A model reaches the public network only when its license is known to allow sharing, or on your per-model override where the license does not forbid it; choose Swarms to grant access only to current private groups ([Safety and licenses](docs/11-safety-and-licenses.md)).
- **Inference only, with explicit trust controls:** µSwarm performs inference only (no distributed training), lets you lock any chat to **This device**, **My devices**, **Friends & Groups**, or **Anyone** (enforced server-side), scans locally for secrets and PII before sending off-device, checks strangers' requests before answering them (`blocked-terms.txt` and an optional safety model), and pauses sharing or stays private in one click.
- **Operator responsibility:** each node operator chooses which engines and open-weight models to download, seed or serve, and is solely responsible for complying with model licenses, intellectual-property rights, export regulations and the law where they run a node.

## License & Disclaimer

Released under the [MIT License](LICENSE).

This software is provided "as is", without warranty of any kind, express or implied, including but not limited to the warranties of merchantability, fitness for a particular purpose and noninfringement. Users are solely responsible for complying with the licenses of any models they download, seed or serve.

By running µSwarm, you acknowledge that:
- Your node publishes its network address on public Nostr relays and the BitTorrent DHT (unless you turn them off or stay in private groups), and connected peers exchange addresses with their peers.
- A prompt answered by a remote peer is visible to that peer's machine. In a Head-and-Tail split GPU Pool, helpers receive intermediate activations rather than plaintext directly, but a motivated helper can still reconstruct most or all of the prompt and reply from those activations — run a full model locally (or on devices you trust) whenever prompts must stay confidential.
- Every billed peer request produces a receipt both sides sign, shared across the network to work out each peer's standing.
- Model outputs are not guaranteed to be accurate or safe; you use this software entirely at your own risk.
