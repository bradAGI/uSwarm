<p align="center">
  <img src="uswarm.jpg" alt="µSwarm — BitTorrent for Open-Weight AI · P2P GPU Swarms" width="100%" />
</p>

<h1 align="center">µSwarm</h1>

<p align="center">
  <strong>Open-source peer-to-peer client for open-weight AI — BitTorrent model distribution &amp; private cross-vendor GPU pooling.</strong>
</p>

<p align="center">
  <a href="docs/README.md">Documentation</a> ·
  <a href="docs/install.md">Quickstart</a> ·
  <a href="docs/pipeline-cluster.md">GPU Swarms</a> ·
  <a href="docs/api.md">API Reference</a> ·
  <a href="skills/uswarm/SKILL.md">Agent Skill</a> ·
  <a href="https://github.com/bradAGI/uswarm/releases">Releases</a>
</p>

> [!NOTE]
> **µSwarm** *(formerly Sidecar)* is under active development. Wire protocols, settings, and APIs may evolve between releases.

**µSwarm** is a lightweight, open-source desktop P2P utility for running and distributing **open-weight AI models**. Pull and seed **138,000+ open-weight models over standard BitTorrent** (with direct Hugging Face BEP-19 web-seeds and SHA-256 verification), connect the local inference engines you already run (`llama-server`, `mlx_lm.server`, `vLLM`, `LM Studio`, `radiance`), and pool your own or community **Apple Silicon (MLX) + NVIDIA CUDA + AMD ROCm** GPUs into private or public inference swarms — all behind drop-in **OpenAI & Anthropic** APIs on localhost.

---

## Quickstart

### 1. Install

Download **µSwarm** for **macOS (Apple Silicon)**, **Windows (x64)**, or **Linux (AppImage)** from [GitHub Releases](https://github.com/bradAGI/uswarm/releases), or run from source (**Node.js 22+**):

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

Streaming, reasoning traces, tool calling, vision inputs, embeddings, and Anthropic `/v1/messages` work out of the box. See the [API Reference](docs/api.md) or load the [µSwarm Agent Skill](skills/uswarm/SKILL.md).

---

## Core Capabilities

| Capability | How it works |
|---|---|
| **Pure BitTorrent Model Seeding** | Browse and pull **138,000+ verified model magnets** (GGUF, MLX, Safetensors, LoRA) with live P2P **Seeds / Leechers** scraped directly via **BEP-15 UDP tracker** and **BEP-33 Mainline DHT** (zero centralized API calls), plus direct **Hugging Face BEP-19 HTTP web-seeds** and SHA-256 verification. Downloaded models auto-seed from `models_dir`. |
| **Cross-Vendor GPU Layer Swarms** | Split giant `.safetensors` models (**Qwen4 / Qwen3**, **DeepSeek-V3/R1**, **Kimi-K2.5**, **Llama 3/4**, **Gemma 2/3**) across mixed **Apple MLX**, **NVIDIA CUDA (RTX 3090/4090/5090, L4, L40S, H100)**, and **AMD ROCm** GPUs over pinned **TLS 1.3** (`14.2 Gbps`) with encrypted **iroh QUIC** fallback. Each machine downloads **only its own layer shards** and respects your unified-memory / VRAM cap. |
| **WAN Speed Stack** | Combines **Minimum-Hop Greedy Packing** + **Auto-INT4** hop reduction, **Pairwise-RTT Shortest-Ring TSP**, **EAGLE-3 & Native MTP Speculative Trees** (verifying 8–20 branching tokens per RTT with KV compaction), **Fused Triton Block-FP8 & INT4 MoE kernels**, **Async Double-Buffered WAN Lookahead**, and continuous micro-batch overlap. |
| **Shielded Privacy & Co-op Access** | In **Head-and-Tail Shielded** mode (always enforced on public swarms), your machine runs the opening embedding layers and final sampling layers locally — remote helpers only execute middle layers and **never see raw prompts or answers**. Contributors automatically get symmetric local API access to the pooled model. |
| **Zero-Coordinator P2P & Swarm Ratio** | Peers discover each other via **BitTorrent Mainline DHT**, **Nostr relays**, **authenticated peer exchange**, and remembered peers, with invite-only **Private Swarms** and 6-digit **My Devices** pairing. Usage is governed by a free, classic BitTorrent-style **Swarm Ratio** backed by signed receipts (no wallet or crypto required; optional Base USDC settlement is hidden under Settings). |

---

## Performance

- **Single-peer / local hosting (0 hops):** Network ping is paid **once** before the first token — tokens stream at **100% of native GPU speed**.
- **Split-model WAN GPU Swarms:** Tested across real cross-country **us-east ↔ us-west (~58–87 ms RTT)** and **regional (~30 ms RTT)** internet links:

| Workload | Topology | Measured Speed | Context |
|---|---|---|---|
| **LAN tensor lane** | Pinned TLS 1.3 loopback | **14.22 Gbps** | Zero-copy framing (~95–98% of local multi-GPU speed) |
| **Budget MoE WAN (`87.3 ms` RTT, Auto-INT4)** | `2× L4` (`Qwen4-35B-A3B`, `$1.60/hr`) | **8.92 tok/s** (`B=1` MTP+Lookahead Code) · **111.3 tok/s** (`B=32`) | **67% of LAN** (`13.32` LAN Code) · **3.0×–6.8×** tok/s/$ vs. `4× L4 FP8` · beats `2× L40S` batched (`83.3` @ `$3.90/hr`) |
| **Batched Multi-User (`B=256`, 30 ms WAN)** | `2× H100` (`Qwen3-32B`) | **3,569 tok/s** | **~100% of LAN** (`3,548 tok/s` local) — ping hidden by micro-batching |
| **Batched Multi-User (`B=512`, 60 ms WAN)** | `4× H100` (`Qwen3-32B`) | **3,944 tok/s** | **64.4% of LAN** across cross-country coast-to-coast WAN |
| **Single-User Speculative (Code, 62.5 ms WAN)** | `2× H100` (`Qwen3-32B`) | **50.1 tok/s** | **143% of single-GPU plain LAN** (`35.0 tok/s`) over coast-to-coast WAN |
| **Cross-Vendor Mac + Cloud GPU (`43.1 ms` WAN)** | `Apple MLX Q4` ↔ `L40S FP8` | **43.4 tok/s** (`B=1`) · **212.0 tok/s** (`B=16`) | **1.87×** past the `1000 / RTT` 1-token-per-ping ceiling |
| **Shielded Privacy (`B=1`, `43.1 ms` WAN)** | `Mac [0..5)` → `L40S [5..23)` → `Mac [23..28)` | **Matches unshielded** | Prompts & outputs stay 100% on your device |

---

## Documentation

| Section | Guides |
|---|---|
| **Learn** | [Getting Started](docs/install.md) · [Engines & Formats](docs/engines.md) · [How It Works](docs/how-it-works.md) · [FAQ](docs/faq.md) |
| **Scale & Network** | [GPU Swarms & Pipelines](docs/pipeline-cluster.md) · [LAN RPC Clusters](docs/cluster.md) · [Discovery & Private Swarms](docs/network.md) · [Peer Routing](docs/choosing-peers.md) |
| **Ratio & Safety** | [Swarm Ratio & Accounting](docs/economy.md) · [Optional USDC Settlement](docs/payments.md) · [Content Checks & Licenses](docs/safety-and-licenses.md) |
| **Reference & Ops** | [API Reference](docs/api.md) · [Agent Skill (`SKILL.md`)](skills/uswarm/SKILL.md) · [Settings](docs/settings.md) · [Server Deployment](docs/server.md) · [Operator's Guide](docs/OPERATORS.md) · [Development](docs/development.md) |

See [docs/README.md](docs/README.md) for the complete documentation map.

---

## Contributing & Security

- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/development.md](docs/development.md) (`npm test` runs the full suite).
- **Security:** Report vulnerabilities privately via [SECURITY.md](SECURITY.md).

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
