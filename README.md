<p align="center">
  <img src="sidecar.png" alt="Sidecar" width="100%" />
</p>

<h1 align="center">Sidecar</h1>

<p align="center">
  <strong>Peer-to-peer AI inference, cross-vendor GPU pooling, and verified model sharing.</strong>
</p>

<p align="center">
  <a href="docs/README.md">Documentation</a> ·
  <a href="docs/install.md">Quickstart</a> ·
  <a href="docs/pipeline-cluster.md">Pipeline Clusters</a> ·
  <a href="docs/api.md">API Reference</a> ·
  <a href="https://github.com/bradAGI/sidecar/releases">Releases</a>
</p>

> [!NOTE]
> Sidecar is under active development. The wire protocol, settings, and APIs may evolve between releases.

Sidecar turns the inference servers you already run (`llama-server`, `mlx_lm.server`, `vLLM`, `LM Studio`, `radiance`, or any OpenAI-compatible server) into an encrypted **iroh QUIC** peer-to-peer network — with drop-in OpenAI & Anthropic APIs, verified P2P model distribution, and unified **Apple MLX + NVIDIA CUDA + AMD ROCm** pipeline clusters.

---

## Quickstart

### 1. Install

Download the desktop app for **macOS (Apple Silicon)**, **Windows**, or **Linux** from [GitHub Releases](https://github.com/bradAGI/sidecar/releases), or run from source (requires **Node.js 22+**):

```bash
git clone https://github.com/bradAGI/sidecar.git
cd sidecar
npm install

npm run desktop                                  # Desktop app (API on :47600)
npm start -- --engine http://localhost:8080/v1   # Headless CLI (UI + API on :8000)
```

> [!TIP]
> macOS releases are ad-hoc signed. If Gatekeeper blocks first launch, clear quarantine once:
> ```bash
> xattr -cr /Applications/Sidecar.app
> ```

### 2. Call Any Local or Swarm Model

Point any OpenAI or Anthropic SDK at your local node. Requests run locally whenever you hold the model, or route automatically to the fastest eligible peer.

```python
from openai import OpenAI

# Desktop app listens on :47600 · CLI (`npm start`) listens on :8000
client = OpenAI(base_url="http://127.0.0.1:47600/v1", api_key="unused")

reply = client.chat.completions.create(
    model="hf:Qwen/Qwen3-8B",
    messages=[{"role": "user", "content": "Explain pipeline parallelism in one sentence."}],
)
print(reply.choices[0].message.content)
```

Streaming, reasoning traces, tool calling, vision inputs, embeddings, and Anthropic `/v1/messages` work out of the box. See the [API Reference](docs/api.md).

---

## Core Capabilities

| Capability | How it works |
|---|---|
| **Cross-Vendor GPU Pooling** | Split `.safetensors` models (Qwen4/3, Llama 3/4, Gemma 2/3, DeepSeek-V3, Mixtral, Phi-3/4) across mixed **Apple MLX**, **NVIDIA CUDA**, and **AMD ROCm** nodes over pinned **TLS 1.3** (`14.2 Gbps`) with automatic iroh QUIC fallback. Includes MLX Q4 / CUDA FP8+INT4 quantization, speculative decoding, WAN micro-batch overlap, per-layer shard pulls, and hot failover. |
| **Shielded Privacy & Co-op Access** | In **Head-and-Tail Shielded** mode, your machine runs embeddings and final sampling locally so remote peers only execute middle layers and never see raw prompts or output tokens. Layer contributors automatically get symmetric local API access to the pooled model. |
| **Verified P2P Model Distribution** | Pull **GGUF**, **MLX / Hugging Face `.safetensors`**, **`.rad`**, and **LoRA** weights directly from peers over encrypted QUIC — with automatic **Hugging Face HTTPS** fallback verified against LFS SHA-256 checksums (never pulls `.py` code or pickle files). Downloaded models auto-seed from `models_dir`. |
| **Zero-Coordinator Discovery** | Nodes find each other independently via **BitTorrent Mainline DHT**, **Nostr relays**, **authenticated peer exchange**, and remembered peers. Supports invite-only **Private Groups** with signed rosters. |
| **Free Credits + Optional Base USDC** | Peer accounting uses free signed receipts and credits by default (`10,000` base units = `1` credit; no cash value). An optional 1-screen **Wallet** adds Base USDC payouts, auto-pay with daily caps, and on-chain withdrawals via **x402**. |

| Discover (Swarm + Hugging Face) | Models (Local + Network) |
|---|---|
| ![Discover models on the P2P swarm and Hugging Face](docs/screenshots/discover.png) | ![Models on this device and on the network](docs/screenshots/models.png) |

---

## Performance

- **Whole-model P2P (default):** When one peer holds the model, network ping is paid **once** before the first token — tokens stream at **100% of that peer's native GPU speed**.
- **Split-model Pipeline Clusters:** Used when a model doesn't fit on one machine. Below are end-to-end transport benchmarks (`Qwen/Qwen3-0.6B`, chosen to expose protocol overhead) between an **Apple M5 Max** (MLX Q4) and a cloud **NVIDIA L40S 48 GB** (CUDA `torchao-fp8`) over a real **43.1 ms** public internet link:

| Workload | Topology | Measured Speed | Context |
|---|---|---|---|
| **LAN tensor lane** | Pinned TLS 1.3 loopback | **14.22 Gbps** | Zero-copy framing (~95–98% of local multi-GPU speed on 32B–70B) |
| **LAN batched (`B=8`)** | 2-stage Apple MLX Q4 | **1,480.5 tok/s** | Continuous GPU batching |
| **LAN cross-vendor (`B=8`)** | Apple MLX → PyTorch | **669.0 tok/s** | 1-ULP BF16 parity across vendors |
| **WAN speculative (`B=1`, `k=8`)** | Mac MLX Q4 ↔ L40S FP8 (`43.1 ms` RTT) | **43.4 tok/s** | **1.87×** past the `23.2 tok/s` 1-token-per-ping physics ceiling (`4.2×` plain WAN) |
| **WAN batched (`B=16`)** | Mac MLX Q4 ↔ L40S FP8 (overlapped) | **212.0 tok/s** | Micro-batch overlap hides WAN ping (**20.6×** plain single-user) |
| **WAN Shielded (`B=1`)** | Mac `[0..5)` → L40S `[5..23)` → Mac `[23..28)` | **12.0 tok/s** | Matches plain WAN (`12.6 tok/s`) with prompts & outputs 100% local |

---

## Documentation

| Section | Guides |
|---|---|
| **Learn** | [Getting Started](docs/install.md) · [Engines & Formats](docs/engines.md) · [How It Works](docs/how-it-works.md) · [FAQ](docs/faq.md) |
| **Scale & Network** | [Pipeline Clusters](docs/pipeline-cluster.md) · [LAN RPC Clusters](docs/cluster.md) · [Discovery & Groups](docs/network.md) · [Peer Routing](docs/choosing-peers.md) |
| **Economy & Safety** | [Credits & Pricing](docs/economy.md) · [Optional USDC Wallet](docs/payments.md) · [Content Checks & Licenses](docs/safety-and-licenses.md) |
| **Reference & Ops** | [API Reference](docs/api.md) · [Settings](docs/settings.md) · [Server Deployment](docs/server.md) · [Operator's Guide](docs/OPERATORS.md) · [Development](docs/development.md) |

See [docs/README.md](docs/README.md) for the complete documentation map.

---

## Contributing & Security

- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/development.md](docs/development.md) (`npm test` runs the full suite).
- **Security:** Report vulnerabilities privately via [SECURITY.md](SECURITY.md).

## License & Disclaimer

Released under the [MIT License](LICENSE).

This software is provided "as is", without warranty of any kind, express or implied, including but not limited to the warranties of merchantability, fitness for a particular purpose, and noninfringement. In no event shall the authors or copyright holders be liable for any claim, damages, or other liability arising from the software or its use. Users are solely responsible for complying with the licenses of any models they use or share.

By running Sidecar, you acknowledge that:
- Your node publishes its network address on public Nostr relays and the BitTorrent DHT (unless disabled or restricted to private groups), and connected peers exchange addresses with their peers.
- A prompt answered by a single whole-model peer is visible to that peer's machine (use local execution or **Head-and-Tail Shielded** pipeline clusters when prompts must stay on your device).
- Every peer-served request produces a signed receipt (who served whom, how much, on which model, and when) shared across the network.
- Model outputs are not guaranteed to be accurate or safe; you use this software entirely at your own risk.
