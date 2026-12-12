<p align="center">
  <img src="sidecar.png" alt="Sidecar — peer-to-peer AI inference and model sharing" width="100%" />
</p>

<h1 align="center">Sidecar</h1>

<p align="center">
  <strong>Peer-to-peer AI inference, cross-vendor GPU pooling, and verified P2P model distribution.</strong>
</p>

<p align="center">
  <a href="docs/README.md">Docs</a> ·
  <a href="docs/pipeline-cluster.md">Pipeline Clusters</a> ·
  <a href="docs/api.md">API Reference</a> ·
  <a href="docs/settings.md">Settings</a> ·
  <a href="docs/OPERATORS.md">Operator's Guide</a> ·
  <a href="https://github.com/bradAGI/sidecar/releases">Releases</a>
</p>

> **Experimental** — Sidecar is under active development and not yet stable.

Sidecar connects your local inference engines (`llama-server`, `mlx_lm.server`, `vLLM`, `radiance`, `LM Studio`, or any OpenAI-compatible server) to an encrypted peer-to-peer swarm over **iroh QUIC** — and lets you pool heterogeneous Apple Silicon, NVIDIA, and AMD GPUs across machines into one unified model.

## What Sidecar Does

- **Unified Cross-Vendor Pipeline Clusters (Apple MLX · NVIDIA CUDA · AMD ROCm)**
  Split large `.safetensors` models across mixed Macs, Linux boxes, and Windows GPUs over a pinned **TLS 1.3 direct tensor lane** (up to **14.2 Gbps** on LAN) with automatic **iroh QUIC** NAT fallback. Supports **Qwen4 / Qwen4-MoE**, **Qwen3 / 3.5**, **Llama 3 / 4**, **Gemma 2 / 3**, **DeepSeek-V3**, **Mixtral**, **Phi-3 / 4**, and most Hugging Face CausalLM checkpoints.
  - Empirical DRAM-bandwidth layer splitting, **MLX Q4** + **CUDA/ROCm FP8 & INT4** quantization, and **MXFP8** activation compression
  - Continuous GPU batching, **WAN micro-batch overlap**, and **speculative decoding** (draft model, prompt-lookup N-gram, and multi-branch tree verification)
  - Automatic **per-layer `.safetensors` shard downloads** (pull only the shards for your assigned layers) and **Petals-style hot failover**

- **Head-and-Tail Shielded Privacy & Symmetric Co-op Access**
  In Shielded mode, your device owns the first layers (embeddings) and last layers (`lm_head` + sampling) locally — remote helpers only execute middle transformer layers and **never see raw prompts or output tokens**. Peers contributing layers to a pooled model automatically receive symmetric local access to that model through an OpenAI-compatible bridge.

- **Verified P2P Model Distribution (+ Hugging Face HTTPS Fallback)**
  Discover and pull **GGUF** (single & split), **MLX / Hugging Face `.safetensors`**, **`.rad`**, and **LoRA** adapters directly from peers over encrypted QUIC streams. When no peer seeds a model yet, Sidecar falls back seamlessly to **Hugging Face HTTPS**, verifying official LFS **SHA-256** checksums under a strict static-file allowlist (never pulling `.py` code or pickle checkpoints). Every downloaded model automatically seeds to the swarm from `models_dir`, even without a running inference engine.

- **Drop-In Local OpenAI & Anthropic APIs**
  Chat in the desktop app or point any OpenAI or Anthropic SDK at your node (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/messages` with streaming, reasoning traces, tool calling, and images). Requests run locally whenever you hold the model, or route automatically to the fastest eligible peer.

- **Free Peer Credits by Default (Optional Base USDC Wallet)**
  Peer accounting works out of the box with free credits and cryptographically signed receipts (10,000 base units = 1 credit; not money, no cash value). An optional 1-screen **Wallet** tab with built-in Base defaults lets you turn on USDC payouts, auto-pay with a daily spend cap, or withdraw USDC on-chain via **x402** whenever you choose.

- **Zero-Coordinator Discovery**
  Peers find each other via three independent layers: **BitTorrent Mainline DHT**, **Nostr relays**, and **authenticated peer exchange** (plus remembered peers).

| Discover (Swarm + Hugging Face) | Models (Local + Network) |
|---|---|
| ![Discover models on the P2P swarm and Hugging Face](docs/screenshots/discover.png) | ![Models on this device and on the network](docs/screenshots/models.png) |

## Measured Performance

- **Whole-model P2P inference (default):** When a single peer holds the model, network ping is paid **once** before the first token — tokens then stream at **100% of the provider's native GPU speed**.
- **Split-model Pipeline Clusters:** Used only when a model is too large for one machine (e.g. 32B–671B across mixed Macs and NVIDIA/AMD GPUs). Below is our end-to-end protocol overhead benchmark (`Qwen/Qwen3-0.6B`, chosen to expose transport overhead rather than GPU compute) across an Apple **M5 Max** (MLX Q4) and a cloud **NVIDIA L40S 48 GB** (CUDA `torchao-fp8` on Modal) over a real **43.1 ms** public internet link:

| Scenario | Topology | Throughput | Why it matters |
|---|---|---|---|
| **LAN direct tensor lane** | Pinned TLS 1.3 loopback | **14.22 Gbps** | Zero-copy tensor framing (~95–98% of local multi-GPU speed on 32B–70B models) |
| **LAN multi-user (`B=8`)** | 2-stage Apple MLX Q4 | **1,480.5 tok/s** | Continuous GPU batching |
| **LAN cross-vendor (`B=8`)** | Apple MLX → PyTorch | **669.0 tok/s** | 1-ULP BF16 parity across vendors |
| **Real WAN speculative (`B=1`, `k=8`)** | Mac MLX Q4 ↔ L40S FP8 (`43.1 ms` RTT) | **43.4 tok/s** | **1.87× faster than the `23.2 tok/s` 1-token-per-ping physics limit** (`4.2×` over plain WAN) |
| **Real WAN multi-user (`B=16`)** | Mac MLX Q4 ↔ L40S FP8 (overlapped) | **212.0 tok/s** | Micro-batch overlap hides WAN ping (**20.6×** plain single-user) |
| **Real WAN Shielded (`B=1`)** | Mac `[0..5)` → L40S `[5..23)` → Mac `[23..28)` | **12.0 tok/s** | Matches plain WAN (`12.6 tok/s`, vs `23.2 tok/s` ping ceiling) while prompts & output tokens stay 100% local |

See [docs/pipeline-cluster.md](docs/pipeline-cluster.md) for architecture details, wire format, and tuning.

## Installation

### Desktop App (Recommended)

Download prebuilt installers for **macOS (Apple Silicon)**, **Windows (x64 / arm64)**, and **Linux (x64 / arm64)** from [GitHub Releases](https://github.com/bradAGI/sidecar/releases).

> **macOS note:** Releases are currently ad-hoc signed (not notarized). If macOS Gatekeeper blocks the first launch, clear the quarantine attribute once:
> ```bash
> xattr -cr /Applications/Sidecar.app
> ```

### Run From Source

Requires [Node.js](https://nodejs.org) **22+** (macOS Apple Silicon, Linux x64/arm64, or Windows x64/arm64):

```bash
git clone https://github.com/bradAGI/sidecar.git
cd sidecar
npm install

npm run desktop                                   # desktop app (API on http://127.0.0.1:47600)
npm start -- --engine http://localhost:8080/v1    # headless CLI (UI + API on http://127.0.0.1:8000)
```

For Docker, systemd, headless servers, and managed `llama-server` setup, see [Getting started](docs/install.md) and [Run on a server](docs/server.md).

## Use It From Your Code

Point any OpenAI or Anthropic SDK at your local Sidecar node (no API key is required on localhost, though SDKs ask for a placeholder):

```python
from openai import OpenAI

# Desktop app listens on port 47600; CLI (`npm start`) listens on port 8000
client = OpenAI(base_url="http://127.0.0.1:47600/v1", api_key="unused")

reply = client.chat.completions.create(
    model="hf:Qwen/Qwen3-8B",
    messages=[{"role": "user", "content": "Hello from Sidecar!"}],
)
print(reply.choices[0].message.content)
```

To share your node with teammates or remote machines, issue scoped [API keys](docs/api.md#api-keys). Streaming, reasoning traces, tools, vision inputs, embeddings, and Anthropic's `/v1/messages` are documented in the [API reference](docs/api.md).

## Documentation

| Guide | What's inside |
|---|---|
| [Getting started](docs/install.md) | Desktop install, CLI, Docker, and connecting engines |
| [Pipeline clusters](docs/pipeline-cluster.md) | Cross-vendor MLX/CUDA/ROCm pooling, Shielded mode, speculative decoding, and tuning |
| [How it works](docs/how-it-works.md) | Wire protocol, identity, model fingerprinting, and P2P architecture |
| [API reference](docs/api.md) | OpenAI & Anthropic endpoints, routing headers, limits, and API keys |
| [Economy & credits](docs/economy.md) | Credit lines, pricing, signed receipts, and routing |
| [Optional USDC payments](docs/payments.md) | Base x402 payouts, auto-pay caps, facilitator setup, and withdrawals |
| [Safety & licenses](docs/safety-and-licenses.md) | Content checks, model license rules, and safe static-file downloads |
| [Settings](docs/settings.md) | Every `settings.json` option and CLI flag |
| [Operator's guide](docs/OPERATORS.md) | Security boundaries, threat model, and running public nodes |

## Contributing & Security

- Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/development.md](docs/development.md) (`npm test` runs the full suite).
- To report a security issue privately, follow [SECURITY.md](SECURITY.md).

## License & Disclaimer

Licensed under the [MIT License](LICENSE).

This software is provided "as is", without warranty of any kind, express or implied, including but not limited to the warranties of merchantability, fitness for a particular purpose, and noninfringement. In no event shall the authors or copyright holders be liable for any claim, damages, or other liability, whether in an action of contract, tort, or otherwise, arising from, out of, or in connection with the software or the use or other dealings in the software. Users are responsible for complying with the licenses of any models they use.

By using Sidecar, you acknowledge that:
- Your node posts its IP addresses on public Nostr relays and announces itself in the BitTorrent DHT, where peers and anyone else can read them, and the peers you connect to pass your address on to their peers
- A prompt answered by a single whole-model peer is read by that peer's machine (use Head-and-Tail Shielded pipeline clusters or local execution when prompts must stay on your device)
- Every request a peer answers for you, or you for a peer, leaves a signed receipt that travels across the network: who served whom, how much, on which model and when
- Model inference results are not guaranteed to be accurate or safe
- The authors are not responsible for any content generated or transmitted through this software
- You use this software entirely at your own risk
