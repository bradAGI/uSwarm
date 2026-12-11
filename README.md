<p align="center">
  <img src="sidecar.png" alt="Sidecar Banner" width="100%" />
</p>

# Sidecar: peer-to-peer inference & verified model sharing

**Documentation:** [docs](docs/README.md) · [Pipeline Cluster](docs/pipeline-cluster.md) · [API](docs/api.md) · [Settings](docs/settings.md) · [Operator's guide](docs/OPERATORS.md)

> **Experimental** — this project is under active development and not yet stable.

Sidecar connects your local inference servers (`llama-server`, `mlx_lm.server`, `vLLM`, `radiance`, `LM Studio`, or any OpenAI-compatible server) to an encrypted peer-to-peer network over **iroh QUIC** — and lets you pool heterogeneous GPUs across machines into one unified model:

- **Unified Encrypted Pipeline Clusters (Apple MLX · NVIDIA CUDA · AMD ROCm):** Split large `.safetensors` models (Qwen4/Qwen4-MoE, Qwen3/3.5, Llama 3/4, Gemma 2/3, DeepSeek-V3, Mixtral, Phi-3/4) across mixed Macs and Linux/Windows GPUs over **pinned TLS 1.3 (up to 14+ Gbps)** with automatic iroh QUIC NAT fallback. Includes empirical DRAM bandwidth layer splitting, continuous GPU micro-batching, Head-and-Tail Shielded privacy (prompts & output tokens stay local), symmetric co-op access for layer contributors, automatic per-layer shard downloads, and Petals-style hot failover.
- **Peer-to-peer inference:** Chat or call your local OpenAI- and Anthropic-compatible API. Requests run on your own device when you hold the model, or route automatically to the best peer that serves it — accounted in free peer credits with signed receipts and optional Base USDC top-up/payout via x402.
- **Direct encrypted P2P model distribution:** Discover and download verified **GGUF** (single & split), **MLX / Hugging Face safetensors**, **`.rad`**, and **LoRA** adapters directly from Sidecar peers over secondary QUIC streams — with automatic **Hugging Face HTTPS** fallback (verified against official LFS SHA-256 checksums and a strict static-file allowlist that never pulls `.py` scripts or pickle checkpoints). Every downloaded model automatically seeds to the Sidecar swarm from `models_dir`, even with no inference engine running.
- **Three independent discovery layers:** Mainline DHT, Nostr relays, and authenticated peer exchange (plus remembered peers).

A credit is a unit for counting work, 10,000 base units to a credit (the API, `settings.json` and receipts count base units); it is not money, has no cash value and is never cashed out. Optional USDC payments on Base live in the Wallet tab and are off by default.

| | |
|---|---|
| ![Discover models on the P2P swarm and Hugging Face](docs/screenshots/discover.png) | ![Models on this device and on the network](docs/screenshots/models.png) |

## Documentation

**Read the [Sidecar docs](docs/README.md)**: getting started, how routing, credit and prices work, the local API, and every setting.

## Installation

Sidecar needs [Node.js](https://nodejs.org) 22 or newer, on macOS (Apple Silicon), Linux (x64 or arm64) or Windows (x64 or arm64).

```bash
git clone https://github.com/bradAGI/sidecar.git
cd sidecar
npm install
npm run desktop                                   # the desktop app
npm start -- --engine http://localhost:8080/v1    # or headless, with the page at http://localhost:8000
```

Prebuilt desktop installers for macOS, Windows, and Linux are published on [GitHub Releases](https://github.com/bradAGI/sidecar/releases). On macOS, unsigned builds can be cleared with `xattr -cr /Applications/Sidecar.app`. Docker, servers, and headless installs are in [Getting started](docs/install.md) and [Run on a server](docs/server.md).

## Use it from your code

Point any OpenAI or Anthropic SDK at your node. No key is checked, but the SDKs want one.

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
reply = client.chat.completions.create(
    model="hf:Qwen/Qwen3-8B",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(reply.choices[0].message.content)
```

The desktop app listens on port 47600 instead of 8000. To let friends use your node from elsewhere, give them [API keys](docs/api.md#api-keys). Tools, images, embeddings, streaming and Anthropic's `/v1/messages` are in the [API reference](docs/api.md).

## License & disclaimer

This software is provided "as is", without warranty of any kind, express or implied, including but not limited to the warranties of merchantability, fitness for a particular purpose, and noninfringement. In no event shall the authors or copyright holders be liable for any claim, damages, or other liability, whether in an action of contract, tort, or otherwise, arising from, out of, or in connection with the software or the use or other dealings in the software. Users are responsible for complying with the licenses of any models they use.

By using Sidecar, you acknowledge that:
- Your node posts its IP addresses on public Nostr relays and announces itself in the BitTorrent DHT, where peers and anyone else can read them, and the peers you connect to pass your address on to their peers
- A prompt answered by a peer is read by that peer's machine
- Every request a peer answers for you, or you for a peer, leaves a signed receipt that travels across the network: who served whom, how much, on which model and when
- Model inference results are not guaranteed to be accurate or safe
- The authors are not responsible for any content generated or transmitted through this software
- You use this software entirely at your own risk
