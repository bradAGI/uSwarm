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
  <a href="docs/16-pipeline-cluster.md">GPU Swarms</a> ·
  <a href="docs/06-api.md">API Reference</a> ·
  <a href="skills/uswarm/SKILL.md">Agent Skill</a> ·
  <a href="https://github.com/bradAGI/uswarm/releases">Releases</a>
</p>

> [!NOTE]
> **µSwarm** *(formerly Sidecar)* is under active development. Wire protocols, settings, and APIs may evolve between releases.

µSwarm is an open-source peer-to-peer client for open-weight AI models. Outside a pipeline cluster it runs no model itself: it connects to the inference servers you already run (`llama-server`, `mlx_lm.server`, vLLM, Ollama, LM Studio, radiance, or any OpenAI-compatible server), shares the models you choose with other µSwarm nodes, and answers OpenAI and Anthropic API requests on localhost, from your own engines or from peers. It can also download models over BitTorrent and split one large model across several machines.

---

## Quickstart

The full guide is [Getting Started](docs/03-install.md). The shortest ways to run a node:

- **Desktop app:** download the installer from [GitHub Releases](https://github.com/bradAGI/uswarm/releases): a `.exe` (or portable `.zip`) for Windows x64 and arm64, a `.dmg` or `.pkg` for macOS on Apple Silicon, and an `.AppImage`, `.deb`, `.rpm` or `.tar.gz` for Linux x64 and arm64. Unless a release says it is signed, Windows SmartScreen and macOS Gatekeeper warn the first time; [Getting Started](docs/03-install.md#desktop-app-recommended) says how to proceed, what each installer asks and how to uninstall. The app's page and API are on port 47600.
- **From source** (Node.js 22.18 or newer): the page and API are on http://localhost:8000.

  ```bash
  git clone https://github.com/bradAGI/uswarm.git
  cd uswarm
  npm ci && npm start
  ```

- **Docker:** `docker compose up -d --build` serves the page and API on http://localhost:8001. Open the `/?token=…` address from `docker compose logs` once ([Docker](docs/03-install.md#docker)).

Then add an engine under **Settings → Engines** (or `npm start -- --engine http://localhost:8080/v1`). See [Engines & Formats](docs/04-engines.md).

## Call a model

Point an OpenAI or Anthropic SDK, or a coding agent, at your node. A request runs on your own engine when you hold the model, and otherwise goes to a peer that shares it.

```python
from openai import OpenAI

# Desktop app: port 47600. CLI (`npm start`): port 8000.
client = OpenAI(base_url="http://127.0.0.1:47600/v1", api_key="uswarm")

reply = client.chat.completions.create(
    model="hf:Qwen/Qwen3-32B",
    messages=[{"role": "user", "content": "Explain pipelined LLM inference in one sentence."}],
)
print(reply.choices[0].message.content)
```

The node serves `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings` and Anthropic's `/v1/messages`, with streaming, reasoning, tool calls and images (images go to peers only when the peer allows them). See the [API page](docs/06-api.md), [Build on µSwarm](docs/07-build-on-uswarm.md) for samples of apps, tools and programs built on a node, or the [µSwarm agent skill](skills/uswarm/SKILL.md).

---

## What it does

- **Shares models with peers.** Nodes find each other through the BitTorrent Mainline DHT, Nostr relays, peer exchange and peers remembered from earlier runs, and connect over iroh QUIC. Models are private until you share them, and you can share with invite-only private groups instead of the public network. See [Network](docs/08-network.md) and [Choosing peers](docs/09-choosing-peers.md).
- **Keeps account in credit.** Peers earn credit by serving and spend it by asking. Each billed request ends with a receipt that both sides sign. Credit is not money. Paying for credit in USDC on Base is optional and off by default. See [Economy](docs/10-economy.md) and [Payments](docs/11-payments.md).
- **Downloads models.** From peers over QUIC, from Hugging Face over HTTPS, or over BitTorrent with Hugging Face as a web seed. A BitTorrent download of a named repository is checked file by file against Hugging Face's digests before it is kept. See [Getting Started](docs/03-install.md) and the [API page](docs/06-api.md#bittorrent).
- **Splits a large model across machines.** A pipeline cluster runs contiguous layers of one model on Apple Silicon (MLX), NVIDIA (CUDA) and AMD (ROCm) machines, each downloading only its own layers. In Head-and-Tail Shielded mode, on by default, your machine keeps the first and last layers, so helpers see neither the prompt nor the reply. Measured speeds are in [Pipeline clusters](docs/16-pipeline-cluster.md#measured-benchmarks). A llama.cpp RPC cluster across your own machines is in [Clusters](docs/15-cluster.md).
- **Checks licenses and content.** A model reaches the public network only when its license is known to allow sharing, or when you override that for a license that does not forbid it; other shared models reach only your groups. Requests from strangers pass a content check first. See [Safety and licenses](docs/12-safety-and-licenses.md).

---

## Documentation

| Section | Guides |
|---|---|
| **Learn** | [Getting Started](docs/03-install.md) · [Engines & Formats](docs/04-engines.md) · [How It Works](docs/01-how-it-works.md) · [FAQ](docs/20-faq.md) |
| **Scale & Network** | [GPU Swarms & Pipelines](docs/16-pipeline-cluster.md) · [LAN RPC Clusters](docs/15-cluster.md) · [Discovery & Private Swarms](docs/08-network.md) · [Peer Routing](docs/09-choosing-peers.md) |
| **Ratio & Safety** | [Swarm Ratio & Accounting](docs/10-economy.md) · [Optional USDC Settlement](docs/11-payments.md) · [Content Checks & Licenses](docs/12-safety-and-licenses.md) |
| **Reference & Ops** | [API Reference](docs/06-api.md) · [Build on µSwarm](docs/07-build-on-uswarm.md) · [Command Line](docs/05-cli.md) · [Reference](docs/19-reference.md) · [Glossary](docs/02-glossary.md) · [Agent Skill (`SKILL.md`)](skills/uswarm/SKILL.md) · [Settings](docs/17-settings.md) · [Server Deployment](docs/13-server.md) · [Operator's Guide](docs/14-operators.md) · [Development](docs/21-development.md) · [Architecture](docs/22-architecture.md) |

See [docs/README.md](docs/README.md) for the complete documentation map, and the [repository guide](docs/25-repository-guide.md) for every file in the repository and what it is for.

---

## Contributing & Security

- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/21-development.md](docs/21-development.md) (`npm test` runs the full suite).
- **Security:** Report vulnerabilities privately via [SECURITY.md](SECURITY.md).
- **Changes:** See [CHANGELOG.md](CHANGELOG.md). Contributors follow the [code of conduct](CODE_OF_CONDUCT.md). AI tools can start from [llms.txt](llms.txt).

## Open-Weight Scope & Compliance

µSwarm is open-source software under the [MIT License](LICENSE):

- **No central service, no hosted weights, no fees:** µSwarm trains no models, ships no model weights, runs no inference servers or trackers of its own, and takes no fee on payments.
- **Private and license-checked by default:** Local models are not shared until you choose to share them. A model is shared publicly only when its declared license is known to allow it, or when you override that for a license that does not forbid sharing. A license that forbids sharing blocks it everywhere.
- **Inference only:** µSwarm runs inference only, not training. Public GPU pools use Head-and-Tail Shielded mode. Requests from strangers pass a content check (`blocked-terms.txt`, or a safety model you configure), and you can pause sharing or leave the public network at any time.
- **Operator responsibility:** Each node operator independently chooses which engines and open-weight models to download, seed, or serve, and is solely responsible for complying with model licenses, intellectual-property rights, export regulations, and applicable local/federal laws.

## License & Disclaimer

Released under the [MIT License](LICENSE).

This software is provided "as is", without warranty of any kind, express or implied, including but not limited to the warranties of merchantability, fitness for a particular purpose, and noninfringement. Users are solely responsible for complying with the licenses of any models they download, seed, or serve.

By running µSwarm, you acknowledge that:
- Your node publishes its network address on public Nostr relays and the BitTorrent DHT (unless disabled or restricted to private swarms), and connected peers exchange addresses with their peers.
- A prompt answered by a single whole-model peer is visible to that peer's machine (use local execution or **Head-and-Tail Shielded** GPU swarms when prompts must stay on your device).
- Every billed peer request produces a receipt signed by both sides, which nodes pass to their peers to work out standing and credit.
- Model outputs are not guaranteed to be accurate or safe; you use this software entirely at your own risk.
