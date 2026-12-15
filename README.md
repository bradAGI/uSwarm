<p align="center">
  <img src="docs/assets/uswarm.jpg" alt="µSwarm" width="100%" />
</p>

<h1 align="center">µSwarm</h1>

<p align="center">
  <a href="docs/README.md">Documentation</a> ·
  <a href="docs/03-install.md">Install</a> ·
  <a href="docs/06-api.md">API</a> ·
  <a href="skills/uswarm/SKILL.md">Agent skill</a> ·
  <a href="https://github.com/bradAGI/uswarm/releases">Releases</a>
</p>

µSwarm (formerly Sidecar) is an open-source peer-to-peer client for open-weight AI models. It
connects the inference engines you run to a network of other nodes, and answers OpenAI and
Anthropic API requests on your machine, from your own engines or from peers that share the model.

> [!NOTE]
> µSwarm is under active development. The wire protocol, settings and APIs may change between
> releases.

## Quickstart

- **Desktop app:** download it from [GitHub Releases](https://github.com/bradAGI/uswarm/releases)
  for Windows (x64, arm64), macOS (Apple Silicon) or Linux (x64, arm64). Unsigned builds warn on
  first launch; [Install](docs/03-install.md#desktop-app-recommended) says how to proceed. The page
  and API are on port 47600.
- **From source**, with Node.js 22.18 or newer; the page and API are on http://localhost:8000:

  ```bash
  git clone https://github.com/bradAGI/uswarm.git
  cd uswarm
  npm ci && npm start -- --engine http://localhost:11434/v1
  ```

- **Docker:** `docker compose up -d --build` serves the page and API on http://localhost:8001,
  published on loopback only ([Docker](docs/03-install.md#docker)).
- **Server:** `scripts/install.sh` installs a node as the `uswarm` service on Linux or macOS
  ([Run on a server](docs/13-server.md)).

Then add an engine under **Settings → Engines** ([Engines](docs/04-engines.md)), and check the node
with `uswarm status`, `uswarm models` and `uswarm doctor` ([The command line](docs/05-cli.md)).

## Call a model

```python
from openai import OpenAI

# Desktop app: port 47600. CLI node: port 8000.
client = OpenAI(base_url="http://127.0.0.1:47600/v1", api_key="uswarm")

reply = client.chat.completions.create(
    model="hf:Qwen/Qwen3-32B",
    messages=[{"role": "user", "content": "Explain pipelined LLM inference in one sentence."}],
)
print(reply.choices[0].message.content)
```

The node serves `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings` and Anthropic's
`/v1/messages`, with streaming, reasoning, tool calls and images ([API](docs/06-api.md),
[Build on µSwarm](docs/07-build-on-uswarm.md)).

## What it does

- **Shares models with peers.** Nodes find each other through the BitTorrent DHT, Nostr relays and
  peer exchange, and connect over iroh QUIC. Models are private until you share them, publicly or
  with invite-only private groups ([Network](docs/08-network.md)).
- **Counts work in credits.** Peers earn credits by serving and spend them by asking; each billed
  request ends with a receipt both sides sign. Credit is not money. Buying credit with USDC is
  optional and off ([Economy](docs/10-economy.md), [Payments](docs/11-payments.md)).
- **Downloads models** from peers, over BitTorrent, or from Hugging Face. A BitTorrent download of a
  named repository is checked file by file against Hugging Face's digests ([Install](docs/03-install.md)).
- **Splits a large model across machines.** A GPU Pool runs layers of one model on Apple Silicon,
  NVIDIA and AMD GPUs; a Cluster runs a GGUF model across your own machines with llama.cpp RPC
  ([GPU Pool](docs/16-pipeline-cluster.md), [Cluster](docs/15-cluster.md)).
- **Checks licenses and content.** A model reaches the public network only when its license allows
  it, or on your override where the license does not forbid it. Strangers' requests pass a content
  check first ([Safety and licenses](docs/12-safety-and-licenses.md)).

µSwarm is not an inference engine: it drives the ones you run, and can start llama-server, Ollama or
the GPU Pool's workers for you.

## Documentation

[docs/README.md](docs/README.md) lists every page; the [repository guide](docs/25-repository-guide.md)
lists every file. AI tools can start from [llms.txt](llms.txt).

## Contributing and security

- [CONTRIBUTING.md](CONTRIBUTING.md) and [Development](docs/21-development.md) for changes;
  contributors follow the [code of conduct](CODE_OF_CONDUCT.md).
- [SECURITY.md](SECURITY.md) for reporting a vulnerability privately.
- [CHANGELOG.md](CHANGELOG.md) for what changed.

## License and responsibility

- µSwarm is released under the [MIT License](LICENSE), provided "as is", without warranty of any
  kind.
- It trains no models, ships no weights, operates no hosted service or tracker, and takes no fee on
  payments.
- Each operator chooses which models to download, seed or serve, and is solely responsible for
  complying with their licenses and with the law where they run a node.
- On the public network your node announces its address, and a peer that answers a prompt sees it. What peers and
  the network can see is in the [Operator's guide](docs/14-operators.md).
- Model outputs may be wrong or unsafe; you use them at your own risk.
