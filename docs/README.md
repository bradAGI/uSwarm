# µSwarm documentation

µSwarm connects the inference engines you run to a peer-to-peer network over
iroh QUIC, and answers OpenAI and Anthropic API requests on your machine, from your engines or
from peers.

![Chat in the dark theme](screenshots/chat-dark.png)

## Contents

The pages are numbered in reading order. Each ends with links to the one before and after it.
Words used throughout are defined in the [glossary](02-glossary.md).

### Understand

| # | Page | What it covers |
|---|---|---|
| 01 | [How it works](01-how-it-works.md) | Exact-weight fingerprints, listings, quantization, sharing and credit, the Models list and the chat |
| 02 | [Glossary](02-glossary.md) | Every term µSwarm uses, with the page that explains it |

### Get started

| # | Page | What it covers |
|---|---|---|
| 03 | [Install](03-install.md) | Desktop installers, source, Docker, a first engine and model, the tray, updates |
| 04 | [Engines and model formats](04-engines.md) | The engines a node uses (llama-server, Ollama, LM Studio, vLLM, MLX, radiance), detection, the managed llama-server, keys and container paths |
| 05 | [The command line](05-cli.md) | The `uswarm` commands, their options, output and exit codes |

### Use it

| # | Page | What it covers |
|---|---|---|
| 06 | [Local API (OpenAI and Anthropic)](06-api.md) | Every HTTP route, routing fields, errors, API keys. Machine-readable: [`openapi.yaml`](openapi.yaml); `npm run docs:api` builds `api-reference.html` from it (not committed) |
| 07 | [Build on µSwarm](07-build-on-uswarm.md) | A sample for each way to build on a node: an app, a tool on the typed client, an embedded node, a script, monitoring |
| 08 | [Network](08-network.md) | Discovery (DHT, Nostr, peer exchange, iroh relays), private groups and identity |
| 09 | [Choosing peers](09-choosing-peers.md) | How a node ranks peers by reliability, speed, standing and price, and spot checks |
| 10 | [Economy](10-economy.md) | Credit, receipts, credit lines, prices and demand, activity, the wanted list |
| 11 | [Safety and licenses](11-safety-and-licenses.md) | The content check, safety models, license checks, download checks |

### Run a node

| # | Page | What it covers |
|---|---|---|
| 12 | [Run on a server](12-server.md) | The Linux and macOS installer, its service, reaching a node on a server, Windows |
| 13 | [Operator's guide](13-operators.md) | What peers and the network can see, credit exposure, licensing, running a public node |

### Scale across machines

| # | Page | What it covers |
|---|---|---|
| 14 | [Cluster](14-cluster.md) | One GGUF model across your own machines with llama.cpp's `rpc-server` |
| 15 | [GPU Pool](15-pipeline-cluster.md) | One large model split by layers across Apple MLX, NVIDIA CUDA and AMD ROCm GPUs |

### Reference

| # | Page | What it covers |
|---|---|---|
| 16 | [Settings](16-settings.md) | Every setting, its option and default, and the files in the data directory |
| 17 | [Peer protocol](17-protocol.md) | The signed frames and the message types nodes exchange |
| 18 | [Reference](18-reference.md) | Environment variables, ports, and how versions change |
| 19 | [FAQ](19-faq.md) | Short answers on privacy, credit, engines, sharing and troubleshooting |

### Contribute

| # | Page | What it covers |
|---|---|---|
| 20 | [Development](20-development.md) | The repository's layout, the test suites, CI, releases. Agents and contributors also read [`AGENTS.md`](../AGENTS.md) |
| 21 | [Architecture](21-architecture.md) | The patterns the code follows, the plan that completes them, checklists, and the file map |
| 22 | [TypeScript migration](22-typescript-migration.md) | How the code moved to TypeScript and to its folders, and why |
| 23 | [TypeScript version](23-typescript-version.md) | Which TypeScript the project uses, and the references behind the choice |
| 24 | [Repository guide](24-repository-guide.md) | Every file in the repository, by folder, and where to start for common changes |
