# µSwarm documentation

µSwarm (formerly Sidecar) connects the inference engines you run to a peer-to-peer network over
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
| 11 | [Payments](11-payments.md) | Optional USDC payments for credit over x402 on Base |
| 12 | [Safety and licenses](12-safety-and-licenses.md) | The content check, safety models, license checks, download checks |

### Run a node

| # | Page | What it covers |
|---|---|---|
| 13 | [Run on a server](13-server.md) | The Linux and macOS installer, its service, reaching a node on a server, Windows |
| 14 | [Operator's guide](14-operators.md) | What peers and the network can see, credit exposure, licensing, running a public node |

### Scale across machines

| # | Page | What it covers |
|---|---|---|
| 15 | [Cluster](15-cluster.md) | One GGUF model across your own machines with llama.cpp's `rpc-server` |
| 16 | [GPU Pool](16-pipeline-cluster.md) | One large model split by layers across Apple MLX, NVIDIA CUDA and AMD ROCm GPUs |

### Reference

| # | Page | What it covers |
|---|---|---|
| 17 | [Settings](17-settings.md) | Every setting, its option and default, and the files in the data directory |
| 18 | [Peer protocol](18-protocol.md) | The signed frames and the message types nodes exchange |
| 19 | [Reference](19-reference.md) | Environment variables, ports, and how versions change |
| 20 | [FAQ](20-faq.md) | Short answers on privacy, credit, engines, sharing and troubleshooting |

### Contribute

| # | Page | What it covers |
|---|---|---|
| 21 | [Development](21-development.md) | The repository's layout, the test suites, CI, releases. Agents and contributors also read [`AGENTS.md`](../AGENTS.md) |
| 22 | [Architecture](22-architecture.md) | The patterns the code follows, the plan that completes them, checklists, and the file map |
| 23 | [TypeScript migration](23-typescript-migration.md) | How the code moved to TypeScript and to its folders, and why |
| 24 | [TypeScript version](24-typescript-version.md) | Which TypeScript the project uses, and the references behind the choice |
| 25 | [Repository guide](25-repository-guide.md) | Every file in the repository, by folder, and where to start for common changes |
