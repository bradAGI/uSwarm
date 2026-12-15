# µSwarm Documentation

Welcome to the **µSwarm** *(formerly Sidecar)* documentation. µSwarm pairs a BitTorrent model-seeding client with an encrypted **iroh QUIC** peer-to-peer inference network — supporting drop-in OpenAI & Anthropic APIs, verified P2P weight distribution, and unified cross-vendor GPU layer-splitting swarms.

| | |
|---|---|
| ![Chat in the dark theme](screenshots/chat-dark.png) | ![Connected peers](screenshots/peers.png) |

---

## Contents

The pages are numbered in reading order. Words used throughout are defined in the [glossary](18-glossary.md).

### Start

| # | Page | What it covers |
|---|---|---|
| 01 | [How it works](01-how-it-works.md) | Exact-weight fingerprints, model listings, quantization, chat, and browsing the swarm |
| 02 | [Install](02-install.md) | Desktop installers, running from source or Docker, a first engine and model, the tray, updates |
| 03 | [Engines and model formats](03-engines.md) | The OpenAI-compatible servers a node uses (`llama-server`, `mlx_lm.server`, vLLM, LM Studio, radiance), their keys and paths |
| 04 | [Command line](04-cli.md) | The `uswarm` commands (`start`, `status`, `models`, `chat`, `version`, `help`), their output and exit codes |

### Run a node

| # | Page | What it covers |
|---|---|---|
| 05 | [Server](05-server.md) | The Linux and macOS installer, its service and sandbox, reaching a node on a server, Windows |
| 06 | [Operators](06-operators.md) | Security boundaries, the threat model, licensing, and running a public node |

### Network and credit

| # | Page | What it covers |
|---|---|---|
| 07 | [Network](07-network.md) | Discovery (DHT, Nostr, peer exchange, iroh relays), private groups and identity keys |
| 08 | [Choosing a peer](08-choosing-peers.md) | How a node ranks peers by speed, reliability, ratio and standing, and spot checks |
| 09 | [Economy](09-economy.md) | Signed receipts, credit lines, prices and demand, billing, activity, the wanted list |
| 10 | [Payments](10-payments.md) | The optional USDC wallet: earning, spending caps, x402 settlement, sanctions screening, withdrawals |
| 11 | [Safety and licenses](11-safety-and-licenses.md) | The content check, `blocked-terms.txt`, safety models, license checks, safe downloads |

### Scale across machines

| # | Page | What it covers |
|---|---|---|
| 12 | [Clusters](12-cluster.md) | One GGUF model across your own trusted machines with llama.cpp's `rpc-server` |
| 13 | [GPU Pools](13-pipeline-cluster.md) | One large model split by layers across Apple MLX, NVIDIA CUDA and AMD ROCm GPUs, with shielded privacy |

### Reference

| # | Page | What it covers |
|---|---|---|
| 14 | [API](14-api.md) | Every HTTP route: the OpenAI and Anthropic routes, routing fields, errors, API keys, the node's own routes. Machine-readable: [`openapi.yaml`](openapi.yaml) |
| 15 | [Settings](15-settings.md) | Every setting, its option and default, and the files in the data directory |
| 16 | [Peer protocol](16-protocol.md) | The signed frames and the 23 message types nodes exchange |
| 17 | [Reference](17-reference.md) | Where each fact is written down, the environment variables, and the ports |
| 18 | [Glossary](18-glossary.md) | Every term µSwarm uses, with the page that explains it |
| 19 | [FAQ](19-faq.md) | Short answers on privacy, credit, engines, sharing and troubleshooting |

### Contribute

| # | Page | What it covers |
|---|---|---|
| 20 | [Development](20-development.md) | The repository's layout, the test suites, the payment tests and CI. Agents and contributors also read [`AGENTS.md`](../AGENTS.md) |
| 21 | [TypeScript migration](21-typescript-migration.md) | How the code moved to TypeScript and to its folders, and why |
| 22 | [TypeScript version](22-typescript-version.md) | Which TypeScript the project uses, and the reference documents behind the choice |
| 23 | [Architecture and patterns](23-architecture.md) | The patterns the code follows, the plan that completes them, the site map of the page's screens, and every file mapped to its layer and pattern |
