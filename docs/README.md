# µSwarm Documentation

Welcome to the **µSwarm** *(formerly Sidecar)* documentation. µSwarm pairs a BitTorrent model-seeding client with an encrypted **iroh QUIC** peer-to-peer inference network — supporting drop-in OpenAI & Anthropic APIs, verified P2P weight distribution, and unified cross-vendor GPU layer-splitting swarms.

| | |
|---|---|
| ![Chat in the dark theme](screenshots/chat-dark.png) | ![Connected peers](screenshots/peers.png) |

---

## Contents

The pages are numbered in reading order, in seven parts. Each page ends with links to the one before and after it. Words used throughout are defined in the [glossary](02-glossary.md).

### Understand

What µSwarm is and the words it uses.

| # | Page | What it covers |
|---|---|---|
| 01 | [How it works](01-how-it-works.md) | Exact-weight fingerprints, model listings, quantization, chat, and browsing the swarm |
| 02 | [Glossary](02-glossary.md) | Every term µSwarm uses, with the page that explains it |

### Get started

Install the app or the node, connect an engine, and use it from the command line.

| # | Page | What it covers |
|---|---|---|
| 03 | [Getting Started](03-install.md) | Desktop installers, running from source or Docker, a first engine and model, the tray, updates |
| 04 | [Engines & Model Formats](04-engines.md) | The OpenAI-compatible servers a node uses (`llama-server`, `mlx_lm.server`, vLLM, LM Studio, radiance), their keys and paths |
| 05 | [The command line](05-cli.md) | The `uswarm` commands (`start`, `status`, `models`, `config`, `keys`, `chat`, `doctor`, `version`, `help`), their output and exit codes |

### Use it

Connect apps and agents, and how requests find peers, cost credit and stay safe.

| # | Page | What it covers |
|---|---|---|
| 06 | [Local API (OpenAI and Anthropic)](06-api.md) | Every HTTP route: the OpenAI and Anthropic routes, routing fields, errors, API keys, the node's own routes. Machine-readable: [`openapi.yaml`](openapi.yaml) |
| 07 | [Finding peers, groups and identity](07-network.md) | Discovery (DHT, Nostr, peer exchange, iroh relays), private groups and identity keys |
| 08 | [Choosing a peer and checking it](08-choosing-peers.md) | How a node ranks peers by speed, reliability, ratio and standing, and spot checks |
| 09 | [Credit, prices and demand](09-economy.md) | Signed receipts, credit lines, prices and demand, billing, activity, the wanted list |
| 10 | [Optional USDC Wallet (Base / x402)](10-payments.md) | The optional USDC wallet: earning, spending caps, x402 settlement, sanctions screening, withdrawals |
| 11 | [Content check and model licenses](11-safety-and-licenses.md) | The content check, `blocked-terms.txt`, safety models, license checks, safe downloads |

### Run a node

Keep a node running on a server, and run it responsibly.

| # | Page | What it covers |
|---|---|---|
| 12 | [Run on a server](12-server.md) | The Linux and macOS installer, its service and sandbox, reaching a node on a server, Windows |
| 13 | [Running a µSwarm node](13-operators.md) | Security boundaries, the threat model, licensing, and running a public node |

### Scale across machines

Run one model across several machines.

| # | Page | What it covers |
|---|---|---|
| 14 | [LAN RPC Clusters (`llama.cpp`)](14-cluster.md) | One GGUF model across your own trusted machines with llama.cpp's `rpc-server` |
| 15 | [Encrypted Cross-Vendor Pipeline Clusters](15-pipeline-cluster.md) | One large model split by layers across Apple MLX, NVIDIA CUDA and AMD ROCm GPUs, with shielded privacy |

### Reference

Look things up.

| # | Page | What it covers |
|---|---|---|
| 16 | [Settings](16-settings.md) | Every setting, its option and default, and the files in the data directory |
| 17 | [The peer protocol](17-protocol.md) | The signed frames and the 23 message types nodes exchange |
| 18 | [Reference](18-reference.md) | Where each fact is written down, the environment variables, and the ports |
| 19 | [Frequently Asked Questions](19-faq.md) | Short answers on privacy, credit, engines, sharing and troubleshooting |

### Contribute

Work on µSwarm itself.

| # | Page | What it covers |
|---|---|---|
| 20 | [Development](20-development.md) | The repository's layout, the test suites, the payment tests and CI. Agents and contributors also read [`AGENTS.md`](../AGENTS.md) |
| 21 | [Architecture and patterns](21-architecture.md) | The patterns the code follows, the plan that completes them, checklists for the front end, back end and docs, the site map of the page's screens, and every file mapped to its layer and pattern |
| 22 | [TypeScript migration: findings and plan](22-typescript-migration.md) | How the code moved to TypeScript and to its folders, and why |
| 23 | [TypeScript version and references](23-typescript-version.md) | Which TypeScript the project uses, and the reference documents behind the choice |
| 24 | [Repository guide](24-repository-guide.md) | Every file in the repository, by folder, with what it is for, and where to start for common changes |
