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
| 07 | [Build on µSwarm](07-build-on-uswarm.md) | What to build on a node, with a sample for each: an app on the OpenAI or Anthropic API, a tool on the typed client, a program that embeds a node, a script on the command line, monitoring; authentication, errors and limits. Published API reference: [bradagi.github.io/uswarm](https://bradagi.github.io/uswarm/) |
| 08 | [Finding peers, groups and identity](08-network.md) | Discovery (DHT, Nostr, peer exchange, iroh relays), private groups and identity keys |
| 09 | [Choosing a peer and checking it](09-choosing-peers.md) | How a node ranks peers by speed, reliability, ratio and standing, and spot checks |
| 10 | [Credit, prices and demand](10-economy.md) | Signed receipts, credit lines, prices and demand, billing, activity, the wanted list |
| 11 | [Optional USDC Wallet (Base / x402)](11-payments.md) | The optional USDC wallet: earning, spending caps, x402 settlement, sanctions screening, withdrawals |
| 12 | [Content check and model licenses](12-safety-and-licenses.md) | The content check, `blocked-terms.txt`, safety models, license checks, safe downloads |

### Run a node

Keep a node running on a server, and run it responsibly.

| # | Page | What it covers |
|---|---|---|
| 13 | [Run on a server](13-server.md) | The Linux and macOS installer, its service and sandbox, reaching a node on a server, Windows |
| 14 | [Running a µSwarm node](14-operators.md) | Security boundaries, the threat model, licensing, and running a public node |

### Scale across machines

Run one model across several machines.

| # | Page | What it covers |
|---|---|---|
| 15 | [LAN RPC Clusters (`llama.cpp`)](15-cluster.md) | One GGUF model across your own trusted machines with llama.cpp's `rpc-server` |
| 16 | [Encrypted Cross-Vendor Pipeline Clusters](16-pipeline-cluster.md) | One large model split by layers across Apple MLX, NVIDIA CUDA and AMD ROCm GPUs, with shielded privacy |

### Reference

Look things up.

| # | Page | What it covers |
|---|---|---|
| 17 | [Settings](17-settings.md) | Every setting, its option and default, and the files in the data directory |
| 18 | [The peer protocol](18-protocol.md) | The signed frames and the 23 message types nodes exchange |
| 19 | [Reference](19-reference.md) | Where each fact is written down, the environment variables, the ports, and how versions change |
| 20 | [Frequently Asked Questions](20-faq.md) | Short answers on privacy, credit, engines, sharing and troubleshooting |

### Contribute

Work on µSwarm itself.

| # | Page | What it covers |
|---|---|---|
| 21 | [Development](21-development.md) | The repository's layout, the test suites, the payment tests and CI. Agents and contributors also read [`AGENTS.md`](../AGENTS.md) |
| 22 | [Architecture and patterns](22-architecture.md) | The patterns the code follows, the plan that completes them, checklists for the front end, back end and docs, the site map of the page's screens, and every file mapped to its layer and pattern |
| 23 | [TypeScript migration: findings and plan](23-typescript-migration.md) | How the code moved to TypeScript and to its folders, and why |
| 24 | [TypeScript version and references](24-typescript-version.md) | Which TypeScript the project uses, and the reference documents behind the choice |
| 25 | [Repository guide](25-repository-guide.md) | Every file in the repository, by folder, with what it is for, and where to start for common changes |
