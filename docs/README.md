# µSwarm Documentation

Welcome to the **µSwarm** *(formerly Sidecar)* documentation. µSwarm pairs a BitTorrent model-seeding client with an encrypted **iroh QUIC** peer-to-peer inference network — supporting drop-in OpenAI & Anthropic APIs, verified P2P weight distribution, and unified cross-vendor GPU layer-splitting swarms.

| | |
|---|---|
| ![Chat in the dark theme](screenshots/chat-dark.png) | ![Connected peers](screenshots/peers.png) |

---

## Learn

Start here to install µSwarm, connect your first engine, and understand how models and routing work.

| Guide | Description |
|---|---|
| [Getting Started](install.md) | Desktop installers, source & Docker setup, first engine + model, tray mode, and updates |
| [Engines & Model Formats](engines.md) | Supported OpenAI-compatible servers (`llama-server`, `mlx_lm.server`, `vLLM`, `LM Studio`, `radiance`), keys, and container paths |
| [How It Works](how-it-works.md) | Exact-weight fingerprinting, model listings, quantization detection, chat, and browsing the swarm |
| [FAQ](faq.md) | Quick answers on privacy, credits, engines, model sharing, and troubleshooting |

---

## Scale & Network

Pool multiple GPUs across machines, build private team swarms, and tune peer selection.

| Guide | Description |
|---|---|
| [Encrypted Pipeline Clusters](pipeline-cluster.md) | Pool Apple MLX, NVIDIA CUDA, and AMD ROCm GPUs over pinned TLS 1.3 with Shielded privacy, speculative decoding, and WAN overlap |
| [LAN RPC Clusters](cluster.md) | Split GGUF models across trusted LAN machines with `llama.cpp` `rpc-server` |
| [Discovery, Groups & Identity](network.md) | Mainline DHT, Nostr relays, peer exchange, iroh relays, invite-only Private Groups, and P-256 identity keys |
| [Peer Routing & Spot Checks](choosing-peers.md) | How µSwarm ranks peers by speed, reliability, ratio, and standing — plus spot-check verification |

---

## Economy, Safety & Payments

Understand peer credits, content moderation, model licensing rules, and optional on-chain USDC settlement.

| Guide | Description |
|---|---|
| [Credits, Prices & Demand](economy.md) | Signed receipts, credit lines, demand-driven pricing, billing rules, activity logs, and Wanted lists |
| [Optional USDC Wallet](payments.md) | 1-screen Base USDC Wallet: earning, auto-pay caps, x402 settlement, sanctions screening, and on-chain withdrawals |
| [Content Checks & Licenses](safety-and-licenses.md) | Pre-inference moderation, `blocked-terms.txt`, safety models, license verification, and safe static-file downloads |

---

## Reference & Operations

| Guide | Description |
|---|---|
| [Local API Reference](api.md) | OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`) and Anthropic (`/v1/messages`) routes, routing headers, limits, and API keys |
| [Peer Protocol](protocol.md) | The signed frames and the 23 message types nodes exchange over iroh QUIC, with their fields |
| [Command Line](cli.md) | The `uswarm` commands: `start`, `status`, `models`, `chat`, `version`, `help`; output, exit codes, and talking to a node elsewhere |
| [Settings Reference](settings.md) | Every `settings.json` field, CLI flag, default value, and data directory file |
| [Server Deployment](server.md) | Headless Ubuntu/Linux installer, `systemd` sandbox, remote access, and Windows service setup |
| [Operator's Guide](OPERATORS.md) | Security boundaries, threat model, legal/licensing considerations, and running public nodes |
| [Development](development.md) | Repository layout, local & real-model test suites, Hardhat payment tests, and CI workflows |
