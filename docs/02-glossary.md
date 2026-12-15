# Glossary

The words µSwarm uses, each with the page that explains it in full. µSwarm was called Sidecar
before; the old name stays wherever it crosses the wire or names a file, a variable or a service
(`sidecar_v9`, `~/.sidecar`, `SIDECAR_*`, the `sidecar` fields of API replies).

| Term | Meaning | More |
|---|---|---|
| **Anthropic API** | The node's `/v1/messages` route, in the shape Anthropic's SDKs and Claude Code send and expect. | [API](06-api.md) |
| **API key** | A secret the owner makes for someone else. It opens the keyed listener only, within its limits: requests per minute, tokens per day, a price cap, a list of models. | [API keys](06-api.md#api-keys) |
| **Asker** | The node that sends a request to a peer. The peer that answers is the provider. | [Choosing a peer](09-choosing-peers.md) |
| **Base unit** | One ten-thousandth of a credit. Every amount of credit the API takes or gives is a whole number of base units. | [Settings](17-settings.md) |
| **Catalog** | The message in which a node tells its peers which models it serves, at what price, and what it read from their weights. | [Peer protocol](18-protocol.md) |
| **Cluster** | One GGUF model run across the owner's own paired machines with llama.cpp's `rpc-server`, through an authenticated tunnel that does not encrypt. Compare GPU Pool. | [Clusters](15-cluster.md) |
| **Control listener** | The node's main HTTP server: the page and the whole API, on `127.0.0.1:8000` (CLI) or `127.0.0.1:47600` (desktop app). | [API](06-api.md) |
| **Control token** | What a request from another machine must carry when the node listens beyond loopback (`--host 0.0.0.0`). Kept in `control-token` in the data directory. | [Authentication](06-api.md#authentication) |
| **Credit** | The unit peers count work in, earned by serving and spent by asking. It is not money and is never cashed out. | [Economy](10-economy.md) |
| **Data directory** | Where a node keeps its identity, settings, ledger, receipts and wallet: `~/.sidecar` for the CLI, the app's profile folder for the desktop app. | [Settings](17-settings.md) |
| **Disclosure** | The statement about payments that the owner must accept before either payment switch works. | [Payments](11-payments.md) |
| **Embedded node** | A node run inside another program with `startApp` (`src/server/app.ts`), as the desktop app runs one. The program gets the node (`facade`), its address and `close()`. | [Build on µSwarm](07-build-on-uswarm.md#a-program-that-embeds-a-node) |
| **Engine** | An OpenAI-compatible inference server the node uses: llama-server, Ollama, MLX, vLLM, LM Studio or radiance. The node runs no model itself. | [Engines](04-engines.md) |
| **Error code** | The stable word in an error from the node's own routes (`code`, as `invalid_settings`): what a client acts on. It never changes once given out; the message beside it may. | [Errors](07-build-on-uswarm.md#errors) |
| **Facilitator** | The x402 service that settles the payments a node receives, or `self` to settle them itself. | [Payments](11-payments.md) |
| **Fingerprint** | A hash of a model's exact weights. A model's id follows from it, so no peer can pass one model off as another. | [How it works](01-how-it-works.md) |
| **GPU Pool** | One large model split by layers across several machines' GPUs (Apple MLX, NVIDIA CUDA, AMD ROCm), with shielded privacy. Also called a pipeline cluster. | [GPU Pools](16-pipeline-cluster.md) |
| **Keyed listener** | A second HTTP server, on the address `api_listen` names, that serves only the inference routes and the model list, and only to holders of an API key. | [API keys](06-api.md#api-keys) |
| **Listing** | A model as the network knows it, gathering every copy of it that peers serve, such as `hf:Qwen/Qwen3-32B`. A request may name a listing instead of one copy. | [API](06-api.md) |
| **Magnet index** | The index of BitTorrent magnet links for models, synced over the DHT and used to download a model that peers seed. Called `pirateface` in the API. | [API](06-api.md) |
| **Managed engine** | A `llama-server` the node downloads, runs on loopback and stops itself. | [Engines](04-engines.md) |
| **Model id** | The id of one exact set of weights, from its fingerprint (or its name, when it has none). `sidecar.model_id` in API replies. | [API](06-api.md) |
| **Newcomer credit** | How far below zero a peer with nothing behind it may go: the credit it gets before it has served anyone. | [Economy](10-economy.md) |
| **Node** | One running µSwarm: the CLI (`uswarm start`) or the desktop app. | [How it works](01-how-it-works.md) |
| **Peer id** | A node's identity on the network: 32 hexadecimal digits derived from its key. | [Network](08-network.md) |
| **Private group** | An invite-only set of peers whose roster its owner signs. Shown as a swarm in the page. | [Network](08-network.md) |
| **Protocol name** | The name peers connect under, `sidecar_v9`. Nodes on different names do not connect; a change older peers would misread needs a new name. | [Versioning](19-reference.md#versioning) |
| **Provider** | The node that answers a request. The node that sent it is the asker. | [Choosing a peer](09-choosing-peers.md) |
| **Public network** | Every node that has not opted out (`--no-public-network`). | [Network](08-network.md) |
| **Receipt** | The record of what a reply cost, signed by both the provider and the asker. Receipts let a third node honour credit earned elsewhere. | [Economy](10-economy.md) |
| **Relay** | An iroh relay helps two nodes connect when they cannot reach each other directly. A Nostr relay helps nodes find each other. Neither sees a request's text. | [Network](08-network.md) |
| **Relay-only mode** | `privacy_relay_only`: the node announces and dials no direct address and hides its nickname, at the cost of speed. | [Settings](17-settings.md) |
| **Shell** | What a program around an embedded node tells it about the machine (`NodeShell`): its version, idle time, battery, updates. The desktop app is one; a CLI node has none. | [Build on µSwarm](07-build-on-uswarm.md#a-program-that-embeds-a-node) |
| **Shielded privacy** | In a GPU Pool, the first and last layers and sampling stay on the owner's machine, so helpers never see the prompt or the reply as text. | [GPU Pools](16-pipeline-cluster.md) |
| **Spot check** | Asking another copy of a model the same question, to check that a peer serves what it claims. Each check is billed like a request. | [Choosing a peer](09-choosing-peers.md) |
| **Starter** | The node's help in getting a first model through Ollama, for a device with none. | [Install](03-install.md) |
| **State** | Everything a node reports of itself, as one object: `GET /api/state`, also pushed on `/api/events`. | [API](06-api.md) |
| **Swarm ratio** | What a peer has served against what it has used, which decides how much it may ask for on credit. | [Economy](10-economy.md) |
| **Typed client** | `ApiClient` in `src/shared/protocol/api-client.ts`: one method per route of the API, generated from `openapi.yaml`. The command line and the page use it. | [Typed client](06-api.md#typed-client) |
| **Typed event** | A named event on `/api/events` saying what happened (`peer.connected`, `engine.down`, `request.served`...), beside the state. | [Monitoring](07-build-on-uswarm.md#monitoring) |
| **Wanted list** | The models a node was asked for that nobody served, which it tells its peers about. | [Peer protocol](18-protocol.md) |
| **x402** | The HTTP payment standard the node uses for optional USDC payments on Base. Off by default. | [Payments](11-payments.md) |

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [How it works](01-how-it-works.md) · [Contents](README.md) · [Getting Started](03-install.md) →
