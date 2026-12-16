# Glossary

The words µSwarm uses, each with the page that explains it in full.

## Names

- **µSwarm** is the product, in prose. Some identifiers are spelled `sidecar` and stay so, because
  they cross the wire or name data: `sidecar_v9`, `~/.sidecar`, `SIDECAR_*`, `sidecar_conversations`,
  the `sidecar` fields of API replies, the Docker volume `sidecar-data`. Those strings never change.
- **uSwarm** is the spelling for file and app names only: `uSwarm.app`, `uSwarm-<version>-...`.
- **One name per feature:** **GPU Pool** (one model split by layers across GPUs; pipeline
  parallelism is the technique), **Cluster** (llama.cpp RPC across your own machines), **private
  group** (an invite-only set of peers; the page's screen for them is Friends & Devices), and **the
  network** or **the public network** for every node. "Swarm" names neither a group nor the network.
- **Credit** is counted in credits, never in money.

## Terms

| Term | Meaning | More |
|---|---|---|
| **All-Cloud** | A GPU Pool mode (`pipeline_all_cloud`) that runs every layer on other machines' GPUs, the first and last included. Shielded privacy is off in it, even with public or group helpers. | [GPU Pool](15-pipeline-cluster.md) |
| **Anthropic API** | The node's `/v1/messages` route, in the shape Anthropic's SDKs and Claude Code send and expect. | [API](06-api.md) |
| **API key** | A secret the owner makes for someone else. It opens the keyed listener only, within its limits: requests per minute, tokens per day, a price cap, a list of models. | [API keys](06-api.md#api-keys) |
| **Asker** | The node that sends a request to a peer. The peer that answers is the provider. | [Choosing a peer](09-choosing-peers.md) |
| **Base unit** | One ten-thousandth of a credit. Every amount of credit the node stores, signs and sends, and the API takes or gives, is a whole number of base units. | [Economy](10-economy.md) |
| **Catalog** | The message in which a node tells its peers which models it serves, at what price, and what it read from their weights. All of it is the sender's claim. | [Peer protocol](17-protocol.md) |
| **Classic** | The page's first design, a compact torrent-client layout: a dense list, details in a pane under it, a status bar. The default. Compare Studio. | [Settings](16-settings.md) |
| **Cluster** | One GGUF model run across the owner's own paired machines with llama.cpp's `rpc-server`, through an authenticated tunnel that does not encrypt. Compare GPU Pool. | [Cluster](14-cluster.md) |
| **Control listener** | The node's main HTTP server: the page and the whole API, on `127.0.0.1:8000` (CLI) or `127.0.0.1:47600` (desktop app). Compare keyed listener. | [API](06-api.md) |
| **Control token** | What a request from another machine must carry when the node listens beyond loopback (`--host 0.0.0.0`). It opens everything on the node. Kept in `control-token` in the data directory. | [Authentication](06-api.md#authentication) |
| **Countersign** | The asker's signature on a receipt, given only when the receipt matches its own figures. A receipt left unsigned for 30 seconds is a lapse; after 3 in a row the provider refuses that peer until it restarts. | [Economy](10-economy.md) |
| **Credit / Swarm Points** | The non-monetary ratio unit peers count work in (shown in the page and CLI as **Swarm Points** / **points**, and kept in API/settings keys as `credit*`), earned by serving and used by asking. Swarm Points are not money, have no cash value, and cannot be bought, transferred, redeemed or cashed out. | [Economy](10-economy.md) |
| **Credit line** | How far below zero a peer's balance with you may go: its standing (the part resting on others' receipts capped by `receipt_credit_cap`) plus newcomer credit. | [Economy](10-economy.md) |
| **Data directory** | Where a node keeps its identity, settings, ledger and receipts: `~/.sidecar` for the CLI, the app's data folder for the desktop app. | [Data folder](03-install.md#data-folder), [Settings](16-settings.md) |
| **Demand multiplier** | The factor a model's price moves by as peer requests arrive, between `price_floor` and `price_ceiling` times its base price (1 and 4 by default). | [Economy](10-economy.md) |
| **Discovery channel** | A place nodes announce themselves: the public channel, or one per private group, each under its own Nostr key and DHT key. | [Network](08-network.md) |
| **Embedded node** | A node run inside another program with `startApp` (`src/server/app.ts`), as the desktop app runs one. The program gets the node (`facade`), its address and `close()`. | [Build on µSwarm](07-build-on-uswarm.md#a-program-that-embeds-a-node) |
| **Engine** | An OpenAI-compatible inference server the node uses: llama-server, Ollama, MLX, vLLM, LM Studio, radiance or another. µSwarm is not an engine; it can start llama-server, Ollama or the GPU Pool's workers for you. | [Engines](04-engines.md) |
| **Error code** | The stable word in an error from the node's own routes (`code`, as `invalid_settings`): what a client acts on. It never changes once given out; the message beside it may. | [Errors](06-api.md#errors) |
| **Fingerprint** | A hash of a model's exact weights, from which its model id follows. A fingerprint a peer advertises is its claim; spot checks test whether it serves those weights. | [How it works](01-how-it-works.md#what-counts-as-the-same-model) |
| **Friends & Devices** | The page's screen for private groups and your own paired machines. | [Network](08-network.md) |
| **Get Models** | The page's screen that searches peers, the magnet index and Hugging Face, and downloads models. | [Install](03-install.md#first-engine-and-model) |
| **GPU Pool** | One large model split by layers across several machines' GPUs (Apple MLX, NVIDIA CUDA, AMD ROCm), each running a contiguous range of layers. Compare Cluster. | [GPU Pool](15-pipeline-cluster.md) |
| **Head** | In a GPU Pool, the machine that starts it and runs the first and last layers and the sampling, unless All-Cloud is on. | [GPU Pool](15-pipeline-cluster.md) |
| **Helper** | A machine that lends its GPU to a GPU Pool and runs middle layers: one of your own, a group member's, or a public helper's. | [GPU Pool](15-pipeline-cluster.md) |
| **Idle seeding** | `idle_seeding`, on by default. While a node serves no other peer request, it answers peers that have run out of credit, and it always does so for a peer that shares models or lends a public GPU. The reply is still booked and receipted. | [How it works](01-how-it-works.md#sharing-and-credit) |
| **Keyed listener** | A second HTTP server, on the address `api_listen` names, that serves only the inference routes and the model list, and only to holders of an API key. | [API keys](06-api.md#api-keys) |
| **Leaderboard** | The peers this node ranks highest by standing, as it sees them, up to 100. Peers → Leaderboard. | [Economy](10-economy.md) |
| **Library** | The page's list of every model, with On this device and On the network under it. | [How it works](01-how-it-works.md#the-models-list) |
| **Listing** | Every copy of one model, gathered by the repository each file declares, such as `hf:Qwen/Qwen3-32B`. A request may name a listing instead of one copy. | [How it works](01-how-it-works.md#listings-and-copies), [Listings](06-api.md#listings) |
| **Magnet index** | The index of BitTorrent magnet links for models, synced over the DHT and used to download what peers seed. Its routes are `/api/bt-index/*` (`/api/pirateface/*` are the older names); `pirateface` and `bt_index` appear only as API values. | [API](06-api.md) |
| **Managed engine** | A `llama-server` the node installs, runs on loopback and stops itself. | [Engines](04-engines.md#managed-llama-server) |
| **Model id** | The id of one exact set of weights, from its fingerprint (or its name, when it has none). `sidecar.model_id` in API replies. | [How it works](01-how-it-works.md#what-counts-as-the-same-model) |
| **Newcomer credit** | How far below zero a peer with nothing behind it may go (0.2 credits by default), within `newcomer_credit_budget` for all such peers together. | [Economy](10-economy.md) |
| **Node** | One running µSwarm: the CLI (`uswarm start`) or the desktop app. | [How it works](01-how-it-works.md) |
| **Own machines** | Peers you paired as your own (`own_machines`), by an 8-character code shown on the other machine. They may use your Cluster and are served with no credit limit. | [Cluster](14-cluster.md) |
| **Pause sharing** | The tray's switch that stops serving peers, beside the rules "only while I am away" and "only on AC power". A paused node refuses peers as busy; your own chats go on. | [Install](03-install.md#background-and-tray) |
| **Peer id** | A node's identity on the network: 32 hexadecimal digits derived from its key. | [Network](08-network.md) |
| **Posted price** | What a node asks for a model now: its base price (the owner's, or the suggested price) times the demand multiplier, in base units per million tokens read and written. | [Economy](10-economy.md) |
| **Private group** | An invite-only set of peers whose roster its owner signs. Members are served with no credit limit. Shown under Friends & Devices. | [Network](08-network.md) |
| **Probe** | One spot-check request. It is billed and receipted like any other. | [Choosing a peer](09-choosing-peers.md) |
| **Protocol name** | The name peers connect under, `sidecar_v9`. Nodes on different names do not connect; a change older peers would misread needs a new name. | [Versioning](18-reference.md#versioning) |
| **Provider** | The node that answers a request. The node that sent it is the asker. | [Choosing a peer](09-choosing-peers.md) |
| **Public network** | Every node that has not opted out (`--no-public-network`). | [Network](08-network.md) |
| **Quantization level** | OpenRouter's name for a precision (`int4`, `int8`, `fp4`, `fp8`, `bf16`...), which a request may ask for in `provider.quantizations`. | [How it works](01-how-it-works.md#quantization-and-context) |
| **Receipt** | The record of what a reply cost, signed by the provider and countersigned by the asker. Receipts let a third node honour credit earned elsewhere. | [Economy](10-economy.md) |
| **Relay** | An iroh relay helps two nodes connect when they cannot reach each other directly. A Nostr relay helps nodes find each other. Neither sees a request's text. | [Network](08-network.md) |
| **Relay-only mode** | `privacy_relay_only`: the node announces and dials no direct address and hides its nickname, at the cost of speed. | [Settings](16-settings.md) |
| **Studio** | The page's second design, chosen in Settings → General: an icon rail with a folding panel of the view's sections, roomy rows, details on the right and a system card, in the bundled Geist fonts. It changes the page's styles, never its views or data. Compare Classic. | [Settings](16-settings.md) |
| **Shell** | What a program around an embedded node tells it about the machine (`NodeShell`): its version, idle time, battery, updates. The desktop app is one; a CLI node has none. | [Build on µSwarm](07-build-on-uswarm.md#a-program-that-embeds-a-node) |
| **Shielded privacy** | In a GPU Pool, the head keeps the first and last layers and the sampling, so helpers get activations, not the prompt or reply as text. On by default and forced on with public or group helpers, except in All-Cloud, which turns it off. | [GPU Pool](15-pipeline-cluster.md) |
| **Spot check** | Asking another copy of a model the same question, to check that a peer serves what it claims. A peer that fails is no longer asked. | [Choosing a peer](09-choosing-peers.md) |
| **Standing** | What a peer has served that leads back to you, through your ledger and the receipts you hold, less what it has drawn. It sets the peer's credit line and its place on the leaderboard. | [Economy](10-economy.md) |
| **Starter** | The node's help in getting a first model through Ollama, for a device with none. | [Install](03-install.md#first-engine-and-model) |
| **State** | Everything a node reports of itself, as one object: `GET /api/state`, also pushed on `/api/events`. | [API](06-api.md) |
| **Suggested price** | The price a model's size suggests when its owner sets none: 2 credits per million tokens written for each gigabyte of active weights, a quarter of that per million read. | [Economy](10-economy.md) |
| **Swarm ratio** | What this node has served against what it has used, both in credits (`served ÷ used`). The page shows it in the status bar and Activity. | [Economy](10-economy.md) |
| **Typed client** | `ApiClient` in `src/shared/protocol/api-client.ts`: one method per route of the API, generated from `openapi.yaml`. The command line and the page use it. | [Typed client](06-api.md#typed-client) |
| **Typed event** | A named event on `/api/events` saying what happened (`peer.connected`, `engine.down`, `request.served`...), beside the state. | [Monitoring](07-build-on-uswarm.md#monitoring) |
| **Typical price** | The median price of an exact model among the peers that serve it. The buyer's guard, `max_price`, is a multiple of it. | [Choosing a peer](09-choosing-peers.md) |
| **Wanted list** | The models a node was asked for that nobody served, which it tells its peers about. Nothing is downloaded for it. | [Peer protocol](17-protocol.md) |

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [How it works](01-how-it-works.md) · [Contents](README.md) · [Install](03-install.md) →
