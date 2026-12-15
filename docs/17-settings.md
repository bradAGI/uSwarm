# Settings

Settings are saved in `settings.json` in the data directory. Change them in the page, with `uswarm config` ([The command line](05-cli.md#config)), with `PUT /api/settings`, or with the flags of `uswarm start`. A flag given at start is saved like a change made in the page.

The page puts them in these places:

| Place | What is there |
|---|---|
| Settings → General | nickname, models folder, license lookup, desktop start and updates |
| Settings → Engines | engines, their keys and folders, the built-in engine, the GPU Pool backend |
| Settings → Sharing & seeding | sharing switches, desktop sharing rules |
| Settings → Privacy | relay-only mode, the prompt and output shield |
| Settings → Limits & prices | limits, spot checks, prices and credit |
| Settings → Discovery | Nostr relays, DHT entry points, relay servers |
| Settings → API | the keyed listener and API keys |
| Settings → Payments (optional) | payment settings and the wallet |
| Library, a model's details | sharing, prices, stated facts, seeding |
| Friends & Devices | the public network switch, groups, pairing |
| GPU Pool | pool, lending and cluster settings (cluster under **Tuning**) |

**Units.** Credit is not money. The page, the CLI and `uswarm start` take credit in credits, to four decimals (`--newcomer-credit 0.2`, `--price-cap-per-million 2k`); `settings.json` and `PUT /api/settings` hold whole base units, 10,000 to a credit ([Economy](10-economy.md)). Payment limits are in USDC: the page and the CLI take them in USDC, and `settings.json` holds the token's smallest unit (`1000000` is 1 USDC). The defaults below are in stored units, with credits or USDC in parentheses.

**Unknown settings.** A stored setting this version does not have is dropped when the file is opened, with one line in the log; a setting whose unit changed got a new name, so an old one is dropped, never converted. A known setting with a bad value stops the node. A change through the API or the CLI that names an unknown setting, or breaks a rule below, is refused whole.

**Stated facts.** `model_sizes`, `model_sources` and `model_quantizations` are your claims about a model whose files this node cannot read. Each is used only while nothing read from the model gives the fact; otherwise it stays in the file unused. Peers receive it marked as your claim, and nothing checks it.

## Engines and models

| Setting | Flag | Default | Description |
|---|---|---|---|
| `engines` | `--engine` (repeat it) | none | Base URLs of your inference servers, at most 16 |
| `engine_keys` | `SIDECAR_ENGINE_KEYS` in the environment | none | Bearer keys by engine URL; each URL must be in `engines`, and each key goes to its own engine only. A change names only the keys it sets, and `""` removes one: `{"engine_keys": {"https://engine.example/v1": "<key>"}}`. Taking an engine off `engines` forgets its key. Stored readable by the owner only, and encrypted with the system keychain (`enc:v1:`) in the desktop app. Never shown back: the state says only `has_key` |
| `engine_paths` | — | none | For an engine in a container, where the folders it names model files by are on this machine: `{"http://127.0.0.1:8000/v1": {"/models": "/data/models/rad"}}`. Each engine must be in `engines`, with at most 8 folders, full paths without `.`, `..` or a trailing slash. A file is read only if it lies inside the mapped folder once links are followed ([Engines in a container](04-engines.md#engines-in-a-container)) |
| `models_dir` | — | (empty: `models` in the data directory) | Absolute folder where downloaded model files are saved |
| `license_lookup` | `--license-lookup` / `--no-license-lookup` | `true` | For a Hugging Face model whose card is not on this device, ask huggingface.co what license the repository declares, and for a conversion what its base declares. Only repository names and revisions are sent ([Model licenses](12-safety-and-licenses.md#model-licenses)) |
| `model_sizes` | — | none | Size of a model's weights in bytes, by the name its engine reports: `{"llama3.3:70b": 66000000000}`. The page takes GB. The suggested price follows from it |
| `model_sources` | — | none | The Hugging Face repository (`org/name`, not a URL) a model was converted from: `{"flashnext": "Qwen/Qwen3-0.6B"}`. The model joins that repository's listing, and is still billed, receipted and spot-checked as itself. It never gives the model a license |
| `model_quantizations` | — | none | How a model's weights are quantized: one of `llama-quantize`'s GGUF file types (`Q4_K_M`, `Q8_0`, `IQ4_XS`, `F16`, `BF16`, `F32`, `MXFP4_MOE`...) or a level (`INT4`, `INT8`, `FP4`, `MXFP4`, `FP6`, `FP8`, `MXFP8`). Requests that name `provider.quantizations` route by it ([Routing](06-api.md#routing)) |

## Sharing and serving

| Setting | Flag | Default | Description |
|---|---|---|---|
| `shared_models` | `--share` (repeat it) | none | Names of your models, as their engines report them, offered to peers (at most 256). Every other model is private. One whose license is not known to allow sharing reaches only your groups unless it is in `public_override` |
| `public_override` | — | none | Shared models offered on the public network although their license does not clearly allow it (**Offer it on the public network anyway**). Your decision, model by model; never set for you, and of no effect on a license that forbids sharing |
| `share_new_models` | `--share-new-models` / `--no-share-new-models` | `false` | Share a model the first time an engine lists it, when its license is known to allow sharing. The node keeps the names it has seen in `listed_models` beside the settings, so a model is new once |
| `idle_seeding` | — | `true` | While this node serves no request, serve any public peer whatever its credit; serve a peer that shares models or lends a public GPU past its credit even while busy. `max_concurrent` and the content check still apply. Never for a model sold while payments are on. Groups and paired machines are always served without a credit limit, whatever this says ([Running a node](14-operators.md#credit-and-its-limits)) |
| `max_tokens` | `--max-tokens` | `2048` | Most tokens one peer request may generate |
| `max_concurrent` | `--max-concurrent` | `4` | Most peer requests served at once |
| `moderation_model` | `--moderation-model` | (empty) | A safety model one of your engines serves, asked about every peer and API-key request. While it cannot answer, those requests are refused |
| `peer_images` | `--peer-images` / `--no-peer-images` | `false` | Serve peer requests that carry images. The built-in check reads text only; turn this on only with a safety model that reads images |
| `share_model_files` | — | `true` | Let peers download the verified weights of models you share, over iroh QUIC |
| `seed_models_dir` | — | `true` | Seed verified models in `models_dir` even when no engine has them loaded |
| `unseeded_models` | — | none | Names or repositories of local models whose file seeding you turned off one by one |
| `torrent_limits` | — | none | Bandwidth caps per model name or repository: `{"upload_bps": n, "download_bps": n}`, whole bytes per second |
| `share_when_idle` | — | `false` | Desktop app: serve peers only once keyboard and mouse have been idle for `idle_minutes` |
| `idle_minutes` | — | `10` | Desktop app: minutes idle before peers are served; `0` allowed |
| `share_on_ac_only` | — | `false` | Desktop app: serve peers only while not on battery |

## Credit and prices

| Setting | Flag | Default | Description |
|---|---|---|---|
| `newcomer_credit` | `--newcomer-credit` | `2000` (0.2 credits) | How far below zero a peer with nothing behind it may go. At least 1 base unit. Requests in flight count at their worst case |
| `receipt_credit_cap` | `--receipt-credit-cap` | `10000` (1 credit) | Most extra credit a peer gets for work it did for others, known only from receipts; `0` honors only what it did for you |
| `newcomer_credit_budget` | `--newcomer-credit-budget` | `50000` (5 credits) | Most all peers together may owe you with nothing behind it; past it, newcomers get no credit. Not below `newcomer_credit` |
| `model_base_prices` | — | none | Your base price for a model, by engine name, in base units per million tokens read (`input`) and written (`output`): `{"llama3.3:70b": {"input": 250000, "output": 1000000}}` asks 25 and 100 credits. Either part may be left out and is then the suggested one ([Economy](10-economy.md)) |
| `price_floor` | `--price-floor` | `1` | Lowest price asked, as a multiple of a model's base price |
| `price_ceiling` | `--price-ceiling` | `4` | Highest price demand may push a model to, as a multiple of its base price; not below `price_floor` |
| `max_price` | `--max-price` | `4` | Most you pay a peer, as a multiple of what others serving the same model typically ask, or of the price its active size suggests when it is alone; each of input and output by itself |
| `price_cap_per_million` | `--price-cap-per-million` | `20000000` (2,000 credits) | Most you pay per million tokens, read or written, whatever the model |
| `spot_check_every` | `--spot-check-every` | `50` | About one spot check per this many network requests for a model; `0` for none. Each check is billed |
| `spot_checks_per_minute` | — | `2` | Most spot checks started in a minute, 0 to 60 |

## Network

| Setting | Flag | Default | Description |
|---|---|---|---|
| `nickname` | `--nickname` | (empty) | Your display name, visible to peers; 24 characters at most |
| `public_network` | `--public-network` / `--no-public-network` | `true` | Be in the public network as well as your groups. Off, announce only to your groups and refuse every peer that is not a member |
| `privacy_relay_only` | — | `false` | Relay-only mode: no direct addresses in announcements or dials, no DHT announcements of your address, no torrent seeding or downloads, and your nickname hidden. Needs at least one `iroh_relays` entry. Slower |
| `nostr_relays` | `--nostr-relays` | nine public relays | Nostr relays (`ws`/`wss`, at most 16) where nodes find each other; `""` for none ([Network](08-network.md)) |
| `dht_bootstrap` | `--dht-bootstrap` | two public entry points | BitTorrent DHT entry points (`host:port`, IPv4, at most 16); `""` stays out of the DHT |
| `iroh_relays` | `--iroh-relays` | iroh's public relays | iroh relays (`http`/`https`, at most 16) that help nodes connect; `""` for direct connections only |

## API listener

| Setting | Flag | Default | Description |
|---|---|---|---|
| `api_listen` | `--api-listen` | (empty) | Where a second listener serves the inference API alone to holders of your API keys: `127.0.0.1:8090`, `[::1]:8090`, `localhost:8090`, or `0.0.0.0:8090`, taken only when written out. It does not encrypt ([API keys](06-api.md#api-keys)). An address that cannot be had is refused; at start the node runs without it and the state says why |

## Payments

All are in Settings → Payments (optional). Neither switch works until the disclosure is accepted ([Payments](11-payments.md)).

| Setting | Flag | Default | Description |
|---|---|---|---|
| `accept_payments` | — | `false` | Sell credit to a peer that has none left, for models whose license allows paid serving. Needs `payment_facilitator` |
| `pay_automatically` | — | `false` | Buy credit from a provider that refuses for lack of it, within the limits below |
| `payment_min_sale` | — | `10000` (0.01 USDC) | The least a peer is asked to pay at a time |
| `payment_max_per_payment` | `--payment-max-per-payment` | `100000` (0.10 USDC) | Most paid at a time |
| `payment_max_per_day` | `--payment-max-per-day` | `1000000` (1 USDC) | Most paid in any 24 hours; not below `payment_max_per_payment` |
| `payment_facilitator` | `--payment-facilitator` | (empty) | Who settles what you are paid: an x402 facilitator's URL, or `self`, which needs `payment_rpc_url` |
| `payment_network`, `payment_asset` | — | Base (`eip155:8453`) and its USDC | Chain and token of payments, both ways. The token must have six decimals. The page also offers Base Sepolia |
| `payment_rpc_url` | — | (empty) | JSON-RPC server of that chain, for the balance, checking payments, finding an interrupted one, and settling yourself. May carry a key, so the state masks it |
| `payment_pay_to`, `payment_pay_to_signature` | — | (empty) | An address to be paid at instead of the node's wallet, with that wallet's signature of the statement the page shows. Set both or neither |
| `sanctions_list_url` | — | the US Treasury's SDN list | Where sanctioned addresses are fetched from while payments are on; empty to never fetch |

Payment amounts are whole units of the token, from 1 to 10<sup>12</sup>.

## Desktop app

| Setting | Default | Description |
|---|---|---|
| `start_at_login` | `false` | Start at login, in the menu bar or tray. Installed app on macOS and Windows only |
| `auto_update` | `false` | Look for a new version at every launch. Off until release builds are signed |

## Cluster

In GPU Pool → Tuning → Legacy LAN llama.cpp RPC cluster ([Cluster](15-cluster.md)).

| Setting | Default | Description |
|---|---|---|
| `own_machines` | none | Peer ids of your other machines, added by pairing in Friends & Devices; at most 64. They are served without a credit limit |
| `cluster_helper` | `false` | Lend this machine's memory to a model one of your machines runs. Needs `cluster_interface` and `cluster_network_trusted` |
| `cluster_interface` | (empty) | The one interface address a helper's tunnel listens on; never `0.0.0.0` or `::` |
| `cluster_network_trusted` | `false` | You confirm the network between your machines is trusted |
| `cluster_helpers` | none | As the main machine, which of `own_machines` help; at most 64 |
| `cluster_model` | (empty) | Full path of the GGUF file to run |

## GPU Pool

In the GPU Pool view ([GPU Pool](16-pipeline-cluster.md)). `pipeline_backend` is also in Settings → Engines, and `pipeline_privacy_shield` in Settings → Privacy.

| Setting | Default | Description |
|---|---|---|
| `pipeline_helper` | `false` | Lend this GPU to pools of your paired machines and group members (**Lend GPU: Friends**) |
| `pipeline_public_helper` | `false` | Also lend it to any public peer, one session at a time (**Lend GPU: Public**) |
| `pipeline_swarm` | `auto` | The network a pool picks helpers from: `auto`, `public`, `private`, or a group id |
| `pipeline_helpers` | none | Pinned helpers, instead of picking; each must be in `own_machines`; at most 64 |
| `pipeline_use_public_swarm` | `false` | With pinned helpers, add public helpers beside them. Not in the page |
| `pipeline_model_dir` | (empty) | The model to pool: an absolute snapshot folder or a repository id (`org/model`) |
| `pipeline_draft_dir` | (empty: Auto) | A draft model for speculative decoding: a folder or a repository id |
| `pipeline_backend` | `auto` | Stage worker backend: `auto`, `mlx` or `torch` |
| `pipeline_python` | (empty) | Python for the stage workers; empty uses the runtime the node installs |
| `pipeline_max_vram_gb` | `0` (Auto) | Memory cap in GB for pool workers, up to 4096. Auto is 75% of Apple Silicon unified memory, or the whole VRAM |
| `pipeline_max_shard_cache_gb` | `50` | Disk cap in GB on downloaded layer shards, up to 10000, oldest dropped first; `0` for none |
| `pipeline_ram_offload` | `true` | Offload cold MoE experts into host system RAM with a GPU VRAM-LRU cache when a huge MoE model exceeds VRAM (zero overhead when a model fits in VRAM) |
| `pipeline_wire_dtype` | `auto` | Format of activations on the wire: `auto`, `bf16`, `int8`, `int4` or `mxfp8` |
| `pipeline_shielded` | `true` | Keep the embeddings, first and last layers and sampling here, so helpers never see the text. Forced on when a public or group helper runs layers, unless `pipeline_all_cloud` is on |
| `pipeline_privacy_shield` | `standard` | `standard`, `enhanced` (more local layers, prompt lengths rounded to 32 tokens, slight noise on activations) or `maximum` (the most local layers, stronger noise, relays only) |
| `pipeline_all_cloud` | `false` | Run every layer on helpers and none here. Turns shielding off: helpers see your tokens |
| `pipeline_symmetric_access` | `true` | Peers that lend layers to your pool may chat with the pooled model through their own node |

## Options that are not settings

`uswarm start` also takes `--port`, `--host`, `--data-dir`, `--log-level` and `--log-format`; `uswarm help start` lists them all ([The command line](05-cli.md#start)).

Earlier versions shared every model except those in `private_models`. A file that still has that list is converted once: at the first start that reaches the engines, every model not in it is put in `shared_models`, and the file is rewritten without it.

## Data directory

The data directory is `~/.sidecar` for a node started by hand (`%USERPROFILE%\.sidecar` on Windows), `/var/lib/sidecar` for a machine-wide service, or the app's own folder for the desktop app. Keep it across upgrades: it holds the identity and credit.

| File | Holds | Written by |
|---|---|---|
| `identity.json` | the identity key: who this node is to peers | the node, once |
| `settings.json` | these settings, and `listed_models` | the node |
| `ledger.json` | this node's dealings with each peer, in base units | the node |
| `receipts.jsonl` | receipts it signed and learned | the node |
| `peers.json` | peers remembered from earlier runs | the node |
| `groups.json` | your private groups | the node |
| `model-facts.json` | what was read of each model, file hashes, license lookups | the node |
| `network-memory.json` | how peers answered, and demand on prices | the node |
| `spot-checks.json` | what spot checks found | the node |
| `api-keys.json` | API keys, as hashes, with their limits and use | the node |
| `control-token` | the control token, when the node listens beyond loopback | the node |
| `wallet.json`, `payments.jsonl`, `payment-disclosure.json`, `sanctions-ofac.txt` | the wallet key, payment records, the accepted disclosure, the fetched sanctions list | the node, once payments were switched on |
| `models/` | downloaded model files, unless `models_dir` says otherwise | the node |
| `engines/llama-cpp/` | the managed `llama-server` | the node, when installed |
| `pipeline-venv/`, `pipeline-uv/` | the GPU Pool runtime | the node, when installed |
| `blocked-terms.txt` | words and phrases the content check refuses, one per line, `#` for comments | you; read at start |
| `licenses.json` | license terms you hold for your models ([Model licenses](12-safety-and-licenses.md#model-licenses)) | you; read at start |
| `sanctions.txt` | wallet addresses your node neither pays nor accepts payment from | you |

How each file's format changes between versions is in [Reference](19-reference.md#versioning).

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [GPU Pool](16-pipeline-cluster.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [The peer protocol](18-protocol.md) →
