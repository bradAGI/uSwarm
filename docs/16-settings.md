# Settings

Settings are saved in `settings.json` in the data directory. Change them in the page, with `uswarm config` ([The command line](05-cli.md#config)), with `PUT /api/settings`, or with the flags of `uswarm start`. A flag given at start is saved like a change made in the page.

The page puts them in these places:

| Place | What is there |
|---|---|
| Settings → General | nickname, models folder, the page's design, license lookup, export, import and reset of the settings, the server log and keyboard shortcuts, the Hugging Face token, desktop start, updates and notifications |
| Settings → Engines | engines, their keys and folders, the built-in engine, the GPU Pool backend |
| Settings → Sharing & seeding | sharing switches, desktop sharing rules |
| Settings → Privacy | relay-only mode, serving peers' image requests (`peer_images`), blocked peers, the prompt and output shield |
| Settings → Limits & rates | limits, spot checks, rates and Swarm Points |
| Settings → Discovery | Nostr relays, DHT entry points, relay servers |
| Settings → API | the keyed listener and API keys |
| Library, a model's details | sharing, prices, stated facts, seeding |
| Friends & Devices | the public network switch, groups, pairing |
| GPU Pool | pool, lending and cluster settings (cluster under **Tuning**) |

**The page's design.** Settings → General → **Design** picks how the window is laid out: **Classic**, a compact torrent-client layout with details under each list and a status bar, or **Studio**, roomier, with an icon rail and the view's panel beside it (folded away by the chevron at its top right, a choice kept in this browser under `uswarm_sidebar`), a section list, details on the right and a system card in place of the status bar. It applies at once, is kept in this browser or desktop window only (like the theme, under `uswarm_design` in `localStorage`), and is not a node setting: it is never saved in `settings.json` or sent to the API. Studio uses the Geist fonts, bundled with the page under the SIL Open Font License (`src/page/fonts/OFL.txt`); nothing is fetched from the web.

**Search.** The box at the top of Settings shows only the settings whose label or help holds every word typed, with the sections they are in, and says when nothing matches. Escape clears it.

**Settings file.** Settings → General → Settings file → **Export** saves the settings as JSON, without `engine_keys` or `own_machines`. **Import** reads such a file (or a bare object of settings), and **Reset** puts back the defaults (`GET /api/settings/defaults`); both first list every setting they would change and ask, then save through `PUT /api/settings`, which checks the change as it checks any other. Settings this node does not have, `engine_keys` and `own_machines` are left out. Your identity, ledger, groups and API keys are files of their own and are never touched.

**Units.** Credit is not money. The page, the CLI and `uswarm start` take credit in credits, to four decimals (`--newcomer-credit 0.2`, `--price-cap-per-million 2k`); `settings.json` and `PUT /api/settings` hold whole base units, 10,000 to a credit ([Economy](10-economy.md)). The defaults below are in stored units, with credits in parentheses.

**Unknown settings.** A stored setting this version does not have is dropped when the file is opened, with one line in the log; a setting whose unit changed got a new name, so an old one is dropped, never converted. A known setting with a bad value stops the node. A change through the API or the CLI that names an unknown setting, or breaks a rule below, is refused whole.

**Stated facts.** `model_sizes`, `model_sources` and `model_quantizations` are your claims about a model whose files this node cannot read. Each is used only while nothing read from the model gives the fact; otherwise it stays in the file unused. Peers receive it marked as your claim, and nothing checks it.

## Engines and models

| Setting | Flag | Default | Description |
|---|---|---|---|
| `engines` | `--engine` (repeat it) | none | Base URLs of your inference servers, at most 16 |
| `engine_keys` | `USWARM_ENGINE_KEYS` in the environment | none | Bearer keys by engine URL; each URL must be in `engines`, and each key goes to its own engine only. A change names only the keys it sets, and `""` removes one: `{"engine_keys": {"https://engine.example/v1": "<key>"}}`. Taking an engine off `engines` forgets its key. Stored readable by the owner only, and encrypted with the system keychain (`enc:v1:`) in the desktop app. Never shown back: the state says only `has_key` |
| `engine_paths` | — | none | For an engine in a container, where the folders it names model files by are on this machine: `{"http://127.0.0.1:8000/v1": {"/models": "/data/models/rad"}}`. Each engine must be in `engines`, with at most 8 folders, full paths without `.`, `..` or a trailing slash. A file is read only if it lies inside the mapped folder once links are followed ([Engines in a container](04-engines.md#engines-in-a-container)) |
| `models_dir` | — | (empty: `models` in the data directory) | Absolute folder where downloaded model files are saved |
| `hf_token` | `USWARM_HF_TOKEN` in the environment | none | A Hugging Face access token, for listing and downloading gated repositories. Sent to huggingface.co only: never to the CDN a download is redirected to, and never by the license lookup. `""` removes it. Stored readable by the owner only, and encrypted with the system keychain (`enc:v1:`) in the desktop app. Never shown back: the state says only `has_hf_token` |
| `managed_ctx_size` | — | `0` | The context window in tokens the built-in llama-server starts with (`-c`); `0` leaves it to llama-server, which takes the model's own. Up to 4,194,304 |
| `managed_gpu_layers` | — | `-1` | How many layers the built-in llama-server puts on the GPU (`-ngl`), 0 to 999; `-1` leaves it to llama-server |
| `license_lookup` | `--license-lookup` / `--no-license-lookup` | `true` | For a Hugging Face model whose card is not on this device, ask huggingface.co what license the repository declares, and for a conversion what its base declares. Only repository names and revisions are sent ([Model licenses](11-safety-and-licenses.md#model-licenses)) |
| `model_sizes` | — | none | Size of a model's weights in bytes, by the name its engine reports: `{"llama3.3:70b": 66000000000}`. The page takes GB. The suggested price follows from it |
| `model_sources` | — | none | The Hugging Face repository (`org/name`, not a URL) a model was converted from: `{"flashnext": "Qwen/Qwen3-0.6B"}`. The model joins that repository's listing, and is still billed, receipted and spot-checked as itself. It never gives the model a license |
| `model_quantizations` | — | none | How a model's weights are quantized: one of `llama-quantize`'s GGUF file types (`Q4_K_M`, `Q8_0`, `IQ4_XS`, `F16`, `BF16`, `F32`, `MXFP4_MOE`...) or a level (`INT4`, `INT8`, `FP4`, `MXFP4`, `FP6`, `FP8`, `MXFP8`). Requests that name `provider.quantizations` route by it ([Routing](06-api.md#routing)) |

## Sharing and serving

| Setting | Flag | Default | Description |
|---|---|---|---|
| `shared_models` | `--share` (repeat it) | none | Model names requested for public sharing (at most 256), as reported by their engines. Unclear terms require `public_override` for public access. Private groups have separate sharing lists |
| `public_override` | — | none | Shared models offered on the public network although their license does not clearly allow it (**Offer it on the public network anyway**). Your decision, model by model; never set for you, and of no effect on a license that forbids sharing |
| `share_new_models` | `--share-new-models` / `--no-share-new-models` | `false` | Share a model the first time an engine lists it, when its license is known to allow sharing. The node keeps the names it has seen in `listed_models` beside the settings, so a model is new once |
| `idle_seeding` | — | `true` | While this node serves no request, serve any public peer up to a capped idle allowance; serve peers with verified contribution past their normal credit line even while busy. `max_concurrent` and the content check still apply. Groups and paired machines are always served without a credit limit, whatever this says ([Running a node](13-operators.md#credit-and-its-limits)) |
| `max_tokens` | `--max-tokens` | `2048` | Most tokens one peer request may generate |
| `max_concurrent` | `--max-concurrent` | `4` | Most peer requests served at once |
| `moderation_model` | `--moderation-model` | (empty) | A safety model one of your engines serves, asked about every peer and API-key request. While it cannot answer, those requests are refused |
| `peer_images` | `--peer-images` / `--no-peer-images` | `false` | Serve peer requests that carry images. The built-in check reads text only; turn this on only with a safety model that reads images |
| `share_model_files` | — | `false` | Let connected peers download the verified weights of models you share, over encrypted iroh QUIC |
| `seed_models_dir` | — | `false` | Seed verified models in `models_dir` over iroh QUIC even when no engine has them loaded |
| `unseeded_models` | — | none | Names or repositories of local models whose P2P file seeding you turned off one by one |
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
| `blocked_peers` | — | (empty) | Peer ids you block (at most 1,024): never admitted, served, asked, dialed or told of to other peers, whatever your groups say. A connected peer you block is let go at once. Peers › Block, and Settings › Privacy to unblock |
| `allow_own_control` | — | `true` | Lets paired machines in `own_machines` view state, change settings, pick GPUs, and start or stop models on this node over an encrypted peer stream (`RC01`) |
| `privacy_relay_only` | — | `false` | Relay-only mode: no direct addresses in announcements or dials, no DHT announcements of your address, no torrent seeding or downloads, and your nickname hidden. Needs at least one `iroh_relays` entry. Slower |
| `nostr_relays` | `--nostr-relays` | nine public relays | Nostr relays (`ws`/`wss`, at most 16) where nodes find each other; `""` for none ([Network](08-network.md)) |
| `dht_bootstrap` | `--dht-bootstrap` | two public entry points | BitTorrent DHT entry points (`host:port`, IPv4, at most 16); `""` stays out of the DHT |
| `iroh_relays` | `--iroh-relays` | iroh's public relays | iroh relays (`http`/`https`, at most 16) that help nodes connect; `""` for direct connections only |

## API listener

| Setting | Flag | Default | Description |
|---|---|---|---|
| `api_listen` | `--api-listen` | (empty) | Where a second listener serves the inference API alone to holders of your API keys: `127.0.0.1:8090`, `[::1]:8090`, `localhost:8090`, or `0.0.0.0:8090`, taken only when written out. It does not encrypt ([API keys](06-api.md#api-keys)). An address that cannot be had is refused; at start the node runs without it and the state says why |

## Desktop app

| Setting | Default | Description |
|---|---|---|
| `start_at_login` | `false` | Start at login, in the menu bar or tray. Installed app on macOS and Windows only |
| `auto_update` | `false` | Look for a new version at every launch. Off until release builds are signed |
| `desktop_notifications` | `false` | Show desktop notifications for a peer's first connection this session, a finished download, serving stopped by the content check, and a group joined. Events close together are told as one, and each kind at most once a minute |

## Cluster

In GPU Pool → Tuning → Legacy LAN llama.cpp RPC cluster ([Cluster](14-cluster.md)).

| Setting | Default | Description |
|---|---|---|
| `own_machines` | none | Peer ids of your other machines, added by pairing in Friends & Devices; at most 64. They are served without a credit limit. `PUT /api/settings` can only remove ids from it |
| `cluster_helper` | `false` | Lend this machine's memory to a model one of your machines runs. Needs `cluster_interface` and `cluster_network_trusted` |
| `cluster_interface` | (empty) | The one interface address a helper's tunnel listens on; never `0.0.0.0` or `::` |
| `cluster_network_trusted` | `false` | You confirm the network between your machines is trusted |
| `cluster_helpers` | none | As the main machine, which of `own_machines` help; at most 64 |
| `cluster_model` | (empty) | Full path of the GGUF file to run |

## GPU Pool

In the GPU Pool view ([GPU Pool](15-pipeline-cluster.md)). `pipeline_backend` is also in Settings → Engines.

| Setting | Default | Description |
|---|---|---|
| `pipeline_own_helper` | `false` | Lend this GPU only to your own paired machines (`own_machines`) (**Lend GPU: My Devices**) |
| `pipeline_helper` | `false` | Lend this GPU to pools of your paired machines and group members (**Lend GPU: Friends**) |
| `pipeline_public_helper` | `false` | Also lend it to any public peer, one session at a time (**Lend GPU: Public**) |
| `pipeline_helper_cached_only` | `false` | Block remote shard auto-downloads for friends and public peers — only serve models already cached on disk |
| `pipeline_helper_models` | none | Optional allowlist of Hugging Face repo ids or model names friends and public peers may run on this GPU (empty allows any model) |
| `pipeline_swarm` | `auto` | The network a pool picks helpers from: `auto`, `public`, `private`, or a group id |
| `pipeline_helpers` | none | Pinned helpers, instead of picking; each must be in `own_machines`; at most 64 |
| `pipeline_use_public_swarm` | `false` | With pinned helpers, add public helpers beside them. Not in the page |
| `pipeline_model_dir` | (empty) | The model to pool: an absolute snapshot folder or a repository id (`org/model`) |
| `pipeline_draft_dir` | (empty: Auto) | A draft model for speculative decoding: a folder or a repository id |
| `pipeline_backend` | `auto` | Stage worker backend: `auto`, `mlx` or `torch` |
| `pipeline_python` | (empty) | Python for the stage workers; empty uses the runtime the node installs. `PUT /api/settings` sets it only to a program chosen in the file picker during this run; otherwise edit `settings.json` while the node is stopped |
| `pipeline_max_vram_gb` | `0` (Auto) | Memory cap in GB for pool workers, up to 4096. Auto is 75% of Apple Silicon unified memory, or the whole VRAM |
| `pipeline_gpu_devices` | (empty: all) | Comma-separated GPU indices (`0`, `0,1`, …) visible to GPU Pool workers (`CUDA_VISIBLE_DEVICES` / `ROCR_VISIBLE_DEVICES`); unchecked GPUs stay completely untouched |
| `pipeline_gpu_configs` | `{}` | Per-GPU individual rules keyed by GPU index (`"0"`, `"1"`, …): `{ use, lend: "off"\|"own"\|"private"\|"public", max_vram_gb }` so each card on a multi-GPU host has its own lending policy and memory cap |
| `pipeline_max_shard_cache_gb` | `50` | Disk cap in GB on downloaded layer shards, up to 10000, oldest dropped first; `0` for none |
| `pipeline_ram_offload` | `true` | Offload cold MoE experts into host system RAM with a GPU VRAM-LRU cache when a huge MoE model exceeds VRAM (zero overhead when a model fits in VRAM) |
| `pipeline_wire_dtype` | `auto` | Format of activations on the wire: `auto`, `bf16`, `int8`, `int4` or `mxfp8` |
| `pipeline_quantize_bits` | `0` (Auto) | Weight precision for GPU Pool splits: `0` (Auto), `4` (INT4, ~½ VRAM), or `8` (INT8) |
| `pipeline_shielded` | `true` | Split processing (Head + Tail): keep embeddings, opening and closing layers and sampling here so helpers receive intermediate activations rather than raw text directly. Helpers can still reconstruct text from activations — use trusted helpers for sensitive chats. Forced on with public or group helpers unless `pipeline_all_cloud` is on |
| `pipeline_all_cloud` | `false` | Run every layer on helpers and none here; remote helpers receive prompts and replies directly |
| `pipeline_symmetric_access` | `true` | Peers that lend layers to your pool may chat with the pooled model through their own node |

## Options that are not settings

`uswarm start` also takes `--port`, `--host`, `--data-dir`, `--log-level` and `--log-format`; `uswarm help start` lists them all ([The command line](05-cli.md#start)).

Earlier versions shared every model except those in `private_models`. A file that still has that list is converted once: at the first start that reaches the engines, every model not in it is put in `shared_models`, and the file is rewritten without it.

## Data directory

The data directory is `~/.uswarm` for a node started by hand (`%USERPROFILE%\.uswarm` on Windows), `/var/lib/uswarm` for a machine-wide service, or the app's own folder for the desktop app. Keep it across upgrades: it holds the identity and credit. A node, the desktop app and the installer each move the directory of the earlier name to the new path once, when nothing is there yet.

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
| `models/` | downloaded model files, unless `models_dir` says otherwise | the node |
| `engines/llama-cpp/` | the managed `llama-server` | the node, when installed |
| `pipeline-venv/`, `pipeline-uv/` | the GPU Pool runtime | the node, when installed |
| `blocked-terms.txt` | words and phrases the content check refuses, one per line, `#` for comments | you; read at start |
| `licenses.json` | license terms you hold for your models ([Model licenses](11-safety-and-licenses.md#model-licenses)) | you; read at start |

How each file's format changes between versions is in [Reference](18-reference.md#versioning).

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [GPU Pool](15-pipeline-cluster.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [The peer protocol](17-protocol.md) →
