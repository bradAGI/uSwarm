# Repository guide

Every file in the repository, by folder, with what it is for. All code is TypeScript under `src/`,
run with no build step: `src/server/` is the node (one folder per domain, wired together by
`src/server/app.ts`), `src/shared/` holds the pure rules and wire contracts that the node, the page
and the tests share, `src/page/` is the page the node serves on localhost, and `src/desktop/` is the
Electron app that runs a node in-process. The Python GPU workers of the pipeline cluster are in
`workers/`, and the tests in `tests/` mirror `src/` folder for folder. To find something, start
from the table below, or search this page for a word from the [glossary](02-glossary.md). The rules
for where a new file goes and what it is named are under "Structure and naming" in
[AGENTS.md](../AGENTS.md); the patterns each source file follows are in the file map of
[Architecture and patterns](21-architecture.md#file-map). `tests/packaging/repository-guide.test.ts`
checks that every tracked file has exactly one row here.

```text
.github/       CI workflows, the shared test-machine setup, issue and pull request templates
build/         The app's icons, the macOS entitlements and the installers' extra pages
docs/          These pages, the OpenAPI spec, screenshots
scripts/       The server installer, the API client generator, the tray icon maker
skills/        The agent skill that tells coding agents how to use a running node
src/server/    The node: one folder per domain, app.ts (wiring) and cli.ts (the uswarm command)
src/shared/    Pure rules and wire contracts used by the node, the page and the tests
src/page/      The page: one HTML file, views per screen, components, the store, stylesheets
src/desktop/   The Electron app: lifecycle, window, menus, updates, the shell bridge
tests/         Tests laid out like src/, with shared helpers, fixtures, fuzzing and Docker suites
workers/       Python GPU stage workers for pipeline clusters (MLX, PyTorch)
```

## Where to start

| I want to change… | Start with | Rules to follow |
|---|---|---|
| An API route, request or response | [src/server/http/routes/](../src/server/http/routes/route.ts) (one file per tag), the translators [openai-api.ts](../src/server/http/openai-api.ts) and [anthropic-api.ts](../src/server/http/anthropic-api.ts), the request shape in [inference-request.ts](../src/shared/protocol/inference-request.ts), then [NodeFacade](../src/server/facade/node-facade.ts) | Update [openapi.yaml](openapi.yaml), regenerate [api-client.ts](../src/shared/protocol/api-client.ts) (`npm run api:client`), the route's row in [06-api.md](06-api.md), the CHANGELOG |
| What the page shows | The screen's folder in [src/page/views/](../src/page/views/shell/sidebar.ts), the [store](../src/page/store/store.ts), [components](../src/page/components/dom.ts), [styles](../src/page/styles/tokens.css); the state it draws is typed in [node-state.ts](../src/shared/protocol/node-state.ts) | "The page" in AGENTS.md: `esc()` every value, no inline styles, colors only in `tokens.css`, a new file in [static-files.ts](../src/server/http/static-files.ts) |
| The peer protocol | [protocol.ts](../src/shared/protocol/protocol.ts) (messages and frames), [swarm.ts](../src/server/network/swarm.ts) (connections), [peer-network.ts](../src/server/network/peer-network.ts) with [peer-asker.ts](../src/server/network/peer-asker.ts) and [peer-server.ts](../src/server/network/peer-server.ts) | Update [17-protocol.md](17-protocol.md); never rename a string that crosses the wire |
| Billing, prices or credit | [credits.ts](../src/shared/economy/credits.ts) (billing), [pricing.ts](../src/shared/economy/pricing.ts) (prices and `cost`), [accounting.ts](../src/server/economy/accounting.ts) (booking and receipts), [standing.ts](../src/shared/economy/standing.ts) | Credit is never money; amounts are whole base units; change billing rules only in `credits.ts` |
| The server installer | [scripts/install.sh](../scripts/install.sh), checked by [installer.test.ts](../tests/packaging/installer.test.ts) and the Docker suite in [tests/docker/install/](../tests/docker/install/install.test.ts) | POSIX sh, clean under shellcheck, never sudo; the data directory is never moved |
| The desktop app | [src/desktop/main.ts](../src/desktop/main.ts), [shell-bridge.ts](../src/desktop/system/shell-bridge.ts) (what the node may ask of the app), [package.json](../package.json) `build` for the installers | Every exit goes through [shutdown.ts](../src/desktop/lifecycle/shutdown.ts); no top-level await in `main.ts` |
| Tests | [tests/support/helpers.ts](../tests/support/helpers.ts) (real nodes, engines, relays), the test file named after the module | Real pieces only, no mocks of an engine; every test node names its relays and DHT so it reaches no public server |

## Top level

| File | What it is |
|---|---|
| `.dockerignore` | Keeps git history, packages, tests, docs and local build output (`.test-engines/`, `.loupe/`) out of the Docker image's build context |
| `.editorconfig` | One indentation, charset and line-ending style for every editor |
| `.gitattributes` | Stores and checks out every text file with LF endings, so scripts and byte-comparing tests behave the same on Windows |
| `.gitignore` | Leaves out `node_modules`, build output, coverage, the downloaded test engines and local agent folders |
| `.nvmrc` | The Node.js major version for `nvm use` |
| `AGENTS.md` | The one guide for coding agents and contributors: commands, what to keep in step, naming rules and the codebase's invariants |
| `CHANGELOG.md` | What changed in each release, with an Unreleased section kept current by every change |
| `CLAUDE.md` | Loads AGENTS.md for Claude Code; holds no guidance of its own |
| `CODE_OF_CONDUCT.md` | The Contributor Covenant 2.1, which the project follows |
| `CONTRIBUTING.md` | How to contribute: what a pull request must include and the rules contributors keep |
| `Dockerfile` | Builds the node's container image: production packages only, data in `/data`, running as the `node` user |
| `GEMINI.md` | Loads AGENTS.md for Gemini CLI; holds no guidance of its own |
| `LICENSE` | The MIT license |
| `PRIVACY.md` | What a node contacts by default, what peers see, and what stays on your device |
| `README.md` | The project's front page: what µSwarm does, the quickest ways to run it, links into the docs |
| `SECURITY.md` | How to report a vulnerability privately, and which versions are fixed |
| `TERMS.md` | Plain-language terms of use and disclaimer accompanying the MIT license |
| `THIRD_PARTY_NOTICES.txt` | Generated open-source license notices for shipped runtime dependencies |
| `docker-compose.gpu.yml` | Runs the node image with NVIDIA CUDA or AMD ROCm GPU passthrough, host networking for GPU Pools, and an optional Radiance AMD ROCm service |
| `docker-compose.yml` | Runs the node image with its page and API published on loopback only |
| `llms.txt` | A summary of the project and links to every docs page, for language models reading the repository |
| `package-lock.json` | The exact versions of every npm package, for `npm ci` |
| `package.json` | Scripts (`start`, `test`, `typecheck`, `dist`...), dependencies, approved install scripts, and the electron-builder settings for the installers |
| `redocly.yaml` | The rules `npm run docs:api:lint` checks `docs/openapi.yaml` against |
| `tsconfig.json` | Type-checking settings: no emit, erasable syntax only, `.ts` imports, and the `/shared/` path the page imports through |

## src/server: the node

### Wiring and the command

| File | What it is |
|---|---|
| `src/server/app.ts` | `startApp`: builds a node from settings, identity, engines, models, ledger, receipts, peer network and the HTTP server, and hands them to one NodeFacade |
| `src/server/cli.ts` | The `uswarm` executable: passes its arguments to the command line in `cli/` |

### src/server/core: what every domain shares

| File | What it is |
|---|---|
| `src/server/core/error-codes.ts` | Every stable error code the node answers with, in one list mirrored by the `ErrorCode` schema of the OpenAPI spec |
| `src/server/core/logger.ts` | The node's log: four levels, text or JSON lines, always to stderr so stdout stays free for the `ready` line |
| `src/server/core/request-id.ts` | The id of one HTTP request: the client's own if it is sane, else a new one, carried in answers, errors and log lines |
| `src/server/core/uswarm-error.ts` | `UswarmError`, the base of every error thrown on purpose: a message, an HTTP status, a stable code and details |

### src/server/config: the owner's settings

| File | What it is |
|---|---|
| `src/server/config/data-dir.ts` | The default data directory, `~/.uswarm`, and the one-time move of the directory of the earlier name to it |
| `src/server/config/env.ts` | `envOf`: reads `USWARM_<NAME>` variables, and for one release their deprecated spelling with a warning |
| `src/server/config/secret-box.ts` | Seals local secrets such as engine keys with the OS keychain when the desktop app offers one; plain text otherwise |
| `src/server/config/settings-store.ts` | Every setting's default and check, and `settings.json`: read, carried forward from older versions, and written |

### src/server/facade: the node behind one interface

| File | What it is |
|---|---|
| `src/server/facade/chat-error.ts` | A chat that could not be answered, with the HTTP status and the details the OpenAI and Anthropic error bodies carry |
| `src/server/facade/feature-unavailable-error.ts` | A request for something this node was not started with (a managed engine, a pipeline, updates); answered 409 |
| `src/server/facade/model-id-pattern.ts` | Tells a model asked for by its id from one asked for by name |
| `src/server/facade/node-events.ts` | The typed events NodeFacade emits beside `changed`: peers, engines, downloads, requests served |
| `src/server/facade/node-facade.ts` | `NodeFacade`, what the HTTP layer and the desktop app call; every public method delegates to a service |
| `src/server/facade/services/activity-service.ts` | What this node earned and spent, for the Activity view and its CSV export |
| `src/server/facade/services/api-key-service.ts` | The owner's API keys: checking a key, its limits and models, making and revoking keys |
| `src/server/facade/services/cluster-service.ts` | The owner's control of the llama.cpp RPC cluster and the pipeline cluster |
| `src/server/facade/services/desktop-shell-service.ts` | What the desktop app offers the node: updates, the native file picker, word that the machine changed |
| `src/server/facade/services/engine-service.ts` | Listing the engines' models again, telling peers and the page, and asking models about to be shared what they can do |
| `src/server/facade/services/external-link-service.ts` | Holds the `uswarm://model/` link the operating system handed over until the page acts on it |
| `src/server/facade/services/inference-service.ts` | Answers inference requests from a local engine or a peer, for the owner and for keyed clients, and maps failures to API errors |
| `src/server/facade/services/managed-engine-service.ts` | Installing, starting, stopping and removing the managed `llama-server` |
| `src/server/facade/services/model-discovery-service.ts` | Search across connected peers and Hugging Face |
| `src/server/facade/services/model-library-service.ts` | The model files this node holds and fetches: downloads from peers (iroh QUIC) and Hugging Face, local models, deletion |
| `src/server/facade/services/settings-service.ts` | Applies one settings change at a time to the parts of the node it concerns |
| `src/server/facade/services/starter-service.ts` | Getting a device with no model to a first one through Ollama |
| `src/server/facade/services/state-assembler.ts` | Builds the state the page draws (`/api/state`, `/api/events`) from every part of the node, changing nothing |

### src/server/http: the HTTP API and the page's server

| File | What it is |
|---|---|
| `src/server/http/answer-inference.ts` | Runs an inference route: translates the body, asks the node, and writes the reply whole or streamed |
| `src/server/http/anthropic-api.ts` | Translates Anthropic's Messages format to and from the node's one request shape |
| `src/server/http/api-keys.ts` | `ApiKeys`: the owner's keys for the keyed listener, kept as hashes in `api-keys.json` with limits and daily usage |
| `src/server/http/control-access.ts` | Who may use the page and control API: this machine, or another with the control token |
| `src/server/http/health-routes.ts` | `/healthz` and `/readyz`, for container health checks and load balancers |
| `src/server/http/http-error.ts` | A request the HTTP layer refuses itself (bad body, failed guard, no such route) |
| `src/server/http/http-server.ts` | The control listener (guards, route table, error mapping) and the keyed listener |
| `src/server/http/remote-control.ts` | Remote control proxy and `RC01` iroh stream host for managing paired `own_machines` |
| `src/server/http/key-listener.ts` | Binds the keyed API to `api_listen` and moves it when the setting changes |
| `src/server/http/node-metrics.ts` | The Prometheus text `/metrics` answers: OpenTelemetry's HTTP histogram and the node's own `uswarm_*` figures |
| `src/server/http/openai-api.ts` | Translates OpenAI's chat completions, completions, embeddings and model list to and from the node's request shape |
| `src/server/http/problem-details.ts` | The RFC 9457 Problem Details body of an error from the node's own routes |
| `src/server/http/read-json.ts` | Reads a request body that must be a JSON object, which keeps other websites from posting to the node |
| `src/server/http/read-page-file.ts` | Reads a page file, stripping a `.ts` file's types so the browser can run it |
| `src/server/http/routes/activity-routes.ts` | Activity routes: CSV exports of the owner's records |
| `src/server/http/routes/logs-routes.ts` | The Logs tag: `GET /api/logs`, the recent log lines kept in memory |
| `src/server/http/routes/anthropic-routes.ts` | Anthropic route: `/v1/messages` |
| `src/server/http/routes/api-keys-routes.ts` | API key routes: list, create (the only time a secret is shown) and revoke |
| `src/server/http/routes/clusters-routes.ts` | Cluster routes: the llama.cpp RPC cluster and the GPU pipeline |
| `src/server/http/routes/desktop-routes.ts` | Desktop routes: updates, the native file picker, links the OS handed over |
| `src/server/http/routes/downloads-routes.ts` | Download routes: peer downloads over iroh, swarm lookup, Hugging Face pulls, search and local models |
| `src/server/http/routes/groups-routes.ts` | Private group routes, including the invite that carries a group's secret |
| `src/server/http/routes/managed-engine-routes.ts` | Managed engine routes: download, start on a local GGUF, stop |
| `src/server/http/routes/metrics-routes.ts` | `/metrics`, behind the same guards as `/api/*` |
| `src/server/http/routes/peers-routes.ts` | Peer routes: adding a peer by the address its owner handed on |
| `src/server/http/routes/models-routes.ts` | `/v1/models`, answered in OpenAI's or Anthropic's shape |
| `src/server/http/routes/openai-routes.ts` | OpenAI routes: chat completions, completions and embeddings |
| `src/server/http/routes/route.ts` | What a route is, the type every routes file exports |
| `src/server/http/routes/settings-routes.ts` | Settings routes: settings, engines, pausing and resuming serving peers |
| `src/server/http/routes/starter-routes.ts` | Starter routes: a first model through an Ollama already on the device |
| `src/server/http/routes/state-routes.ts` | State routes: the snapshot and the event stream the page draws from |
| `src/server/http/send-json.ts` | The headers every answer carries and how a JSON body is written |
| `src/server/http/state-stream.ts` | The shared `/api/events` broadcaster: coalesces bursts, caps clients, drops stalled ones |
| `src/server/http/static-files.ts` | `STATIC_FILES`, the only files on disk the node serves, each with its URL and type |

### src/server/cli: the uswarm commands

| File | What it is |
|---|---|
| `src/server/cli/banner.ts` | The µSwarm name drawn in ASCII for `uswarm help` and a terminal `uswarm start` |
| `src/server/cli/cli-command.ts` | What every command is made of: its I/O, the options shared by commands that talk to a node, small print and parse helpers |
| `src/server/cli/cli-commands.ts` | The command table and the small commands: `start`, `status`, `chat`, `version`, `help`; `runCli` picks one |
| `src/server/cli/commands/config-command.ts` | `uswarm config`: reads and changes a running node's settings, never showing secrets |
| `src/server/cli/commands/doctor-command.ts` | `uswarm doctor`: checks this machine and a running node and says what to do about each finding |
| `src/server/cli/commands/keys-command.ts` | `uswarm keys`: lists, creates and revokes the keyed listener's API keys |
| `src/server/cli/commands/models-command.ts` | `uswarm models`: lists models, shares and unshares, pulls from Hugging Face and deletes |
| `src/server/cli/node-client.ts` | How the commands reach a running node: its public HTTP API through the typed client, with the control token when remote |
| `src/server/cli/start-options.ts` | Turns `uswarm start`'s flags and environment variables into `startApp`'s options |
| `src/server/cli/terminal-style.ts` | Colour and column alignment, only on a terminal and never with `NO_COLOR` |

### src/server/engines: the inference servers a node talks to

| File | What it is |
|---|---|
| `src/server/engines/engine-detection.ts` | Finds engines already running on this machine so the owner picks from a list |
| `src/server/engines/engine-kind.ts` | Which software an engine is, from what it says of itself, and the sampling fields each kind honors |
| `src/server/engines/engine-paths.ts` | Maps a file path an engine in a container names to the folder on this machine, and refuses paths outside it |
| `src/server/engines/engine-registry.ts` | The engines and their models: listing, capability probes, `modelIdOf` and which models are loaded |
| `src/server/engines/engine.ts` | The client for one OpenAI-compatible engine: list models, probe capabilities, stream a reply |
| `src/server/engines/loaded-models.ts` | Asks engines on a timer which models they hold in memory, so the catalog can say `loaded` |
| `src/server/engines/managed-engine.ts` | The managed engine: downloads a verified `llama-server` release on demand and runs it on a local GGUF |
| `src/server/engines/starter-data.ts` | What a newcomer is offered: engine install locations and download links, and the starter models with their licenses |
| `src/server/engines/starter.ts` | The starter: finds or starts Ollama and pulls a starter model through its API; installs nothing |

### src/server/models: what a model is

| File | What it is |
|---|---|
| `src/server/models/gguf-header.ts` | Reads a GGUF file's metadata and tensor table (experts, active size, quantization), never its weights |
| `src/server/models/hf-download.ts` | Hugging Face over HTTPS with no dependency: search, file listings with digests, verified downloads of static files |
| `src/server/models/hf-hub.ts` | `HubCards`: the only code that asks Hugging Face about a model, for a card's license and its bases' |
| `src/server/models/hf-snapshot.ts` | Reads a cached Hugging Face snapshot: card front matter, `config.json`, safetensors shapes and the quantization |
| `src/server/models/is-unseeded.ts` | Whether the owner turned seeding off for a model (`unseeded_models`) |
| `src/server/models/license-terms.ts` | What each license id allows when serving a model to others; keyed by license, never by model |
| `src/server/models/licenses.ts` | `licenseOf`: what a model's license allows (share, share publicly, sell), with its bases and the owner's `licenses.json` |
| `src/server/models/local-models.ts` | A bounded scan for GGUF files and safetensors snapshots already on this machine |
| `src/server/models/model-facts.ts` | `ModelFacts`: the one place that reads a model's facts and fingerprint from the model itself, cached in `model-facts.json` |
| `src/server/models/model-library.ts` | Scans `models_dir` so files no engine has loaded can still be verified and seeded |
| `src/server/models/models-disk.ts` | `ModelsDisk`: the free and total space of the disk that holds `models_dir`, read with `statfs` now and then |
| `src/server/models/rad-header.ts` | Reads a radiance `.rad` container's header, metadata and weight directory, never its weights |
| `src/server/models/thinking-signs.ts` | Whether a model reasons, as its engine states it: llama-server's chat template, Ollama's capabilities |

### src/server/network: peers and the swarm

| File | What it is |
|---|---|
| `src/server/network/dht.ts` | Finding nodes on the BitTorrent Mainline DHT: announcing under each channel's key and asking for signed announcements |
| `src/server/network/discovery.ts` | Finding nodes through Nostr relays: the signed announcement of this node's address on each channel |
| `src/server/network/groups.ts` | Private groups: a secret and an owner-signed roster each, kept in `groups.json` |
| `src/server/network/load-or-create-identity.ts` | The node's P-256 identity key pair, kept in a file only the owner can read |
| `src/server/network/model-offers.ts` | What this node offers each peer, the catalog it sends, and how demand moves its prices |
| `src/server/network/network-catalog.ts` | The network's models from peers' catalogs: each entry checked against its id, shown by what most providers claim |
| `src/server/network/network-memory.ts` | `NetworkMemory`: what was seen of each peer and model, and demand multipliers, kept in `network-memory.json` |
| `src/server/network/party-of.ts` | The party a session's peer is in a receipt |
| `src/server/network/peer-asker.ts` | The asking side: which providers to ask in what order, asking in turn, booking and checking the reply |
| `src/server/network/peer-errors.ts` | The errors a request to peers ends with (unavailable, repriced, declined, excluded, short of credit...) |
| `src/server/network/peer-network.ts` | `PeerNetwork`: joins the asking and serving sides, offers, receipts and groups over the swarm's links |
| `src/server/network/peer-requests.ts` | Our requests in flight to peers: their fragments, the silence allowed, credit offered for sale |
| `src/server/network/peer-server.ts` | The serving side: admits a peer's request, runs the content check, serves it from an engine, books and receipts it |
| `src/server/network/peer-session.ts` | A connected peer as the node keeps it: its link, who it is, and a `send` typed to the protocol |
| `src/server/network/remembered-peers.ts` | Peers reached before, kept in `peers.json` and dialed first at the next start |
| `src/server/network/sharing-gate.ts` | `SharingGate`: whether peers are served now, by the owner's switch and the idle and power rules |
| `src/server/network/swarm-seeds.ts` | Models seeded across the public swarm, from Nostr seed announcements, and reaching their seeders |
| `src/server/network/swarm.ts` | The only file that knows how nodes connect: iroh QUIC links, the handshake, signed frames, peer exchange, discovery |
| `src/server/network/wanted-list.ts` | `WantedList`: models asked for that nobody served, kept for a day and told to peers |

### src/server/economy: credit, receipts and spot checks

| File | What it is |
|---|---|
| `src/server/economy/accounting.ts` | The rules of credit in one place: booking a finished request, the receipt both sides sign, each peer's credit line |
| `src/server/economy/ledger.ts` | This node's own dealings with each peer in base units, kept in `ledger.json` |
| `src/server/economy/receipt-gossip.ts` | Passing receipts between connected peers, metered per connection |
| `src/server/economy/receipt-store.ts` | The receipts this node holds, its own and others', in `receipts.jsonl`, within bounds a stranger cannot flood |
| `src/server/economy/spot-checks.ts` | Probing providers with short requests and keeping the results in `spot-checks.json` |

### src/server/safety: the content check

| File | What it is |
|---|---|
| `src/server/safety/moderation-terms.ts` | The short word lists the content check uses to refuse sexual content involving minors |
| `src/server/safety/moderation.ts` | The content check run before a stranger is answered: word lists and an optional safety model; never logs the text |

### src/server/transfer: model downloads

| File | What it is |
|---|---|
| `src/server/transfer/file-safety.ts` | Which file names a model download may write, the names they are saved under, and file hashing |
| `src/server/transfer/model-transfers.ts` | `ModelTransfers`: direct peer-to-peer model downloads over iroh QUIC, single files and folders |
| `src/server/transfer/peer/disk-access.ts` | Reading pieces of a shared file without leaving its folder, and hashing piece by piece |
| `src/server/transfer/peer/download-verification.ts` | Checks a finished download against its manifest (SHA-256, sizes, headers) before it is moved into `models_dir` |
| `src/server/transfer/peer/file-download.ts` | Downloads one fingerprinted model file from peers, resumable |
| `src/server/transfer/peer/manifest-builder.ts` | The seeder builds and caches the manifest of a shared file, snapshot or multi-part model |
| `src/server/transfer/peer/peer-workers.ts` | Fetches pieces from several peers at once, with per-peer limits and bans after repeated failures |
| `src/server/transfer/peer/snapshot-transfer.ts` | Downloads a multi-file model (a snapshot or a split GGUF) from peers into a folder, resumable |
| `src/server/transfer/peer/transfer-client.ts` | The asker asks peers for manifests and single pieces, each on its own QUIC stream |
| `src/server/transfer/peer/transfer-manifests.ts` | What a transfer manifest is, its limits and digests, and the checks run on one a peer sent |
| `src/server/transfer/peer/transfer-protocol.ts` | The framing of a transfer request and answer on a QUIC stream |
| `src/server/transfer/peer/transfer-server.ts` | The seeder answers a peer's request for a manifest or a piece of a shared model |
| `src/server/transfer/transfer-error.ts` | The error a model transfer fails with, carrying its HTTP status |

### src/server/cluster: llama.cpp RPC clusters

| File | What it is |
|---|---|
| `src/server/cluster/cluster-engine.ts` | The main machine's side: asks helpers to lend memory, tunnels to each, runs `llama-server --rpc` across them |
| `src/server/cluster/cluster-error.ts` | A cluster request that cannot be carried out, with its HTTP status; used by both kinds of cluster |
| `src/server/cluster/cluster-lending.ts` | A helper's side: runs `rpc-server` on loopback while a paired main node asks for it |
| `src/server/cluster/cluster-programs.ts` | Where llama.cpp's cluster programs are found |
| `src/server/cluster/cluster-tunnel.ts` | The only network path into a helper's `rpc-server`: a tunnel that admits a connection after an HMAC challenge |
| `src/server/cluster/cluster.ts` | `Cluster`: pairing the owner's machines, the cluster messages and the cluster state |

### src/server/pipeline: pipeline clusters across GPUs

| File | What it is |
|---|---|
| `src/server/pipeline/ephemeral-tls.ts` | Makes a throwaway self-signed certificate for the direct TLS tensor lane, with no external tool |
| `src/server/pipeline/pipeline-cluster.ts` | `PipelineCluster`: one model split by layers across MLX, CUDA and ROCm machines over iroh streams |
| `src/server/pipeline/pipeline-env.ts` | The managed Python runtime for GPU workers: detects the GPU and installs the right packages with `uv` |
| `src/server/pipeline/pipeline-shards.ts` | Plans and downloads only the safetensors shards that cover a stage's layers, with a disk cap |
| `src/server/pipeline/pipeline-tuner.ts` | Orders helpers and tunes batch and speculation sizes from measured latency and bandwidth |
| `src/server/pipeline/pipeline-wire.ts` | The binary frame format between stages, over iroh streams and local sockets |
| `src/server/pipeline/cluster/collect-auto-helpers.ts` | Which connected GPUs a pipeline can pool in a scope, preferring those that hold the shards |
| `src/server/pipeline/cluster/coop-access.ts` | Lets every helper of a pooled pipeline chat with the pooled model through the head |
| `src/server/pipeline/cluster/decode-batcher.ts` | Schedules decode steps of several sessions in one or two overlapping micro-batches |
| `src/server/pipeline/cluster/decode-loop.ts` | The decode loop of one generation: speculative steps when they apply, else one token |
| `src/server/pipeline/cluster/direct-hosts.ts` | Local addresses a peer can dial for a direct tensor lane |
| `src/server/pipeline/cluster/failover.ts` | Rebuilds a replica when a helper fails, keeping the HTTP bridge open so requests continue |
| `src/server/pipeline/cluster/generation-state.ts` | What one generation has decided so far: tokens, committed KV length, pending drafts |
| `src/server/pipeline/cluster/head-coordinator.ts` | The head builds each replica: probes helpers, plans the layer split, loads layers, wires stages |
| `src/server/pipeline/cluster/helper-host.ts` | The helper side: answers a head's stream, runs a local stage worker, fetches the shards it needs |
| `src/server/pipeline/cluster/layer-plan.ts` | Pure placement maths: quantization, helper order, layer splits, replicas, each peer's share |
| `src/server/pipeline/cluster/model-dir.ts` | What a model folder holds and how big its weights are at a quantization |
| `src/server/pipeline/cluster/openai-bridge.ts` | The head's loopback OpenAI-compatible server over its replicas |
| `src/server/pipeline/cluster/pipeline-replica.ts` | One running replica: the local first stage and the remote stages, batching and tuning |
| `src/server/pipeline/cluster/prefill.ts` | Runs a prompt through the stages in chunks, restoring a cached prefix first |
| `src/server/pipeline/cluster/prefix-cache.ts` | Which earlier prompts' KV cache the stages still hold, and the longest one a new prompt can reuse |
| `src/server/pipeline/cluster/privacy-shield.ts` | Shielded privacy tiers and the padding that hides a prompt's length from helpers |
| `src/server/pipeline/cluster/remote-shard-paths.ts` | Limits what a peer may ask a helper to download: Hugging Face only, into a valid snapshot folder |
| `src/server/pipeline/cluster/remote-stage-client.ts` | A remote stage reached over its own iroh stream |
| `src/server/pipeline/cluster/remote-stage-opener.ts` | Loads each helper's layers, chaining helpers directly when it can and falling back to the head routing |
| `src/server/pipeline/cluster/resolve-start-options.ts` | Fills a start request from the owner's settings and loads the model to pool |
| `src/server/pipeline/cluster/speculative-decoding.ts` | The speculative decoding steps (EAGLE tree and chain, draft model, n-gram), tried in order |
| `src/server/pipeline/cluster/stage-assembly.ts` | Puts a replica's stages together once loaded, with direct TLS lanes between workers |
| `src/server/pipeline/cluster/stage-forwarder.ts` | Runs one forward pass through a replica's stages and returns the last stage's reply |
| `src/server/pipeline/cluster/stage-worker.ts` | Spawns a Python stage worker with its command and a cleaned environment |
| `src/server/pipeline/cluster/start-progress.ts` | What an attempt to build a pipeline shows while starting, from every machine |
| `src/server/pipeline/cluster/thinking-stream-parser.ts` | Splits a reasoning model's streamed text into reasoning and answer |

### src/server/system: the machine around the node

| File | What it is |
|---|---|
| `src/server/system/app-version.ts` | This copy's version, from `package.json` |
| `src/server/system/find-binary.ts` | Finds an installed program on PATH or where its installer puts it |
| `src/server/system/is-loopback-address.ts` | `isLoopbackAddress`, the one check of whether an address is this machine's alone |
| `src/server/system/node-shell.ts` | `NodeShell`, the type of what a desktop app offers the node |
| `src/server/system/owned-program.ts` | A child program the node stops with itself, and kills on exit if it was not closed |
| `src/server/system/pick-native-path.ts` | A native file or folder picker: the desktop app's, else the OS's own dialog |
| `src/server/system/release-download.ts` | Downloads a GitHub release asset, following only GitHub redirects and keeping it only if its SHA-256 matches |
| `src/server/system/user-agent.ts` | The name and version the node gives the servers it fetches from, nothing about the owner |

## src/shared: rules and contracts used everywhere

### src/shared/protocol: wire contracts

| File | What it is |
|---|---|
| `src/shared/protocol/api-client.ts` | The typed client of the node's HTTP API, generated from `docs/openapi.yaml`; never edited by hand |
| `src/shared/protocol/identity.ts` | Peer identity: P-256 keys, the peer id derived from the public key, signing and verifying |
| `src/shared/protocol/inference-request.ts` | The one inference request shape all routes and the wire share, its limits, and the asker's routing preferences |
| `src/shared/protocol/node-state.ts` | `NodeState`, the type of the state the node pushes and the page draws |
| `src/shared/protocol/protocol.ts` | The peer protocol (`uswarm_v1`): frames, messages with their normalizers and limits, refusal texts, the `Reply` |
| `src/shared/protocol/sse-events.ts` | Reads an OpenAI-style server-sent-events body one JSON document at a time |
| `src/shared/protocol/trust-scope.ts` | Trust scope hierarchy (`local`, `own`, `groups`, `public`) shared by server routing and the Chat UI |
| `src/shared/protocol/wire-session.ts` | The authenticated session over one link: `hello`, `auth`, then signed and checked frames |

### src/shared/economy: billing, prices and standing

| File | What it is |
|---|---|
| `src/shared/economy/activity.ts` | Activity rows by day, peer and model from signed receipts, and their totals |
| `src/shared/economy/credits.ts` | How a request is billed, the same on both sides: billed tokens, the worst case reserved, newcomer allowances |
| `src/shared/economy/money.ts` | Base units, credits and token amounts: exact conversion, formatting and reading what a person types |
| `src/shared/economy/pricing.ts` | Prices: the suggested price by active size, the owner's own, demand, and `cost`, the only token-to-credit conversion |
| `src/shared/economy/provider-score.ts` | Ranking providers from what this node observed, the request's cost and its standing; route sorts |
| `src/shared/economy/receipts.ts` | The receipt: body, canonical form, id, signatures and the checks anyone can run on it |
| `src/shared/economy/spot-check.ts` | The spot-check rule: a binomial test of whether a provider answers like the weights it claims |
| `src/shared/economy/standing.ts` | Standing from the served graph of receipts, credit lines, and the leaderboard |

### src/shared/models: naming and grouping models

| File | What it is |
|---|---|
| `src/shared/models/listings.ts` | Listings: copies of one model grouped by the repository they declare, and the precision rule a route holds them to |
| `src/shared/models/model-name.ts` | `modelName`: what a model is called on screen, never from its engine's id while anything else names it |
| `src/shared/models/model-status.ts` | What the owner is told about each model's sharing and what needs attention |
| `src/shared/models/quantization.ts` | The quantization shape `{ label, bits, scheme }`, GGUF file types, OpenRouter's levels |
| `src/shared/models/standard-copy.ts` | Points out a better-supported copy of a model under the same name; ranks nothing |

### src/shared/ui: pure page logic

| File | What it is |
|---|---|
| `src/shared/ui/conversations.ts` | The chat's conversations in `localStorage`: shape, limits, branches, images, sampling, search, pinning, Markdown export, and the messages sent to a model |
| `src/shared/ui/escape-html.ts` | `esc`, through which every value written into the page's HTML goes |
| `src/shared/ui/explore.ts` | The catalog of network listings: search, filters, sorting and the API snippet |
| `src/shared/ui/memory-fit.ts` | Whether a model file fits this device's memory (fits, tight, too large), for Get Models |
| `src/shared/ui/row-selection.ts` | Choosing several rows with clicks, Ctrl clicks and Shift clicks |
| `src/shared/ui/disk-usage.ts` | What the models on this device take on disk, each counted once |
| `src/shared/ui/download-eta.ts` | A download's share done and time left at its present speed |
| `src/shared/ui/markdown.ts` | Renders a reply's Markdown with a fixed set of tags, escaping every character |
| `src/shared/ui/system-presets.ts` | The chat's named system-prompt presets: limits, saving, replacing and reading them from storage |
| `src/shared/ui/qr-code.ts` | QR codes (byte mode, level M, versions 1 to 40) for text another device reads, drawn as SVG |
| `src/shared/ui/prompt-redaction.ts` | Scans outgoing chat prompts locally for secrets and PII and replaces them with reversible placeholders |
| `src/shared/ui/model-view.ts` | Restores which Models columns a viewer sees, showing columns added since |
| `src/shared/ui/table-sort.ts` | How every table in the page sorts: the one comparator, a stable sort with empty values last, the ascending, descending, natural cycle of a header, the values a column sorts by (number, text, time, status), and the columns of Discover, Files, Wanted, the leaderboard and Activity |
| `src/shared/ui/settings-file.ts` | A settings file: the settings as JSON without engine keys or paired machines, read back against the settings in force, the defaults a reset puts back, and what either would change |
| `src/shared/ui/settings-search.ts` | What Settings' search box matches: every word typed in a setting's label or help text |
| `src/shared/ui/page-route.ts` | The page's address fragment as a route (a view, a Settings section or a dialog), as the page and the desktop app's tray name them |

## src/page: the page

### Entry points and assets

| File | What it is |
|---|---|
| `src/page/README.md` | How the page is laid out in layers and what each may import |
| `src/page/app.ts` | The page's entry: mounts every view and draws the state the node pushes |
| `src/page/boot.ts` | Runs before the first paint: applies the chosen theme and reports startup crashes |
| `src/page/icon.svg` | The µSwarm mark, from which every icon is drawn |
| `src/page/icons/*` | The favicon, home-screen and web-app icons |
| `src/page/images/*` | The welcome screens' illustrations, in dark and light versions |
| `src/page/index.html` | The page's one HTML document: the window's markup, its stylesheets and scripts |
| `src/page/manifest.webmanifest` | The web app manifest: name, colors and icons |
| `src/page/robots.txt` | Tells crawlers to stay away; the page is for its owner only |

### Libraries, the node's API and the store

| File | What it is |
|---|---|
| `src/page/lib/format.ts` | Pure text formatting of numbers, sizes, prices, credit and times |
| `src/page/lib/save-file.ts` | Offers text the page made as a file to download |
| `src/page/lib/peer-notes.ts` | What the Peers view says of peers turned away and seen before, and the blocked list after a change |
| `src/page/node-api/client.ts` | The only code that asks the node over HTTP, through the typed API client |
| `src/page/node-api/events.ts` | The streams the page reads: the pushed state, a starter download, a chat reply |
| `src/page/store/actions/chat.ts` | Chat actions: re-exports the streamed chat reply |
| `src/page/store/actions/gpu-pool-models.ts` | Adding models to and removing them from the GPU Pool list |
| `src/page/store/actions/gpu-pool.ts` | Starting and stopping the pipeline, its runtime and the RPC cluster, and pairing machines |
| `src/page/store/actions/peers.ts` | Peers reached by hand: adding one by address, blocking and unblocking |
| `src/page/store/actions/groups.ts` | Private groups: making, joining, leaving, inviting, removing members and sharing models with them |
| `src/page/store/actions/models.ts` | Finding, downloading, deleting and sharing models, model downloads, and the starter model |
| `src/page/store/actions/node.ts` | Receiving the node's state and sending commands that answer with it |
| `src/page/store/actions/settings.ts` | Settings, engines and the managed engine, API keys, updates and links handed over from outside |
| `src/page/store/conversations.ts` | The chat's conversations as the page holds them, saved through `storage` |
| `src/page/store/gpu-pool-models.ts` | The GPU Pool list, kept in this browser |
| `src/page/store/selectors.ts` | Data derived from the state: all models, model rows, chat targets |
| `src/page/store/storage.ts` | Every `localStorage` key the page uses, read and written safely |
| `src/page/store/store.ts` | The page's state: what the node pushed and what several views share, with `update` and `subscribe` |

### Components

| File | What it is |
|---|---|
| `src/page/components/alert-strip.ts` | The strip above a list that tells of a failure (an alert) or a notice (a status) |
| `src/page/components/badge.ts` | Badges, tags and chips: short labels beside a name, in words |
| `src/page/components/button.ts` | Buttons and links drawn as buttons, with the page's kinds and sizes (Button pattern) |
| `src/page/components/computed-styles.ts` | Sizes computed from data (a bar's fill) set through the CSSOM instead of style attributes |
| `src/page/components/confirm-dialog.ts` | Asking one question in the page's own dialog instead of `confirm()` (Alert dialog pattern) |
| `src/page/components/context-menu.ts` | Menus that float over the page: items, keeping them inside the window, arrow keys (Menu button pattern) |
| `src/page/components/copy-button.ts` | A button that copies a text and says "Copied" on itself for a moment |
| `src/page/components/data-table.ts` | Tables, sortable and plain headers, `sortableTable` and each table's sort kept per viewer, the one listener a view root needs for its tables' sorts, the columns menu, and column widths by drag or keyboard on every table with an id (Table pattern) |
| `src/page/components/dialog.ts` | The one modal dialog: its title, focus kept inside, Escape, and its controls' actions answered by one listener (Dialog pattern) |
| `src/page/components/disclosure.ts` | Details blocks and show/hide toggle buttons (Disclosure pattern) |
| `src/page/components/dom.ts` | Finding elements, escaped attributes, the page's one HTML sink behind the Trusted Types policy, and redrawing a part only when it changed |
| `src/page/components/download-strip.ts` | Progress bars and a running download's bar, words and Cancel |
| `src/page/components/empty-state.ts` | What a list or pane says when it has nothing to show |
| `src/page/components/form-field.ts` | Labelled inputs with their hints |
| `src/page/components/icon.ts` | The page's one set of line icons, as inline SVG hidden from assistive technology |
| `src/page/components/splitter.ts` | The bar between a list and its detail pane, by drag or keyboard (Window splitter pattern) |
| `src/page/components/qr-figure.ts` | A QR code of an invite, peer id or address, with its caption |
| `src/page/components/state-chip.ts` | A status as a word with a colored dot that only repeats it |
| `src/page/components/switch.ts` | On/off settings as switches, a switch after its words, and checkbox rows for a choice among several (Switch pattern) |
| `src/page/components/tabs.ts` | Tab lists tied to their panels, horizontal or vertical, with arrow keys (Tabs pattern) |
| `src/page/components/toast.ts` | Status lines that say how an action went |
| `src/page/components/tooltip.ts` | The page's one tooltip: every control's `data-tip`, shown on hover and focus, hidden on Escape, kept inside the window (Tooltip pattern) |
| `src/page/components/chart.ts` | A bar chart of a few series over days, drawn as SVG from figures the page has, with a text equivalent; shown by Studio only (Activity) |

### Views, one folder per screen

| File | What it is |
|---|---|
| `src/page/views/activity/activity-view.ts` | Activity: credit earned and spent, by period, with its chart and table |
| `src/page/views/chat/composer.ts` | Chat: sending a message, streaming the reply, message actions |
| `src/page/views/chat/attachments.ts` | Chat: the images attached to the message being written, scaled to fit storage |
| `src/page/views/chat/conversation-list.ts` | Chat: the list of conversations, its search and pins |
| `src/page/views/chat/messages.ts` | Chat: a conversation's messages, replies as they arrive, setup steps of an empty chat |
| `src/page/views/chat/presets.ts` | Chat: applying, saving and deleting system-prompt presets |
| `src/page/views/chat/model-picker.ts` | Chat: choosing the model or listing and the chat's options |
| `src/page/views/cluster/pairing.ts` | Pairing the owner's machines with codes, and starting and stopping the RPC cluster |
| `src/page/views/discover/discover-controls.ts` | Get Models: search, filters, sorting, tabs and panes |
| `src/page/views/discover/discover-detail.ts` | Get Models: the selected repository's files, downloads and transfers |
| `src/page/views/discover/discover-list.ts` | Get Models: the swarm and Hugging Face catalog and its list |
| `src/page/views/gpu-pool/gpu-pool-view.ts` | GPU Pool: drawing the view, one pane after another, from one snapshot |
| `src/page/views/gpu-pool/legacy-rpc.ts` | GPU Pool › Tuning: the legacy LAN llama.cpp RPC cluster's controls |
| `src/page/views/gpu-pool/pool-controls.ts` | GPU Pool: saving, starting, stopping, presets and adding models |
| `src/page/views/gpu-pool/pool-general.ts` | GPU Pool › General: the selected model's piece map and facts |
| `src/page/views/gpu-pool/pool-gpus.ts` | GPU Pool › GPUs & layers: each GPU with its layers, and how the engine is doing |
| `src/page/views/gpu-pool/pool-logger.ts` | GPU Pool › Logger: the pool's milestones |
| `src/page/views/gpu-pool/pool-memory.ts` | GPU Pool › Memory & privacy: network, memory cap, privacy and lending |
| `src/page/views/gpu-pool/pool-models.ts` | GPU Pool: tabs, its model list and local models that can join |
| `src/page/views/gpu-pool/pool-snapshot.ts` | GPU Pool: what every pane is drawn from, worked out once per drawing |
| `src/page/views/gpu-pool/pool-table.ts` | GPU Pool: the toolbar and the list of models in the pool |
| `src/page/views/gpu-pool/pool-tuning.ts` | GPU Pool › Tuning: backend, wire format, draft model and the worker runtime |
| `src/page/views/groups/groups-view.ts` | Friends & Devices: the public network and private groups with their detail pane |
| `src/page/views/models/model-facts.ts` | Models: what is said about a model (where it runs, size, format, license, source, price) |
| `src/page/views/models/model-list-controls.ts` | Models: the list's controls (selection, row menu, keyboard, sharing and seeding switches) |
| `src/page/views/models/model-entries.ts` | Models: what the owner states about a model in its details pane (size, source, quantization, price), saved per model |
| `src/page/views/models/model-bulk.ts` | Models: choosing several models and the bar that shares, prices or deletes them at once |
| `src/page/views/models/model-card.ts` | Models: the Card tab, a model's README drawn as escaped Markdown |
| `src/page/views/models/model-loading.ts` | Models: loading a model into the built-in llama-server and unloading it, and showing its files |
| `src/page/views/models/model-pane-controls.ts` | Models: the details pane's tabs and controls |
| `src/page/views/models/model-pane.ts` | Models: the side pane of a selected model (providers, downloads, API snippet) |
| `src/page/views/models/model-table.ts` | Models: `MODEL_COLUMNS`, sorting, the column menu and sharing cells |
| `src/page/views/models/models-view.ts` | Models: alerts, rows and selection; mounts the list, pane and starter controls |
| `src/page/views/models/network-filters.ts` | Models: filters of the models on the network |
| `src/page/views/models/row-menu.ts` | Models: the row menu, and deleting a model from this device |
| `src/page/views/models/starter.ts` | Models: the first-model panel through Ollama for a device with none, and its controls |
| `src/page/views/models/wanted.ts` | Models: the wanted list, and finding a model on the DHT |
| `src/page/views/peers/peers-view.ts` | Peers and the leaderboard |
| `src/page/views/settings/api-keys.ts` | Settings: API keys |
| `src/page/views/settings/desktop.ts` | Settings: desktop app options and updates, shown only in the app |
| `src/page/views/settings/engines.ts` | Settings: the managed engine, chosen engines and their folders |
| `src/page/views/settings/path-pickers.ts` | Settings: choosing files and folders through the app's dialog |
| `src/page/views/settings/setting-readers.ts` | How a setting is shown in a field and read back, including credit |
| `src/page/views/settings/settings-form.ts` | Settings: sections, the form's fields and saving them |
| `src/page/views/settings/settings-file.ts` | Settings › General › Settings file: export, import and reset to defaults, each asking first with every change |
| `src/page/views/settings/settings-search.ts` | Settings' search box: hides settings, cards, sections and section-list entries that do not match |
| `src/page/views/settings/node-logs.ts` | The node log dialog: the recent lines from `GET /api/logs`, a level filter, copy and download |
| `src/page/views/shell/device-switcher.ts` | Toolbar device switcher and remote banner for controlling paired devices in-window |
| `src/page/views/shell/dialogs.ts` | The window's dialogs, one at a time, and links handed over from outside |
| `src/page/views/shell/hash-route.ts` | Shows the view, Settings section or dialog the address fragment names, then clears it |
| `src/page/views/shell/shortcuts.ts` | Keyboard shortcuts: Ctrl/Cmd+1 to 9 for the sidebar's views, and the list of every shortcut, opened with ? |
| `src/page/views/shell/node-state.ts` | What is redrawn on every state push, and what shows while the node is gone |
| `src/page/views/shell/page-tabs.ts` | Ties every tab list of the page to the panels it controls |
| `src/page/views/shell/sidebar.ts` | The sidebar, switching views, the toolbar search and resizable panes |
| `src/page/views/shell/status-bar.ts` | The status bar: sharing switch, peers, privacy, transfers, credit, engines, updates |
| `src/page/views/shell/theme.ts` | The light, dark or system theme switch |
| `src/page/views/shell/design.ts` | The page's design, Classic or Studio: applied to the root as `data-design`, kept per browser, chosen in Settings › General |
| `src/page/views/welcome/welcome-screen.ts` | The full-window welcome screen of the first run |

### Stylesheets

| File | What it is |
|---|---|
| `src/page/styles/tokens.css` | Design tokens: every color (light and dark), the spacing and type scales; the only stylesheet with colors |
| `src/page/styles/base.css` | Element defaults and the window's grid |
| `src/page/styles/components/bars.css` | Progress and ratio bars, download rows |
| `src/page/styles/components/buttons.css` | Button kinds and sizes |
| `src/page/styles/components/chips.css` | Status dots, chips, tags, badges and pills |
| `src/page/styles/components/code.css` | Code blocks and copyable values |
| `src/page/styles/components/dialogs.css` | The modal dialog |
| `src/page/styles/components/empty-state.css` | What an empty list or pane shows |
| `src/page/styles/components/facts.css` | Fact lists in detail panes |
| `src/page/styles/components/forms.css` | Form layout, fields and choices |
| `src/page/styles/components/icon.css` | The line icons' size beside or instead of a label |
| `src/page/styles/components/markdown.css` | A reply's rendered Markdown |
| `src/page/styles/components/menus.css` | Context menus and filter popovers |
| `src/page/styles/components/segmented.css` | Segmented controls, including the share box |
| `src/page/styles/components/sidebar.css` | The sidebar navigation |
| `src/page/styles/components/splitter.css` | The draggable splitter and the detail pane under a list |
| `src/page/styles/components/status-bar.css` | The status bar |
| `src/page/styles/components/strips.css` | Bars of controls and messages above lists, filter bars |
| `src/page/styles/components/tables.css` | Dense sortable, resizable tables |
| `src/page/styles/components/tabs.css` | Tab lists and the detail pane's collapse toggle |
| `src/page/styles/components/toast.css` | Status lines and their tones |
| `src/page/styles/components/toolbar.css` | The toolbar and its search and select controls |
| `src/page/styles/components/tooltip.css` | The tooltip bubble, in the theme's surface colours |
| `src/page/styles/components/chart.css` | The bar chart hidden, for Classic; Studio's design stylesheets draw it |
| `src/page/styles/components/qr-figure.css` | A QR code's size, its dark-on-light modules in both themes, and its caption |
| `src/page/styles/components/update-banner.css` | The banner offering an app update |
| `src/page/styles/components/utilities.css` | Small shared utilities (monospace numbers, muted text) |
| `src/page/styles/views/activity.css` | The Activity view |
| `src/page/styles/views/chat.css` | The Chat view |
| `src/page/styles/views/discover.css` | The Get Models view |
| `src/page/styles/views/gpu-pool.css` | The GPU Pool view |
| `src/page/styles/views/groups.css` | The Friends & Devices view |
| `src/page/styles/views/layout.css` | Per-view overrides of the shell and narrow-window rules |
| `src/page/styles/design/studio-shell.css` | Studio's window: Geist, controls, the rail, section list, header line and system card grid from 1024 px |
| `src/page/styles/design/studio-tables.css` | Studio's lists: mono caption headers, 48 px rows, the selected row's blue edge, the two-line model cell |
| `src/page/styles/design/studio-panes.css` | Studio's detail panes: the right inspector from 1024 px, its header, tabs, facts and pinned actions |
| `src/page/styles/design/studio-chat.css` | Studio's chat, Settings cards and Activity tiles and bar chart |
| `src/page/styles/design/studio-welcome.css` | Studio's welcome screens: Geist, the canvas, panels and the inverted call to action |
| `src/page/fonts/Geist-Variable.woff2` | Geist, the variable text face Studio uses (from the `geist` npm package 1.10.0, SIL Open Font License) |
| `src/page/fonts/GeistMono-Variable.woff2` | Geist Mono, the variable monospace face Studio uses (from the `geist` npm package 1.10.0, SIL Open Font License) |
| `src/page/fonts/OFL.txt` | The SIL Open Font License of the bundled Geist fonts |
| `src/page/styles/views/models.css` | The Models view |
| `src/page/styles/views/peers.css` | The Peers view |
| `src/page/styles/views/settings.css` | The Settings view |
| `src/page/styles/views/welcome.css` | The welcome screens |

## src/desktop: the desktop app

| File | What it is |
|---|---|
| `src/desktop/main.ts` | The Electron entry: runs a node in-process, shows its page, keeps it running from the tray |
| `src/desktop/lifecycle/environment.ts` | This launch's configuration: file locations, icons, port, platform abilities |
| `src/desktop/lifecycle/process-setup.ts` | What must happen before the app is ready: stdio guard, renderer settings, the one-time move of the earlier name's data folder |
| `src/desktop/lifecycle/shutdown.ts` | `Shutdown`: the one way out, closing the node before the process ends |
| `src/desktop/menus/app-menus.ts` | The tray menu and the application menu, built from the same items |
| `src/desktop/menus/tray-status.ts` | The tray's activity line: peers connected, requests served now and downloads under way |
| `src/desktop/system/external-links.ts` | Receives `uswarm:` links from the OS and holds them until the node is ready |
| `src/desktop/system/shell-bridge.ts` | Builds the `NodeShell` the app hands the node: idle time, power, updates, keychain, file picker, showing a model's files, login item |
| `src/desktop/system/desktop-notifications.ts` | Shows Electron notifications for the node's events while `desktop_notifications` is on |
| `src/desktop/system/event-notices.ts` | Which notifications to show and when: first peer connection, finished download, content-check stop, group joined; coalesced and rate-limited |
| `src/desktop/updates/app-updates.ts` | `AppUpdates`: auto-updates from GitHub Releases, only in a packaged app |
| `src/desktop/updates/mac-updater.ts` | The macOS updater that works for unsigned builds: reads the release feed from allowed hosts, checks the download's SHA-512 and swaps the app bundle |
| `src/desktop/window/main-window.ts` | `MainWindow`: the app's one window, hidden rather than closed |
| `src/desktop/window/window-security.ts` | What the window may do: show only the app, open https links in the browser, no permissions but a clipboard write |

## workers: Python GPU stage workers

| File | What it is |
|---|---|
| `workers/pipeline/direct_transport.py` | The encrypted direct tensor transport between workers (TLS 1.3 with a pinned certificate) |
| `workers/pipeline/draft_discovery.py` | Finds a small draft model that matches the served one, for speculative decoding |
| `workers/pipeline/eagle3.py` | EAGLE-3 and native MTP draft heads for speculative decoding |
| `workers/pipeline/fused_quant.py` | FP8 and INT4 matrix kernels for the PyTorch worker |
| `workers/pipeline/mistral5_stage.py` | Portable PyTorch pipeline-parallel stage backend and Tekken tokenizer adapter for Mistral 5 (NemoChonk Nano & Flash, MXFP4 + RAM offload) |
| `workers/pipeline/speculative.py` | N-gram, tree and draft-head speculation helpers |
| `workers/pipeline/stage_mlx.py` | Runs a slice of a model's layers with MLX (Apple Silicon, NVIDIA with mlx-cuda) |
| `workers/pipeline/stage_server.py` | The stage worker server the node starts: listens on a Unix socket, speaks the pipeline wire format, and handles chat templates on the first stage |
| `workers/pipeline/stage_torch.py` | Runs a slice of a model's layers with PyTorch (CUDA, ROCm, MPS, CPU) |
| `workers/pipeline/wire.py` | The worker's side of the binary frame format, MXFP8 conversion and shared-seed sampling |

## scripts and skills

| File | What it is |
|---|---|
| `scripts/generate-api-client.ts` | Writes `src/shared/protocol/api-client.ts` from `docs/openapi.yaml` (`npm run api:client`) |
| `scripts/generate-notices.ts` | Generates `THIRD_PARTY_NOTICES.txt` from `package-lock.json` and installed `node_modules` |
| `scripts/install.sh` | Installs a node and its service on Linux or macOS, migrates an install of the earlier name and its data, and uninstalls by its manifest |
| `scripts/make-tray-icons.ts` | Makes the Windows and Linux tray icons from `build/icon.png` (`npm run icons:tray`) |
| `scripts/test-doctor.ts` | Prints which optional test pieces this machine has (llama.cpp, Python, Chromium, links) and which test files skip without each (`npm run test:doctor`) |
| `skills/uswarm/SKILL.md` | The agent skill: how a coding agent uses a running node's APIs and pools |

## build: icons and installer resources

| File | What it is |
|---|---|
| `build/entitlements.mac.plist` | macOS entitlements for the hardened runtime, including the one that lets an ad-hoc signed app load its frameworks |
| `build/icon.png` | The 1024 px app icon from which electron-builder makes every platform's icons |
| `build/installer/installer.nsh` | Adds a page to the Windows uninstaller saying the node's data folder is kept |
| `build/installer/license.txt` | The license and terms of use for Windows installers (UTF-8 with BOM for NSIS) |
| `build/installer/license-mac.txt` | The same license and terms of use without BOM for macOS DMG and PKG installers |
| `build/tray*` | Tray icons: macOS template images, the Windows `.ico` and the Linux PNGs |

## docs

| File | What it is |
|---|---|
| `docs/README.md` | The docs index: every page in reading order, in parts |
| `docs/01-how-it-works.md` | How it works: fingerprints, listings, quantization, chat, browsing the swarm |
| `docs/02-glossary.md` | Every term µSwarm uses, with the page that explains it |
| `docs/03-install.md` | Getting started: installers, source, Docker, a first engine and model |
| `docs/04-engines.md` | The engines a node uses, their keys and paths |
| `docs/05-cli.md` | The `uswarm` commands, their output and exit codes |
| `docs/06-api.md` | Every HTTP route, routing fields, errors and API keys |
| `docs/07-build-on-uswarm.md` | Building on a node: apps on its OpenAI and Anthropic APIs, the typed client, an embedded node, CLI scripts and monitoring, each with a tested sample |
| `docs/08-network.md` | Discovery, private groups and identity |
| `docs/09-choosing-peers.md` | How a node ranks peers and spot-checks them |
| `docs/10-economy.md` | Receipts, credit lines, prices, demand, billing, activity, the wanted list |
| `docs/11-safety-and-licenses.md` | The content check, blocked terms, safety models and license checks |
| `docs/12-server.md` | Running a node on a server with the installer |
| `docs/13-operators.md` | The guide for people who run a node: boundaries, threat model, moderation and licensing |
| `docs/14-cluster.md` | llama.cpp RPC clusters across the owner's machines |
| `docs/15-pipeline-cluster.md` | Pipeline clusters split by layers across GPU vendors |
| `docs/16-settings.md` | Every setting and the files in the data directory |
| `docs/17-protocol.md` | The signed frames and message types of the peer protocol |
| `docs/18-reference.md` | Where each fact is written down, environment variables and ports |
| `docs/19-faq.md` | Short answers to common questions |
| `docs/20-development.md` | The repository layout, test suites and CI |
| `docs/21-architecture.md` | The patterns the code follows, the plan, checklists, the site map and the file map |
| `docs/22-typescript-migration.md` | How the code moved to TypeScript and its folders, and why |
| `docs/23-typescript-version.md` | Which TypeScript the project uses and why |
| `docs/24-repository-guide.md` | This page |
| `docs/assets/uswarm.jpg` | The banner at the top of the README |
| `docs/openapi.yaml` | The OpenAPI spec of the node's HTTP API, from which the typed client is generated |
| `docs/screenshots/*.png` | Screenshots of the page used in the README and the docs |
| `docs/superpowers/specs/2026-12-15-studio-design.md` | The design of Studio, the second page design beside Classic, as agreed before building it |

## tests

### tests/support: what the tests share

| File | What it is |
|---|---|
| `tests/support/cluster/bin/llama-server` | Extensionless launcher that puts the `llama-server` stand-in on PATH |
| `tests/support/cluster/bin/rpc-server` | Extensionless launcher that puts the `rpc-server` stand-in on PATH |
| `tests/support/cluster/stand-ins/llama-server.ts` | Stands in front of the real `llama-server` on builds without RPC, checking each `--rpc` address echoes |
| `tests/support/cluster/stand-ins/rpc-server.ts` | Stands where `rpc-server` would on builds without RPC: listens and echoes every byte |
| `tests/support/engines/chatless-engine.ts` | A real engine whose model refuses every chat |
| `tests/support/engines/gguf-engine.ts` | A real HTTP engine that serves the fixture as llama-server presents it (`/props`, `/v1/models`, `/metrics`, streamed replies with usage), standing in where llama-server is not installed |
| `tests/support/engines/keyed-engine.ts` | A real engine that requires a bearer key, reports the headers it got, and can name a file or root for its model |
| `tests/support/engines/one-at-a-time-engine.ts` | A real engine that answers one request at a time and drops others, like a short listen backlog |
| `tests/support/engines/unsteady-engine.ts` | A real engine that fails its first requests, like one still loading |
| `tests/support/engines/usageless-engine.ts` | A real engine that streams without reporting usage, optionally slowly |
| `tests/support/fake-node.ts` | A stand-in node API for the command line's tests, and `runCommand` |
| `tests/support/helpers.ts` | Real pieces for tests: nodes on scratch directories, engines, relays, a private DHT, the fixture model's ids |
| `tests/support/hub-replay.ts` | A local server that replays saved Hugging Face answers |
| `tests/support/page-window.ts` | Opens a test node's page in an Electron window |
| `tests/support/page-imports.ts` | Lets a test import the page's modules as Node files, resolving `/shared/` as the node serves it |
| `tests/support/pipeline-mock-worker.mts` | A deterministic stand-in stage worker for fast pipeline tests |
| `tests/support/protocol-fixtures.ts` | Sample requests, replies and prices, and the peer parser as tests probe it |
| `tests/support/rad-file.ts` | Writes real `.rad` containers laid out as radiance reads them |
| `tests/support/receipt-fixtures.ts` | Real identities and fully signed receipts |
| `tests/support/relay.ts` | A local Nostr relay over a real WebSocket, for discovery tests |
| `tests/support/memory-event-repository.ts` | An in-memory event store for the test relay, used when `better-sqlite3` has no build for this Node.js |
| `tests/support/memory-stream.ts` | One side of an iroh stream held in memory, for tests that send exactly what a hostile peer would |
| `tests/support/hub-tree.ts` | What Hugging Face's tree API lists for a repository's files, with their digests, for test servers that stand in for the hub |
| `tests/support/escaping.ts` | Checks that a component shows hostile text exactly as `esc` writes it, as many times as it was given, and none of it as markup |
| `tests/support/requirements.ts` | Checks once per process which optional pieces the machine has, so a test that needs a missing one is skipped with its reason |
| `tests/support/schema-check.ts` | Checks a value against a schema of the OpenAPI spec |
| `tests/support/test-engines.ts` | Puts the llama.cpp build `npm run test:setup` downloaded first on PATH |

### tests/shared

| File | What it is |
|---|---|
| `tests/shared/economy/activity.test.ts` | Activity rows add up the same by day, model and peer, for the period only |
| `tests/shared/economy/credits.test.ts` | Billing: token bounds, interrupted replies, prompt tokens, the same on both sides |
| `tests/shared/economy/money.test.ts` | Credits and token amounts are written and read back exactly |
| `tests/shared/economy/pricing.test.ts` | Suggested prices, owner prices, demand and `cost` |
| `tests/shared/economy/provider-score.test.ts` | Observations, ranking, route sorts and dropping providers that failed spot checks |
| `tests/shared/economy/receipts.test.ts` | Receipt signatures, canonical form, ids and tampering |
| `tests/shared/economy/spot-check.test.ts` | The spot-check rule, marking and clearing a provider, and the probes |
| `tests/shared/economy/standing.test.ts` | Standing through the served graph, credit lines, rings that serve only themselves |
| `tests/shared/models/listings.test.ts` | How copies are grouped into listings and how a listing is named and priced |
| `tests/shared/models/model-name.test.ts` | Which name a model is shown by |
| `tests/shared/models/model-status.test.ts` | Share states, what the chooser ticks, what needs attention |
| `tests/shared/models/quantization.test.ts` | Quantization from GGUF, stored parts and the wire, and OpenRouter's levels |
| `tests/shared/models/standard-copy.test.ts` | When a better-supported copy is pointed out |
| `tests/shared/protocol/api-client.test.ts` | The typed client's requests and how refusals reach the caller |
| `tests/shared/protocol/identity.test.ts` | Peer ids bound to keys, and signed frames that verify only in order |
| `tests/shared/protocol/inference-request.test.ts` | Request normalization, routing fields and deeply nested input |
| `tests/shared/protocol/protocol.test.ts` | Wire pieces reassemble, messages survive parsing, hostile messages are refused |
| `tests/shared/protocol/sse-events.test.ts` | Server-sent events read the same however the bytes are split |
| `tests/shared/ui/conversations.test.ts` | Conversations: migration, titles, cut-short replies, limits, branches, images, sampling, search, pins, Markdown export |
| `tests/shared/ui/escape-html.test.ts` | `esc` leaves nothing that breaks out of text or an attribute |
| `tests/shared/ui/explore.test.ts` | Catalog entries, naming, search and every filter and sort |
| `tests/shared/ui/memory-fit.test.ts` | The memory a model can run from and whether a file fits it |
| `tests/shared/ui/row-selection.test.ts` | Choosing rows with clicks, Ctrl clicks and Shift clicks |
| `tests/shared/ui/disk-usage.test.ts` | Models counted once by their file, folder or id |
| `tests/shared/ui/download-eta.test.ts` | A download's time left, and how it reads |
| `tests/shared/ui/markdown.test.ts` | Markdown renders the expected tags and a reply can add no markup |
| `tests/shared/ui/system-presets.test.ts` | System-prompt presets: saving, replacing, limits and reading what was stored |
| `tests/shared/ui/qr-code.test.ts` | The QR encoder against the standard's vectors and a reference encoder's symbols |
| `tests/shared/ui/prompt-redaction.test.ts` | Secret/PII detection, consistent multi-turn placeholder redaction, and local restoration |
| `tests/shared/ui/model-view.test.ts` | Restored Models columns, with columns added later |
| `tests/shared/ui/table-sort.test.ts` | Sorting of the page's tables |
| `tests/shared/ui/settings-file.test.ts` | The settings file: what it leaves out, reading it back, the changes and the reset |
| `tests/shared/ui/settings-search.test.ts` | Settings' search: query words and matching |
| `tests/shared/ui/page-route.test.ts` | The address fragment as a route |

### tests/page

| File | What it is |
|---|---|
| `tests/page/components/alert-strip.test.ts` | Alert strips are read out by their tone and escape their messages |
| `tests/page/components/badge.test.ts` | Badges, tags and chips escape their text |
| `tests/page/components/button.test.ts` | Buttons: kinds, states, escaped labels, links that open safely |
| `tests/page/components/computed-styles.test.ts` | Only a percentage from 0 to 100 is set through the CSSOM |
| `tests/page/components/confirm-dialog.test.ts` | The question is escaped and the safe answer comes first |
| `tests/page/components/context-menu.test.ts` | Menu items, menus kept inside the window, and arrow keys |
| `tests/page/components/copy-button.test.ts` | A copy button carries its text escaped |
| `tests/page/components/data-table.test.ts` | Plain tables, sortable headers (arrow, tooltip, plain action columns), each table's kept sort, the columns button and keyboard column widths |
| `tests/page/components/dialog.test.ts` | Dialogs are titled and keep Tab inside |
| `tests/page/components/disclosure.test.ts` | Details blocks and show/hide toggles say what they hide |
| `tests/page/components/dom.test.ts` | Escaped attributes and the one HTML sink |
| `tests/page/components/download-strip.test.ts` | Progress bars are progressbars filled through data, never style attributes |
| `tests/page/components/empty-state.test.ts` | Empty states are escaped paragraphs |
| `tests/page/components/form-field.test.ts` | Fields are named by their labels and described by their hints |
| `tests/page/components/icon.test.ts` | Icons are decorative SVG from one set, in the text color |
| `tests/page/components/splitter.test.ts` | Detail panes keep between their smallest height and room for the list |
| `tests/page/components/qr-figure.test.ts` | A QR figure holds its text as a code, escaped, and is nothing when too long |
| `tests/page/components/state-chip.test.ts` | A status is carried by its word |
| `tests/page/components/switch.test.ts` | Switches are role=switch checkboxes inside their labels |
| `tests/page/components/tabs.test.ts` | Tab lists move with the arrow keys and name their panels |
| `tests/page/components/toast.test.ts` | Status lines write text, never markup |
| `tests/page/components/tooltip.test.ts` | Tooltips: placement inside the window, hover delay, focus, Escape and blur, and every control in the page's markup having one |
| `tests/page/components/chart.test.ts` | The bar chart: bar heights, a titled bar per figure, the figures in words, an empty run |
| `tests/page/views/models/model-card.test.ts` | The Card tab: front matter left out, and which models carry a card |
| `tests/page/views/shell/design.test.ts` | The design choice: Classic and Studio, a bad value as Classic, kept and told, and boot.ts applying it before the first paint |
| `tests/page/views/shell/theme.test.ts` | A picked theme cross-fades through a view transition, and applies at once without one or under reduced motion |
| `tests/page/lib/format.test.ts` | Sizes, parameter counts, times, credits and prices as the page writes them, a unit boundary included |
| `tests/page/node-api/events.test.ts` | How the page reads a streamed chat reply: pieces, who answered, a refusal for lack of credit |
| `tests/page/store/selectors.test.ts` | What the Models list draws and what Chat can talk to, from the node's state |
| `tests/page/store/store.test.ts` | Updates, listeners, and a node state stored with everything worked out from it |
| `tests/page/views/models/model-entries.test.ts` | How a number and a price the owner types about a model are read |
| `tests/page/lib/peer-notes.test.ts` | The Peers view's notes on peers turned away and seen before, the blocked list, and how many log entries show |
| `tests/page/store/storage.test.ts` | Every key the page keeps is `uswarm_*`, and the keys of the earlier name move to it once |

### tests/server

| File | What it is |
|---|---|
| `tests/server/core.test.ts` | Wire sessions, the parser, identity files, the ledger and reservations, at the node's core |
| `tests/server/node.test.ts` | Real nodes, real engines and a relay: the whole node end to end |
| `tests/server/config/data-dir.test.ts` | The default data directory and the one-time move of the earlier name's |
| `tests/server/config/env.test.ts` | The `USWARM_` variables and the deprecated spelling read for one release |
| `tests/server/cli/banner.test.ts` | The banner's art, layout and colour |
| `tests/server/cli/cli-commands.test.ts` | `help`, `version`, usage errors and the small commands |
| `tests/server/cli/commands/config-command.test.ts` | `uswarm config` against a stand-in node |
| `tests/server/cli/commands/doctor-command.test.ts` | `uswarm doctor`'s checks, advice and exit code |
| `tests/server/cli/commands/keys-command.test.ts` | `uswarm keys` list, create and revoke |
| `tests/server/cli/commands/models-command.test.ts` | `uswarm models` share, pull and delete |
| `tests/server/cli/start-options.test.ts` | How `uswarm start`'s flags and environment are read |
| `tests/server/cli/terminal-style.test.ts` | Colour only on a terminal, columns aligned by visible width |
| `tests/server/cluster/cluster-tunnel.test.ts` | The cluster tunnel's challenge over real sockets |
| `tests/server/cluster/cluster.test.ts` | Lending memory between the owner's machines, with real nodes and `llama-server` |
| `tests/server/core/logger.test.ts` | Log levels, text and JSON lines, one logger per node |
| `tests/server/core/request-id.test.ts` | A request's id: the client's own if sane, else a new one |
| `tests/server/core/uswarm-error.test.ts` | Every error class extends `UswarmError` with a status and a listed code |
| `tests/server/economy/accounting.test.ts` | Accounting on a real ledger, receipt store and settings file |
| `tests/server/economy/receipt-gossip.test.ts` | Receipt gossip between real stores over signed sessions |
| `tests/server/economy/receipt-store.test.ts` | The receipt store: once per receipt, restarts, floods, nothing unverified |
| `tests/server/economy/spot-checks.test.ts` | Spot checks on real nodes, and an impostor caught |
| `tests/server/engines/engine-paths.test.ts` | Mapping engine paths to this machine with real folders and links |
| `tests/server/engines/engine-kind.test.ts` | Telling engines apart by what they say of themselves, and the sampling table |
| `tests/server/engines/engine.test.ts` | What a model shows it can do when asked, reasoning included |
| `tests/server/engines/loaded.test.ts` | Whether a model is loaded, as real engines report it, and how askers use it |
| `tests/server/engines/managed-engine.test.ts` | How the built-in llama-server is started: its context window and GPU layers settings |
| `tests/server/engines/managed-privacy.test.ts` | The managed engine's release choice and install, and relay-only mode |
| `tests/server/engines/radiance.test.ts` | A radiance model served from a `.rad` container, end to end |
| `tests/server/engines/starter.test.ts` | The starter where no Ollama answers |
| `tests/server/facade/node-events.test.ts` | Download progress and finished events from the downloads list |
| `tests/server/facade/services/model-library-service.test.ts` | A model's card, showing its folder, the Hugging Face token kept unseen, the models disk, and pausing and resuming a download on a real node |
| `tests/server/facade/trust-scope.test.ts` | Server-enforced per-request trust scope across local engines, GPU pools, and peer failover |
| `tests/server/http/routes/activity-routes.test.ts` | The requests log after one real peer request, on both sides, with its tokens and cost |
| `tests/server/http/routes/clusters-routes.test.ts` | GET /api/pipeline/log holds a pool run's lines exactly, and the page's export is the same text |
| `tests/server/http/routes/logs-routes.test.ts` | GET /api/logs: levels, limits, refusals, no secret in any line, and none on the keyed listener |
| `tests/server/http/routes/settings-routes.test.ts` | PUT /api/settings never grants trust or names a program: own_machines only shortens, pipeline_python only takes a picked program |
| `tests/server/http/api-contract.test.ts` | A real node's answers fit the statuses and schemas of the OpenAPI spec |
| `tests/server/http/remote-control.test.ts` | End-to-end paired-device remote control (`RC01` stream, SSE streaming, security gates) |
| `tests/server/http/api-keys.test.ts` | How API keys are kept, checked, limited and counted |
| `tests/server/http/api.test.ts` | The API through OpenAI's and Anthropic's SDKs, locally and through a peer, with ledgers and receipts checked |
| `tests/server/http/control-access.test.ts` | The control token and who the control listener lets in |
| `tests/server/http/http-errors.test.ts` | How errors are worded in each API's shape |
| `tests/server/http/keyed-api.test.ts` | The keyed listener through both SDKs |
| `tests/server/http/node-metrics.test.ts` | The Prometheus text `/metrics` answers |
| `tests/server/models/gguf-header.test.ts` | The GGUF reader against real and damaged files |
| `tests/server/models/hf-download.test.ts` | Hugging Face downloads: the token sent to the hub only, and a paused file gone on from by a Range request |
| `tests/server/models/hf-hub.test.ts` | License lookups against replayed Hugging Face answers |
| `tests/server/models/licenses.test.ts` | What a license allows, and the owner's overrides |
| `tests/server/models/local-models.test.ts` | The scan for local snapshots and GGUF files |
| `tests/server/models/model-facts.test.ts` | Facts and fingerprints from real files, engines and the Hugging Face cache |
| `tests/server/models/rad-header.test.ts` | The `.rad` reader against real, damaged and hostile containers |
| `tests/server/models/thinking-signs.test.ts` | Reasoning read from real chat templates, a real llama-server and Ollama's capabilities |
| `tests/server/network/groups.test.ts` | Private groups, alone and between real nodes |
| `tests/server/network/network-memory.test.ts` | What a node remembers of peers and demand, bounded and saved |
| `tests/server/network/dht.test.ts` | A node whose identity-derived DHT port cannot be bound takes another one |
| `tests/server/network/network-catalog.test.ts` | What a network model says of reasoning and sampling across its providers |
| `tests/server/network/peer-network.test.ts` | Peers blocked by hand, added by address, and seen before, between real nodes |
| `tests/server/network/routes.test.ts` | Routes between real nodes: sorts, named peers, price limits, fallback models |
| `tests/server/network/sharing-gate.test.ts` | The idle and power rules for serving peers |
| `tests/server/network/swarm.test.ts` | Connections over real QUIC endpoints, a local relay and a private DHT |
| `tests/server/network/wanted-list.test.ts` | The wanted list, alone and between real nodes |
| `tests/server/pipeline/pipeline.test.ts` | Layer splits, the wire format, and pipelines across paired nodes with the stand-in worker |
| `tests/server/pipeline/pipeline-wire.test.ts` | Pipeline frames round-trip, and a peer's oversized or malformed frame is refused from its header |
| `tests/server/pipeline/pipeline-shards.test.ts` | Shard downloads are held to the hub's digests, never fetch an unsafe name from the index, never promote a cut-short file, and refuse a bad repository id |
| `tests/server/pipeline/cluster/layer-plan.test.ts` | How a pooled reply's earnings split among the machines that ran its layers, in exact basis points |
| `tests/server/pipeline/cluster/coop-access.test.ts` | Co-op chat with a pooled model is answered only for contributors of a running pool, within a pooled reply's bounds |
| `tests/server/pipeline/cluster/privacy-shield.test.ts` | Decoy padding hides a prompt's exact length, keeps its real tokens first and never pads with an end token |
| `tests/server/safety/moderation.test.ts` | The content check, alone and with real engines |
| `tests/server/system/find-binary.test.ts` | Finding installed programs |
| `tests/server/system/is-loopback-address.test.ts` | What counts as this machine's address, and what must not |
| `tests/server/system/pick-native-path.test.ts` | The native picker, its API route and the page's folder buttons |
| `tests/server/system/release-download.test.ts` | Release downloads: allowed hosts, size limits, SHA-256 checks |
| `tests/server/transfer/peer/download-verification.test.ts` | A downloaded model's checks against a hostile seeder's manifest: bad headers, wrong bytes or sizes, files outside the folder |
| `tests/server/transfer/peer/transfer-server.test.ts` | The seeder sent what a hostile peer would send: unshared models, unsafe names, pieces out of range, unknown operations, too many uploads |
| `tests/server/transfer/model-transfers.test.ts` | Peer model downloads: single and multi-peer, verification, access control |

### tests/desktop, regressions, fuzz and packaging

| File | What it is |
|---|---|
| `tests/desktop/chat-features.test.ts` | Chat's branches on edit, sampling options sent as set, search and pins, system prompt presets, and Markdown export, in the page |
| `tests/desktop/chat-routing.test.ts` | Checks chat destination consent and request routing in a browser |
| `tests/desktop/conversations.test.ts` | Exercises chat persistence across tabs and recovery from storage failures |
| `tests/desktop/desktop.test.ts` | Drives the real desktop app with Playwright: Electron, the node inside, the page and a real engine |
| `tests/desktop/environment.test.ts` | The app's icons exist at the right sizes and are packaged |
| `tests/desktop/system/event-notices.test.ts` | Desktop notifications' coalescing and rate limit, and the tray's activity line |
| `tests/desktop/lifecycle/process-setup.test.ts` | The desktop app's move of the earlier name's data folder, with a stand-in for Electron's `app` |
| `tests/desktop/tray.test.ts` | The tray's Open Chat, Open Settings and Copy peer ID, and node-event notifications only when they are on |
| `tests/desktop/updates.test.ts` | The macOS updater's version comparison, URL checks and feed parsing |
| `tests/regressions/activity-flow.test.ts` | The Activity view's peer and model filters give exactly those rows' totals, and a row opens Peers or Library on its entry |
| `tests/regressions/audit-fixes.test.ts` | Regression tests for security and reliability audit fixes |
| `tests/regressions/get-models-details.test.ts` | Get Models' quantization guessed from file names and its time-left text during a slow download |
| `tests/regressions/get-models-flow.test.ts` | Get Models in the page against a local hub: search, open, download verified, see it in Library; a bad SHA-256 fails and leaves nothing |
| `tests/regressions/gpu-pool-flow.test.ts` | A GPU Pool of a head and a paired helper started, chatted with and stopped from the page |
| `tests/regressions/every-control.test.ts` | Every control on every view and tab fits the window, shows, is at least 24 px and has a tooltip, at a phone, a tablet and a desktop width |
| `tests/regressions/groups-flow.test.ts` | An invite's QR code decodes to exactly the invite shown, and the Online column follows a member's connection |
| `tests/regressions/library-bulk.test.ts` | Library bulk delete (exactly the chosen files), Shift and Ctrl row selection, and bulk share and price |
| `tests/regressions/peers-table.test.ts` | The Peers view in the page: a row per connected peer, its facts, the filter and leaderboard, and blocking a peer |
| `tests/regressions/qa-fixes.test.ts` | Regression tests for QA findings in the back end and the page |
| `tests/regressions/security-hardening.test.ts` | Regression tests for hardening: shard origins and paths, worker environments, relay-only mode |
| `tests/regressions/settings-flow.test.ts` | Settings search, export without secrets, import and reset through their confirms, and the Server log viewer |
| `tests/regressions/shortcuts.test.ts` | Ctrl/Cmd+digit view switching, the shortcuts list, and opening a section from the address fragment |
| `tests/regressions/table-sorting.test.ts` | Every data column of every grid sorts ascending, descending, then back to its natural order, with aria-sort and a remembered sort, on a real node with two engines, two groups and a GPU pool (headless Chromium) |
| `tests/regressions/theme-and-toolbar.test.ts` | The theme toggle says the theme the page draws on every view under both system schemes, and the toolbar keeps its controls inside its own row at every width (headless Chromium) |
| `tests/regressions/welcome-fit.test.ts` | Each welcome step fits the window, height and width, with its call to action in view, in both designs at a phone, a short laptop and a desktop size |
| `tests/fuzz/fuzz.test.ts` | Feeds everything a stranger can send seeded hostile input |
| `tests/fuzz/fuzz.ts` | The seeded generator of hostile values and mutations |
| `tests/packaging/agent-docs.test.ts` | AGENTS.md, CLAUDE.md and GEMINI.md stay in step and AGENTS.md stays true |
| `tests/packaging/api-client.test.ts` | The committed API client is exactly what the generator writes |
| `tests/packaging/api-docs.test.ts` | `docs/06-api.md`, the spec and the routes list the same routes and error codes |
| `tests/packaging/docs.test.ts` | Docs pages are numbered, indexed, footed and linked correctly |
| `tests/packaging/file-names.test.ts` | The file-naming rules for `src/` and `tests/` |
| `tests/packaging/installer-license.test.ts` | The installers' terms are the license word for word, with no money wording |
| `tests/packaging/installer.test.ts` | The installer's functions, run in `sh` on scratch directories |
| `tests/packaging/node-state.test.ts` | `NodeState` and the spec's `State` schema name the same properties |
| `tests/packaging/openapi-quality.test.ts` | Everything in the OpenAPI spec has a description |
| `tests/packaging/page-modules.test.ts` | Every module the page imports is in `STATIC_FILES` |
| `tests/packaging/page-selectors.test.ts` | Every id and class the page's code looks up exists in the page or in markup its code writes |
| `tests/packaging/page-markup.test.ts` | Every element of `index.html` closes where it should, and no view, Settings section or dialog sits inside another |
| `tests/packaging/page-icons.test.ts` | No emoji or text glyph stands in for an icon, and only `dom.ts` writes HTML |
| `tests/packaging/page-styles.test.ts` | Stylesheets are linked, layered, served, and colors stay in `tokens.css` |
| `tests/packaging/protocol-docs.test.ts` | `docs/17-protocol.md` lists every frame and message |
| `tests/packaging/repository-guide.test.ts` | This page has exactly one row for every tracked file |

### tests/docker, engines, models and fixtures

| File | What it is |
|---|---|
| `tests/docker/install/Dockerfile` | The Linux machines the installer is tested on |
| `tests/docker/install/check.ts` | Runs the real installer where it is started and checks what it leaves |
| `tests/docker/install/install.test.ts` | The installer run for real in containers and a scratch home (`npm run test:install`) |
| `tests/docker/starter/Dockerfile` | The node image with Ollama beside it, for the starter tests |
| `tests/docker/starter/in-container.ts` | Inside that image: a node starts Ollama, pulls a starter model, serves it and stops Ollama |
| `tests/docker/starter/starter.test.ts` | The starter against a real Ollama in containers (`npm run test:starter`) |
| `tests/engines/fetch-engines.ts` | Downloads the pinned llama.cpp build for this machine (`npm run test:setup`) |
| `tests/engines/llama-cpp.json` | The llama.cpp release and per-asset SHA-256 the tests run |
| `tests/models/fetch-models.ts` | Downloads and checks the real models that gated tests use |
| `tests/models/models.json` | The gated tests' models, pinned by repository, commit and SHA-256 |
| `tests/fixtures/hf-config/*.json` | Real `config.json` files of quantized and full-precision models, for the quantization readers |
| `tests/fixtures/hf-model-info/*.json` | Saved Hugging Face API answers that `hub-replay.ts` serves to the license lookup tests |
| `tests/fixtures/radiance-card/README.md` | A model card placed beside a `.rad` container in the radiance tests |
| `tests/fixtures/stories260K-be.gguf` | The fixture model in big-endian byte order, for reading GGUF files of either byte order |
| `tests/fixtures/stories260K.gguf` | The tiny model the tests serve through `llama-server` |

## .github

| File | What it is |
|---|---|
| `.github/ISSUE_TEMPLATE/bug_report.yml` | The bug report form |
| `.github/ISSUE_TEMPLATE/config.yml` | Turns off blank issues and points security reports to private reporting |
| `.github/ISSUE_TEMPLATE/feature_request.yml` | The feature request form |
| `.github/PULL_REQUEST_TEMPLATE.md` | What a pull request description says |
| `.github/actions/setup/action.yml` | Shared CI setup: Node.js, packages, the pinned llama.cpp build (`npm run test:setup`) and Electron's sandbox |
| `.github/dependabot.yml` | Weekly dependency updates, minor ones grouped and major ones alone |
| `.github/workflows/docs.yml` | Builds the API reference from `docs/openapi.yaml` on `main` and publishes it to GitHub Pages |
| `.github/workflows/live-hub.yml` | Weekly run of the one test that asks huggingface.co itself |
| `.github/workflows/release.yml` | Builds the desktop installers for every platform on a version tag, into a draft release |
| `.github/workflows/test.yml` | CI: type check, the test suite and the real-models job |

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [TypeScript version and references](23-typescript-version.md) · [Contents](README.md) · [Glossary](02-glossary.md)
