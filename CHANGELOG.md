# Changelog

All notable changes to µSwarm (formerly Sidecar) are recorded here.

The format follows [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Wire-protocol versions (`sidecar_v9`), receipt versions and disclosure versions change on their own schedule and are noted where they change.

## [Unreleased]

### Added
- **A repository guide** ([docs/25-repository-guide.md](docs/25-repository-guide.md)): every file in the repository, by folder, with what it is for, and where to start for common changes. `tests/packaging/repository-guide.test.ts` keeps it covering every tracked file.
- **A "Build on µSwarm" guide** ([docs/07-build-on-uswarm.md](docs/07-build-on-uswarm.md)): what you can build on a node, each with a short sample run against a real node: an app on the OpenAI or Anthropic API, a tool on the typed client, a program that embeds a node with `startApp`, a script on `uswarm ... --json`, and monitoring through `/healthz`, `/readyz`, `/metrics` and the typed events of `/api/events`; then authentication (loopback, control token, API keys), errors and limits. The pages after the API page moved up by one number (`08-network.md` to `24-typescript-version.md`), and every link to them was updated.
- **The API reference on GitHub Pages.** `.github/workflows/docs.yml` builds `npm run docs:api` from `docs/openapi.yaml` on `main` and publishes it, with the spec, at https://bradagi.github.io/uswarm/. The repository's owner must once set Settings → Pages → Source to GitHub Actions ([docs/21-development.md](docs/21-development.md#continuous-integration)).
- **A versioning policy** ([Versioning](docs/19-reference.md#versioning)): how the app (Semantic Versioning, `v*` tags, the changelog), the HTTP API (what breaks a client, how additions and deprecations are made, stable error codes), the typed client and exported API, the peer protocol (`sidecar_v9`, receipt versions), the files in the data directory and the payment disclosure each change between versions.
- **`npm run test:setup`** downloads the llama.cpp build the tests run, pinned by release and SHA-256 in `tests/engines/llama-cpp.json`, into `.test-engines/`; the tests find it without `llama-server` being installed ([docs/21-development.md](docs/21-development.md#running-tests)).
- **Desktop installers for every platform, with a terms page** ([Getting Started](docs/03-install.md#desktop-app-recommended)). Each installer first shows the MIT license and short terms of use (`build/installer/license.txt`).
  - Windows x64 and arm64: an assisted installer that installs for you alone (no administrator) or for everyone on the computer (with an administrator's approval), lets you choose the folder, adds desktop and Start Menu shortcuts named µSwarm, and says on uninstall that your data folder is kept; and a portable `.zip`.
  - macOS (Apple Silicon): the `.dmg` shows the terms before the drag-to-Applications window, and a new `.pkg` installs into `/Applications` after your password.
  - Linux x64 and arm64: `.deb`, `.rpm` and `.tar.gz` beside the AppImage. The packages install through the package manager with a menu entry, the `uswarm://` and `magnet:` link handlers, and the `uswarm-desktop` command.
  - Releases are signed, and Mac builds notarized, when the repository holds the signing secrets; otherwise they stay unsigned (ad-hoc signed on macOS), and Getting Started says how to get past the SmartScreen and Gatekeeper warnings. The release workflow's artifacts are named `uswarm-`.
- **One typed client for the HTTP API, and a typed node state** ([Typed client](docs/06-api.md#typed-client)). `src/shared/protocol/api-client.ts` (`ApiClient`) has a method for every operation of `docs/openapi.yaml`, typed with its request body, query and answer, over a small fetch wrapper; it is generated from the spec by `npm run api:client` (`scripts/generate-api-client.ts`) and committed, and a test fails while the two differ. The command line (`NodeClient`) and the page (`node-api/client.ts`) now call the node through it, with the same error messages as before, read from Problem Details or the older `error` object. The state `GET /api/state` answers and `/api/events` pushes is typed once as `NodeState` (`src/shared/protocol/node-state.ts`), which the node builds and the client returns; `NodeFacade`'s public methods take typed parameters. The spec's `State` schema now lists every property of the state (`groups`, `payments`, `pipeline` and the rest), and tests hold the type, the schema and a real node's state to the same keys.
- **Logs with levels, JSON lines and request ids.** Every line the node logs goes through one logger (`src/server/core/logger.ts`) to stderr, with its level: `uswarm start --log-level error|warn|info|debug` and `--log-format text|json`, and `startApp({ logger })` for a program that runs a node. Every HTTP answer carries `x-request-id` (the client's own when it is sane, else a new UUID), which an error's Problem Details names as `request_id` and every log line about the request carries ([docs/13-server.md](docs/13-server.md#logs)).
- **Typed events and `GET /metrics`.** `/api/events` now also sends named events for what happened (`peer.connected`, `peer.disconnected`, `engine.up`, `engine.down`, `download.progress`, `download.finished`, `request.served`), beside the state it already pushed, so a client can follow one thing without diffing the state. `GET /metrics` answers Prometheus text named by OpenTelemetry's conventions: request durations, requests, tokens and credit by role, peers, shared models, engines and readiness; credit is in base units ([docs/06-api.md](docs/06-api.md#metrics)).
- **`GET /healthz` and `GET /readyz`.** `/healthz` answers 200 whenever the process answers; `/readyz` answers 200 when the node has joined the swarm and an engine it lists answers (or it lists none, and serves through peers), else 503 with a `not_ready` problem whose `checks` say what is not. Neither needs the control token, and neither names an engine, a peer or a setting. The container image's health check calls `/healthz` instead of `/v1/models` ([docs/13-server.md](docs/13-server.md#health-checks)).
- **`docs/22-architecture.md`: the patterns the code follows and the plan that completes them.** It catalogues the patterns in use, partly in use and planned (architecture, contracts and errors, resilience, security, observability, front end, tests), each with a link. It sets out the page's target components (one per WAI-ARIA pattern) and stylesheets, a phased plan with a done condition for each phase, a site map of the page's screens, and every file under `src/` mapped to its layer, pattern and remaining change.
- **A glossary and a reference page, and numbered docs.** `docs/02-glossary.md` defines every term, each linked to the page that explains it. `docs/19-reference.md` lists where each fact is documented, every environment variable and every port, none of which were collected before. The pages in `docs/` are numbered in reading order, in seven parts (understand, get started, use it, run a node, scale, reference, contribute), from `01-how-it-works.md` with the glossary second to `24-typescript-version.md`; the index follows those parts, every page ends with links to the page before it, the contents, the glossary and the page after it, and `OPERATORS.md` is `14-operators.md`. Six pages that still called the product Sidecar now say µSwarm. `tests/packaging/docs.test.ts` checks the numbering, the index, every page's footer, and every link and heading anchor in the repository's Markdown.
- **`GEMINI.md`, and one guide for every coding agent.** `AGENTS.md` now holds all the guidance: commands, what to keep in step with each change, structure and naming, the checklist for a finished change, and the codebase notes. `CLAUDE.md` and `GEMINI.md` load it with the same import. `tests/packaging/agent-docs.test.ts` keeps the three in parity, and checks that every file AGENTS.md names exists and every command it gives is a real script.
- **Typed peer messages and a protocol reference.** Each of the 23 message types is typed as `PeerMessage<'type'>`, derived from the normalizer that checks it on arrival. Sending a message the protocol does not define, or with a field it does not have, is now a type error. `docs/18-protocol.md` lists every frame and message, and a test keeps it complete. Nothing on the wire changed.
- **The `uswarm` command has commands** ([docs/05-cli.md](docs/05-cli.md)):
  - `start` runs a node, as `uswarm` with only options still does. On a terminal it prints a uSwarm banner and where the page and the APIs are; for programs its first line is still the JSON `ready` object.
  - `status`, `models` and `chat` ask a running node, through its HTTP API, for its state, its models, or an answer streamed as it arrives (`--url` for another node, `--json` for scripts, `USWARM_CONTROL_TOKEN` for a node that asks for its token).
  - `version` and `help`, and grouped help for every command.
  - `config list | get <key> | set <key> <value>` reads and changes the node's settings one at a time; a value is read as JSON when it is JSON, a refused change names each setting at fault, and `engine_keys` and `payment_rpc_url` are set only from stdin and shown masked.
  - `models share | unshare <name>` edits `shared_models`; `models pull <org/repo> [--file] [--revision]` starts a download and follows it until it finishes or fails; `models delete <model_id>` deletes a model's files after `--yes` or a yes on a terminal.
  - `keys list | create <name> [--models] [--rpm] [--tokens-per-day] [--max-price-per-million] | revoke <id>` manages the keyed listener's API keys; a new key is printed once, alone on stdout.
  - `doctor` checks Node.js, the node's port and API, its engines, discovery, relay-only privacy, the control token and the node's version, as ok, warn or fail with advice, and exits with 1 when a check fails. It asks only the node.
  - `package.json` names the command (`bin`), and the installer's command passes these commands through to the configured port.
- **The whole codebase is TypeScript**:
  - Covers the node, the desktop app, the shared code (`src/shared/`), the page and the tests.
  - Uses TypeScript 7.0.
  - `npm run typecheck` reports zero errors, and CI runs it.
  - Still no build step: Node 22.18+ and Electron strip types, and the node serves the page's `.ts` files with their types stripped.
  - `docs/23-typescript-migration.md` and `docs/24-typescript-version.md` record how it was done.
- **The page is split into layers** a front-end framework can take over one at a time: `node-api/`, `store/` and `views/` (`src/page/README.md`).
- **The page's styles are stylesheets of their own.** The `<style>` block of `index.html` and the page's fixed inline styles moved into `src/page/styles/`: `tokens.css` (every color, light and dark, and the spacing and type scales), `base.css`, one stylesheet per component and per view, each in its CSS cascade layer (`tokens`, `base`, `components`, `views`) and served through `STATIC_FILES`. The page looks as it did, except that the GPU Pool's and Get Models' "Warm" badges are now drawn as badges. `tests/packaging/page-styles.test.ts` checks that every stylesheet is linked and served, that `index.html` carries no style of its own, and that no stylesheet but `tokens.css` writes a color.
- **Repository housekeeping:**
  - `.editorconfig`, `.gitattributes` (LF everywhere) and `.nvmrc`.
  - Issue and pull request templates, and Dependabot.
  - `CODE_OF_CONDUCT.md` and this changelog.
  - `llms.txt` for AI tools.
- **Page assets:** the node serves `robots.txt` (disallow all), a web app manifest, `favicon.ico`, `apple-touch-icon.png` and 192/512 px icons.

### Changed
- **Files named after what they hold, and the page in one folder per screen.** The page's views each have their folder, named as the sidebar and the glossary name them (`views/activity/`, `views/peers/`, `views/groups/` for Friends & Devices, `views/gpu-pool/` for the GPU Pool, `views/welcome/`, and `views/shell/` for the sidebar, status bar, dialogs and theme); `views/cluster/` keeps only the pairing of the owner's machines. The shared pieces are in `src/page/components/` and the text helpers in `src/page/lib/format.ts`; the GPU Pool's store files are `store/gpu-pool-models.ts`, `store/actions/gpu-pool.ts` and `store/actions/gpu-pool-models.ts`. Files with one export are named after it: `wire-session.ts`, `sse-events.ts`, `escape-html.ts`, `is-loopback-address.ts`, `pick-native-path.ts`, `model-id-pattern.ts`, `resolve-start-options.ts`. The page is served from the new paths; nothing on the wire, on disk or in `localStorage` changed. `tests/packaging/file-names.test.ts` holds the naming rules and `tests/packaging/page-modules.test.ts` checks that every module the page imports is served.
- **Errors of the node's own routes are RFC 9457 Problem Details.** `/api/*` (and the page's paths) answer errors as `application/problem+json` with `type` (`https://uswarm.dev/problems/<code>`), `title`, `status`, `detail`, `instance` and a stable `code`, listed in the spec's `ErrorCode`; a refused settings change also has `errors` at the top, a refused payment its `reason`. The OpenAI-style `error` object these routes answered with before is still in the body, with the same message and fields, so existing clients keep working. `/v1/*` and the keyed listener keep OpenAI's and Anthropic's shapes exactly. Every error class in the node extends one `UswarmError` (`src/server/core/uswarm-error.ts`) with a status and a code (`src/server/core/error-codes.ts`).
- **The HTTP server is split by route group.** `src/server/http/http-server.ts` keeps the guards, the route table and the error mapper; the routes are in `src/server/http/routes/`, one file per tag of the OpenAPI spec, and the page's files in `src/server/http/static-files.ts` (`STATIC_FILES`). Nothing a client sees changed.
- **The installer installs µSwarm as `uswarm`, and moves installs made under the name `sidecar`.** The command is `uswarm`, the service `uswarm.service` (system and user) or the launchd agent `app.uswarm.node`, the files `/opt/uswarm` or `~/.local/share/uswarm`, the options `/etc/uswarm/uswarm.env` or `~/.config/uswarm/uswarm.env`, the macOS log `~/Library/Logs/uswarm.log`, and a new machine-wide install's account `uswarm`. The data directory keeps its name (`/var/lib/sidecar`, `~/.sidecar`), since it holds the identity and credit. Options keep their `SIDECAR_` names; the launcher also takes them spelled `USWARM_`, which wins where both are set. Both systemd units now say "µSwarm node". **Upgrading:** run the new installer as you ran the old one. It installs the new files, stops and disables `sidecar`, moves the options file unchanged, removes the old install through its manifest, keeps the data and (machine-wide) the `sidecar` account the node runs as, leaves `sidecar` as a command that runs `uswarm` with a note on stderr, and starts `uswarm`. `--uninstall` removes both commands. See [Moving an install from the name sidecar](docs/13-server.md#moving-an-install-from-the-name-sidecar).
- **The test suite:** one test file per module (the 1,211-line shared test file is split under `tests/shared/`), waits on the real event instead of fixed sleeps (which made the torrent index and DHT tests flaky), names that say what each test proves, and a fix for Windows, where the desktop test could not launch the app because of a trailing backslash in the repository path.
- **Dependencies:** js-yaml 5 (named imports; parsed YAML is typed `unknown` and checked before use), viem 2.58.13, x402 2.34, ws 8.23.2, Electron 45.7, Playwright 1.66, and the OpenAI and Anthropic SDKs used by the tests (7.74, 1.21). Packages that run install scripts are approved by name and version in `allowScripts`; `ip-set`'s script is denied.
- **The OpenAPI spec is written for people and for agents.** Every operation, parameter, tag, schema and field is described, with units, limits, defaults, side effects and the statuses the code really returns. It also gains statuses it lacked, and seven wrong facts are corrected (limits, nullable fields, where the disclosure version is). The lint now fails on any missing description or error response. `openapi-quality.test.ts` checks schema and field descriptions, and `api-contract.test.ts` checks real answers from a node against the spec: status and body.
- **No module exports what nothing else uses.** 39 constants and functions that only their own file used are no longer exported, and `PROBE_TOKENS`, which nothing read since probes pick a random budget, is gone. Exported types stay, since they describe the parameters and results of exported functions. Exports that only tests import stay too: their own module uses them, and the tests check them.
- **Downloads and update checks name the app as `uSwarm/<version>`** instead of `Sidecar/3.1` and similar fixed strings. License lookups still send only a bare name, which says as little as possible.
- **`startApp` is typed.** It takes a `NodeShell` (`src/server/system/node-shell.ts`) instead of `any`, and resolves to a `StartedApp`: `{ facade, url, close }`. `sidecar` stays as a deprecated alias of `facade`.
- **The page talks to the node only through `node-api/client.ts`.** No view passes a route string any more.
- **Node.js 22.18 or newer is required** (was 22). Node 22.18+ and Electron 45 run TypeScript files by stripping their types, so there is still no build step. `scripts/install.sh` now checks the minor version too.
- **The code is organized in folders by domain:**
  - `server/` has `config`, `facade`, `http`, `engines`, `models`, `network`, `economy`, `payments`, `safety`, `transfer`, `cluster`, `pipeline` and `system`.
  - `src/shared/` (was `lib/`) has `protocol`, `economy`, `models` and `ui`.
  - `desktop/` has `lifecycle`, `window`, `system`, `menus` and `updates`.
- **Each file is named after what it holds**, and every error class ends in `Error`. The conventions are in `docs/23-typescript-migration.md` and `AGENTS.md`.
- **Entry points and names:**
  - The command-line entry point is `server/cli.ts` (was `server/node.js`). The installer still runs the `server/node.js` of older releases.
  - The facade class `Sidecar` is now `NodeFacade`, `startSidecar` is `startApp`, and `PirateFaceManager` is `TorrentIndex`.
  - The package is named `uswarm`.
  - The desktop app keeps using an existing `sidecar` data folder (run from source, and packaged builds whose app.asar still named the package `sidecar`) unless the new folder already holds an identity, so no identity, ledger or chat is lost.
- **Page files moved, and their URLs with them:**
  - The shared files the page loads are served under `/shared/` (for example `/shared/ui/markdown.ts`).
  - The page's images moved to `/images/`.
- **The desktop shell is split by concern.** `desktop/main.ts` is now only the composition root.
- **The server is tidied by the plan's phase B0, with nothing on the wire changed.** The payments core is four files (`payment-provider.ts`, `payment-buyer.ts`, `payment-journal.ts`, `chain.ts`); the inference request and routing are `src/shared/protocol/inference-request.ts`, beside the wire contract in `protocol.ts`; the pipeline's layer and payout maths are in `cluster/layer-plan.ts`; the scan for local models is `models/local-models.ts`, and reads the Hugging Face cache where the rest of the node does (`XDG_CACHE_HOME` included); the `Engine` client, `ClusterError`, `findBinary` and the torrent index each have their own file, and five files are renamed after what they export. Dead code is gone, including the unused hybrid topology planner.
- **Messages say µSwarm:** the managed `llama-server` is labelled "µSwarm managed", and the errors about deleting models, uninstalling the managed engine and the missing folder picker, and the description of credit sold for money, no longer say Sidecar. The payments disclosure says µSwarm too, so its version is now `2026-12-14.1` and an owner who accepted the earlier text is asked again before payments can be switched on.
- **AGENTS.md has the backend rules:** the core imports no HTTP, CLI or Electron adapter; error classes extend `UswarmError` once it exists; no bare `console` outside the logger once it exists.

### Removed
- The stale `skills/sidecar/` copy of the agent skill (use `skills/uswarm/`).

### Fixed
- **Installing llama-server from the app works again.** llama.cpp's release GitHub calls "latest" (`v1.1.1`) carries no binaries; its builds are numbered prereleases (`b13304`...). The managed engine now lists the newest releases and takes the first with a build for this machine, still checked against the SHA-256 GitHub publishes.
- **Large downloads no longer leak listeners.** A GitHub release download added an error listener each time the disk fell behind and never removed it.
- **Docs and messages that disagreed with the code:** the app is `uSwarm.app` and `uSwarm-*.AppImage` in the install and development pages; Ollama is in the engines table and the vLLM row gives the port its command uses; the CI list names the `typecheck` job, and CONTRIBUTING asks for 0 type errors as CI does; `npm run test:coverage` runs on Windows; the installer's messages, the GPU workers' docstrings and their User-Agent say µSwarm, and the workers' docstrings point at `pipeline-wire.ts`.
- **Desktop icons on every platform:**
  - Windows now knows the app by its id (`io.uswarm.desktop`), so the taskbar and notifications show µSwarm's name and icon instead of Electron's.
  - Its tray icon is an `.ico` holding 16 to 256 px, sharp at every display scale.
  - Linux gets a 2x tray icon for high-density screens, and update notifications on Windows and Linux carry the app icon.
  - The build settings name the app icon for each platform; `npm run icons:tray` remakes the tray icons from it.
- **Docs that disagreed with the code:**
  - `17-settings.md` was missing 23 of the 76 settings (seeding, `models_dir`, relay-only privacy and the GPU Pool's `pipeline_*`); it now lists every one, with where to change it.
  - `17-settings.md` gave wrong defaults for `receipt_credit_cap` (10000), `newcomer_credit_budget` (50000) and `auto_update` (off).
  - The spec typed the disclosure `version` as an integer (it is a string), left `seeders` and `leechers` out of the discover sort, and said `revision` takes any branch or tag (it takes `main` or a commit id).
  - `06-api.md` explained only about a third of the 62 routes, and its discover row left out the BitTorrent index, the `seeders` and `leechers` sorts, `dir`, `limit` and `offset`. Its new "Every route" section lists all 62, and `tests/packaging/api-docs.test.ts` fails when a route is missing from it or from the spec.
  - The source instructions said `cd sidecar`, and the release they named was v3.0.0.
  - `SKILL.md` described the wrong routing order, found vLLM as a node on port 8000, and started Claude Code without naming a model the node serves.
- **The container image includes `workers/`**, which the GPU pipeline needs.
- **The installer's default release is v3.2.0.**
- **An empty `SIDECAR_ENGINE_KEYS` no longer stops the node from starting.** It now names no keys, and the saved ones stand.
- **Every command-line switch works both ways.** `--no-share-new-models`, `--license-lookup`, `--no-peer-images` and `--public-network` undo a saved choice.
- **Numbers on the command line must be plain decimals.** `0x10`, `1e3`, `" 5"` and an empty value are refused instead of being read as numbers.
- **Ctrl-C while the node is starting** now waits for start to finish and then shuts down cleanly. Before, it skipped the shutdown. Pressing Ctrl-C twice exits at once.
- **A failure to set up the pipeline environment keeps its status** (502 and so on) instead of becoming a 500.
- **Anthropic-style errors carry `code` and `retry_max_tokens`** when credit runs out, as OpenAI-style ones already did.
- **The CLI's usage line names `src/server/cli.ts`**, and its vLLM example no longer uses the node's own port.
- The desktop app's legacy-data-folder fallback no longer overrides a profile given with `--user-data-dir`.

### Security
- **One loopback check, and a stricter one.** Three copies disagreed about which addresses are this machine's: the swarm's took any name starting with `127.` (such as `127.0.0.1.evil`) as loopback, the managed engine's knew only `127.0.0.1`. The control listener, the swarm, the release downloads and the desktop updater now ask one `isLoopbackAddress`, tested against every spelling of loopback and the look-alikes that are not.
- **One GitHub release download for the managed `llama-server` and the pipeline's `uv`,** which follows redirects only to GitHub's own hosts (no longer any `*.githubusercontent.com`, which includes files anyone can publish) and keeps a file only when it matches the SHA-256 the release publishes.
- **The control API no longer trusts a request from another machine that claims `Host: localhost`.** With `--host 0.0.0.0`, as in the container image, anyone who could reach the port could take the wallet's recovery key or withdraw. A request from another machine now needs the node's control token (`control-token` in the data directory, printed at start), as a bearer token or through `/?token=<token>`, which signs a browser in with a cookie. Requests from this machine work as before.
- **A failed withdrawal no longer shows the RPC URL**, which often holds the provider's key. The page gets viem's short message, and URLs in other errors are cut down to their host.
- **BitTorrent downloads were never checked by SHA-256.** The list of expected digests was created empty and never filled, so any torrent the magnet index pointed at was accepted, despite what the docs said.
- **A download that names a repository is now checked file by file** against Hugging Face's own digests, at the commit the index pins for that torrent:
  - files kept in LFS by their SHA-256;
  - configs and tokenizers by their git blob id.
- **What is refused:** a file that differs, or that the repository does not hold, stops the download before anything reaches `models_dir`.
- **When the hub can't be asked,** the repository is not downloaded at all.
- **A pasted magnet that names no repository** can only be checked by BitTorrent's piece hashes. Downloads now report this as `verified: null`, against `"huggingface"` for verified ones.

## [3.2.0] - 2026-12-14

### Added
- **Newcomer-friendly sharing and swarm ratio.**
- **"Public All-Cloud" pooling:** run a model with no local layers on paired or public swarm GPUs.

### Changed
- GPU and WAN pooling is about 2.2× faster.
- README benchmarks are updated for Qwen4 on 2× L4 and 2× L40S, over LAN and WAN.
- The repository root layout was cleaned up.

### Fixed
- Pooled `reasoning_content` streaming and the speed of one-token pool replies.
- Front-end and back-end QA bugs and undefined calls, with regression tests.

## [3.1.0] - 2026-12-13

### Added
- **BitTorrent model distribution:**
  - A magnet index of about 139k open-weight models.
  - Seeds and leechers scraped over BEP-15 UDP trackers and the BEP-33 Mainline DHT.
  - Hugging Face HTTP web-seeds (BEP-19).
  - Per-model seed toggles and speed caps.
  - Infinite-scroll browsing.
- **Pipeline-parallel GPU swarms** across Apple MLX, NVIDIA CUDA (including native `mlx-cuda`) and AMD ROCm, over iroh QUIC:
  - shard-only downloads
  - Head-and-Tail Shielded privacy
  - a zero-copy TLS 1.3 tensor lane
  - multi-stage KV prefix caching
  - Native MTP and EAGLE-3 speculative decoding, with tree drafting
  - fused Triton INT4/FP8 kernels
  - FP8/INT8 KV cache
  - local NCCL/JACCL tensor parallelism
  - hot failover to standby helpers
  - automatic setup of the GPU worker runtime (uv, Python 3.12, CUDA/MLX/ROCm)
- **Opt-in public swarm GPU pooling**, with automatic discovery and per-model swarm joining.
- **Engines and models:**
  - A managed `llama-server` installed in one click, with SHA-256 verification.
  - Relay-only privacy mode.
  - Native OS file and folder pickers.
  - Safe deletion of local models.
- **Desktop and page:**
  - Desktop auto-updates from GitHub Releases: unsigned-safe on macOS, `electron-updater` on Windows and Linux.
  - A redesigned desktop UI with onboarding, Swarms and GPU Pool views, and a context menu on model rows.
  - The agent skill (`skills/uswarm/SKILL.md`).
- **Model formats:** Kimi K2 block-FP8 and K2.5 INT4 checkpoint loading.

### Changed
- The project is renamed from Sidecar to µSwarm, and the repository URLs point to `bradAGI/uswarm`.
- The crypto wallet is hidden by default; usage is governed by a free swarm ratio.

### Fixed
- Windows `llama-server` detection on IPv4 and custom ports.
- Electron clipboard permission.
- Pipeline layer splits are capped by each GPU's VRAM.

### Security
- Fixes from a security audit, released with v3.1.0.

## [3.0.0] - 2026-11-19

First tagged release.

### Added
- **A node that runs no model itself.** It connects the inference engines you already run (llama-server, Ollama, MLX, vLLM, LM Studio, radiance) and joins a peer-to-peer network over iroh QUIC.
- **Discovery:** remembered peers, peer exchange, Nostr relays and the BitTorrent Mainline DHT.
- **Models identified by their exact weights** (fingerprints), with listings that gather the copies of one model.
- **OpenAI-compatible and Anthropic-compatible APIs on localhost:** chat, completions, embeddings and messages, with streaming, tools, images and reasoning. Requests are routed to local engines or peers, with OpenRouter-style routing.
- **Credit accounting:**
  - signed, countersigned receipts and receipt gossip
  - standing and a leaderboard
  - demand-based pricing
  - spot checks against impostor providers
- **Private groups.**
- **Sharing:** models are private by default and gated by license; there is a content check for strangers' requests.
- **Access and payments:** API keys for a separate keyed listener, and optional x402 USDC payments on Base.
- **Clusters:** llama.cpp RPC clusters across your own paired machines.
- **Desktop app** (Electron) with a tray.
- **Server installer** (`scripts/install.sh`) and a Docker image.

[Unreleased]: https://github.com/bradAGI/uswarm/compare/v3.2.0...HEAD
[3.2.0]: https://github.com/bradAGI/uswarm/compare/v3.1.0...v3.2.0
[3.1.0]: https://github.com/bradAGI/uswarm/compare/v3.0.0...v3.1.0
[3.0.0]: https://github.com/bradAGI/uswarm/releases/tag/v3.0.0
