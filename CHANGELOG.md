# Changelog

All notable changes to µSwarm are recorded here.

The format follows [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Wire-protocol versions (`sidecar_v9`) and receipt versions change on their own schedule and are noted where they change.

## [Unreleased]

### Upgrading
- Review **Public pending** in Library. Older versions could save a private Swarms selection as a public request for a model with unclear terms. Choose **Swarms** again or **Off** to clear it.
- **Node.js 22.18 or newer** is required (was 22): the code is TypeScript, run by stripping types with no build step. `scripts/install.sh` checks the minor version.
- **The headless installer installs as `uswarm`.** Run the new installer as you ran the old one: it installs the `uswarm` command, `uswarm.service` (or the launchd agent `app.uswarm.node`), `/opt/uswarm` or `~/.local/share/uswarm` and `/etc/uswarm/uswarm.env` or `~/.config/uswarm/uswarm.env`, then stops `sidecar`, moves its options file unchanged and removes the old files through their manifest. `sidecar` stays as a command that runs `uswarm`, and `--uninstall` removes both ([Moving an install from the name sidecar](docs/12-server.md#moving-an-install-from-the-name-sidecar)).
- **The data directory keeps its name** (`/var/lib/sidecar`, `~/.sidecar`, and the `sidecar` account of a machine-wide install), since it holds the identity and the credit ledger.
- **Environment variables keep their `SIDECAR_` names.** The installer's launcher also reads each one spelled `USWARM_`, which wins where both are set.
- **The desktop app keeps an existing `sidecar` data folder** unless the new folder already holds an identity, so no identity, ledger or chat is lost; a profile given with `--user-data-dir` always wins.
- **Errors of `/api/*` are Problem Details** (`application/problem+json`, RFC 9457) with a stable `code`. The OpenAI-style `error` object is still in the body, with the same message, so existing clients keep working; `/v1/*` and the keyed listener are unchanged ([Errors](docs/06-api.md#errors)).
- **`startApp()` resolves to `{ facade, url, close }`.** `sidecar` is a deprecated alias of `facade`.
- **From source, the entry point is `src/server/cli.ts`** (was `server/node.js`); `npm start` runs it.
- **USDC / x402 payments and the built-in wallet have been removed** (archived on git branch `archive/x402-payments`). µSwarm launches 100% credit-only: credits are non-monetary swarm ratio units with no cash value and cannot be bought, transferred, or cashed out. Existing `settings.json` payment keys are automatically dropped on startup with one warning log line. Any existing `wallet.json` file in your data directory is **never deleted** by µSwarm so you retain full self-custody recovery access to your key if you ever created one.

### Added
- **Studio, a second design for the page**, chosen in Settings → General → Design and applied at once: an icon rail with µSwarm's logo, the theme and Settings, and beside it the view's panel of sections and system card, which folds away from its chevron (open from 1280 px unless you choose; folded, its sections show as chips above the list), a section list holding each view's own filters, sections or conversations, a 58 px header line, roomy 48 px rows with the selected row marked by a blue edge, a right-hand inspector (resizable and collapsible) with the selected model's facts and its Chat action, and a system card in place of the status bar; the Activity view draws its days as a bar chart. From 600 to 1023 px the details go back under the list, and below 600 px it is Classic's phone layout. It uses the Geist fonts, bundled under the SIL Open Font License; nothing is fetched from the web. Classic stays the default and looks as before. The choice is kept per browser or desktop window, never sent to the node ([Settings](docs/16-settings.md)).
- **MoE expert RAM offloading (`pipeline_ram_offload`, default `true`)** in GPU Pool PyTorch stages: keeps hot MoE experts in a GPU VRAM-LRU cache and streams cold experts from host system RAM over PCIe via a shared pinned staging buffer, allowing 185B–350B MoE models to run on 24–64 GB GPUs without OOMing while adding zero overhead when a model fits in VRAM.
- **`npm test` passes on any machine, and `npm run test:doctor` says what it skips.** A test that needs a piece the machine lacks (llama.cpp's programs, Python with numpy, Playwright's Chromium, symbolic links, a POSIX system) is skipped with the reason instead of failing (`tests/support/requirements.ts`). Tests that only need an engine serving the fixture run against `tests/support/engines/gguf-engine.ts` where `llama-server` is missing, and the tests' Nostr relay keeps its events in memory where `better-sqlite3` has no build. Tests that assumed POSIX paths, `sh`, or the developer's own LM Studio folder now run on Windows too ([Development](docs/20-development.md#optional-pieces-and-skipped-tests)).
- **Desktop installers for every platform**, each showing the MIT license and terms of use first ([Getting Started](docs/03-install.md#desktop-app-recommended)):
  - Windows x64 and arm64: an assisted installer, for you alone or (with an administrator) for everyone, with a choice of folder and µSwarm shortcuts; and a portable `.zip`. Uninstalling keeps your data folder.
  - macOS (Apple Silicon): a `.dmg` and a `.pkg`.
  - Linux x64 and arm64: `.deb`, `.rpm` and `.tar.gz` beside the AppImage, with a menu entry, the `uswarm://` and `magnet:` link handlers and the `uswarm-desktop` command.
  - Builds are signed, and Mac builds notarized, when the repository holds the signing secrets; otherwise Getting Started says how to get past the SmartScreen and Gatekeeper warnings.
- **Commands for the `uswarm` CLI** ([docs/05-cli.md](docs/05-cli.md)): `start`, `status`, `models` (`share`, `unshare`, `pull`, `delete`), `chat`, `config` (`list`, `get`, `set`), `keys` (`list`, `create`, `revoke`), `doctor`, `version` and `help`. They reach a running node over its HTTP API (`--url`, `--json`, `USWARM_CONTROL_TOKEN`); secrets are read from stdin and shown masked. On a terminal `start` prints a banner and where the page and APIs are; for programs its first line is still the JSON `ready` object.
- **`GET /healthz` and `GET /readyz`** for load balancers and containers, which need no control token and name nothing private; the container image's health check calls `/healthz` ([Health checks](docs/12-server.md#health-checks)).
- **`GET /metrics`**, Prometheus text named by OpenTelemetry's conventions (requests, durations, tokens, credit in base units, peers, engines, readiness), and **named events on `/api/events`** (`peer.connected`, `engine.up`, `download.finished`, `request.served` and others) beside the state ([Metrics](docs/06-api.md#metrics)).
- **Logs with levels and JSON lines** (`--log-level`, `--log-format`, `startApp({ logger })`), all to stderr, and an `x-request-id` on every HTTP answer that errors and log lines name ([Logs](docs/12-server.md#logs)).
- **A typed client for the HTTP API**, `src/shared/protocol/api-client.ts`, generated from `docs/openapi.yaml` (`npm run api:client`), and the node's state typed once as `NodeState`; the CLI and the page call the node through it ([Typed client](docs/06-api.md#typed-client)).
- **Documentation:** numbered pages in reading order with a glossary ([docs/02-glossary.md](docs/02-glossary.md)), a reference page listing every environment variable, port and versioning rule ([docs/18-reference.md](docs/18-reference.md)), a [Build on µSwarm](docs/07-build-on-uswarm.md) guide, the [peer protocol](docs/17-protocol.md), a [repository guide](docs/24-repository-guide.md), an OpenAPI spec that describes every operation and field, the API reference published on GitHub Pages, `llms.txt` for AI tools, and `AGENTS.md`, the one guide for coding agents. Tests keep the docs, the spec and the server in step.
- **`npm run test:setup`** downloads the llama.cpp build the tests run, pinned by release and SHA-256, so the tests need no `llama-server` installed; CI uses the same pin ([Running tests](docs/20-development.md#running-tests)).
- The page serves `robots.txt` (disallow all), a web app manifest and its icons.

### Changed
- **Studio's view panel can be resized** by dragging its right edge (or with the arrow keys, Home and End once it has focus; a double click goes back to the default), between 184 and 360 px, and keeps that width in this browser. Dragged well under its narrowest it folds. Everything in it fits at every width: long words wrap or end with "…", and a conversation shows its rename and delete buttons only when hovered, focused or open. Each rail icon's tooltip names its view first, then says what it holds.
- **Switching between light and dark cross-fades**, in Classic and Studio: the old look fades out as the new one fades in, whether you pick a theme or the device switches while the theme is System. Under reduced motion, or in a browser without view transitions, it switches at once.
- **The welcome screen fits every window**, in both designs: each of its four steps is one screen tall and wide from a 360x640 phone to a 2560x1440 desktop, its art shrinking first and giving way on short windows, its type and spacing scaling with the window, five settings in two columns on wide screens. Steps cross-fade with a short slide, the screen fades in and out, and the terms open in place without pushing the call to action away; none of it moves when the system asks for less motion. On the smallest phones the last step scrolls inside, its call to action held in view.
- **User-facing "credits" copy renamed to Swarm Points** across the page, CLI output, installer terms, and docs (with **Swarm ratio** for `shared ÷ used`), while keeping internal API/settings/wire identifiers (`credits`, `newcomer_credit`, `credit_to_spend`, etc.) unchanged for compatibility.
- **Downloads and update checks name the app as `uSwarm/<version>`**, and messages and the managed engine's label ("µSwarm managed") say µSwarm.
- **Clarified GPU Pool privacy labels and operator guidance:** Standard / Enhanced / Maximum modes plainly state that helpers receive intermediate hidden-state activations rather than raw text (best-effort heuristic defense, not cryptographic encryption), while All Cloud sends full prompts to remote GPUs; `docs/13-operators.md` adds a plain-English note on serving strangers and text-only content moderation.
- **Every table in the page sorts by any data column**, uTorrent-style: a press on a header sorts ascending, again descending, a third time back to the table's own order, numbers by value, text naturally and statuses by meaning, with the empty last; each table remembers its sort and column widths, and filters and sorts combine. Friends & Devices, the GPU Pool's tables (the GPUs & layers list is now a table), Activity, Downloads, Files, Providers, Engines, Wanted, members, spot checks and exchanges sort as the Library and Peers lists did. In a phone-sized window, where a list's headers make way for cards, a **Sort by** select and a direction button above it sort by the same columns, sharing the header's sort ([page components](src/page/README.md)).
- **The page's design pass** (a classic desktop client, with a few chat and settings touches):
  - **Settings is a section list with cards.** General, Engines, Sharing & seeding, Privacy, Limits & rates, Discovery and API are listed on the left; each section is cards of rows with the name and a line of description on the left and the switch, field or button on the right. Under 1,024 pixels the sections sit above the cards. On/off settings are switches; number fields share one width with their unit beside them.
  - **Chat:** the model picker is a chip in the message box, beside **Options** and the route; the model list opens upward and works from the keyboard; Escape closes Options. **Clear chat** asks before deleting a conversation's messages. Your own messages are readable in the dark theme, and the conversation column widens on large screens.
  - **Every control has a tooltip** that says what it does, shown when the pointer rests on it or the keyboard reaches it, hidden by Escape, and kept inside the window at any size, in place of the browser's own titles. Labels are in sentence case, and small buttons (message actions, share choices, filters) are at least 24 pixels tall.
  - **The window says when the node is gone**: a strip across the top, and the views and node actions dimmed and out of reach until it is back.
  - **One set of line icons** replaces the emoji and text glyphs on buttons, menus and chips. The view shown in the sidebar is tinted rather than solid, so the list's selected row is the one solid accent.
  - **Every size fits.** Under 768 pixels the sidebar is a drawer behind a menu button; under 1,024 the toolbar shows icons with tooltips and the conversations open from a **Chats** button; on a phone, lists show each row on two lines, the network filters fold behind one **Filters** button and the status bar keeps peers, sharing and your id without scrolling sideways.
  - **Get Models:** the search is in the toolbar, row actions are quiet until pointed at, a model you already have offers **Open in Library** instead of a download, and the sort select shows only where the column headers are hidden.
  - **Lists and panes:** tables lose their zebra stripes for hairlines and no longer show a stray scrollbar; tabs, segments and rows show hover; a model's General tab groups its facts into Model, Where it runs, License and Identity; the peer's model count includes models you hold too; Activity draws Swarm Points shared and used as two lines over a scaled grid.
  - **Words:** Friends & Devices speaks of the public network and private groups, as the glossary does; the welcome screen's last step lists what your node can already do (engine, peers, discovery), and its switches use the words Settings uses.
  - **Accessibility:** visible keyboard focus on every control, switches and tab panels announced as such, labelled engine fields, a heading per view, and reduced motion respected.
  - **Desktop app:** a **Help** menu on Windows and Linux with the documentation and **About µSwarm** (the version), and a window that opens in the theme's own background instead of white.
- **The page requires Trusted Types.** Its Content Security Policy now has `require-trusted-types-for 'script'; trusted-types uswarm` and `style-src 'self'`: HTML reaches the page only through one policy, and sizes computed from data are set through the CSSOM.
  - **Status bar:** the swarm ratio is the compact **Ratio X.XX×** pill, drawn with the bar's other buttons; its tooltip gives Swarm Points shared and used.
- **The page's files are served from new paths**: the shared modules under `/shared/` and images under `/images/`. Nothing on the wire, on disk or in `localStorage` changed.
- **Dependencies:** js-yaml 5, ws 8.23.2, Electron 45.7, Playwright 1.66. Packages that run install scripts are approved by name and version in `allowScripts`.
- **Internal:** the codebase is TypeScript with `npm run typecheck` at zero errors in CI; code is in `src/` in folders by domain, files are named after what they hold, the page is split into layers and its styles into layered stylesheets, the HTTP routes are split by tag, and the test suite has one file per module with real waits instead of sleeps. Nothing a client sees changed beyond what is listed here.

### Removed
- **Optional USDC / x402 payments and built-in EVM wallet** (`src/server/payments/`, `/api/wallet*`, `/api/payments*`, `payment_*` settings/flags, `payment_*` wire messages, and `@x402/*`, `viem`, `hardhat`, `solc` dependencies). Archived on branch `archive/x402-payments`. Existing local `wallet.json` files are left untouched on disk.
- The stale `skills/sidecar/` copy of the agent skill (use `skills/uswarm/`).
- Dead code, including the unused hybrid topology planner.

### Fixed
- Chat asks before sending a local first draft to a replacement peer. Clearing the chat revokes prior consent. Empty replies and errors no longer displace real turns from the prompt.
- Pending edits can recover on reopen. Chat preserves unreadable history and applies trimming only after a successful write. Exports include independent changes from other tabs.
- Bulk sharing and keyboard shortcuts preserve group-only access. Sharing controls wait for pending updates in the same window.
- Library keeps private group choices separate from public requests and reports failed group changes.
- Chat pins local requests to configured engines and asks before sending existing history to a changed off-device route or model. Canceling keeps the draft.
- Chat merges independent edits across tabs, warns when changes cannot be saved and offers JSON export before trimming history.
- **Installing `llama-server` from the app works again.** llama.cpp's "latest" release carries no binaries; the managed engine now takes the newest numbered release with a build for this machine, still checked against GitHub's SHA-256.
- **GPU Pool:** AMD ROCm GPUs are detected without `rocminfo` (from `/dev/kfd` and sysfs), several AMD or NVIDIA GPUs in one machine are counted with their VRAM, FP8 is used only on GPUs that support it (gfx94x, gfx95x, gfx12xx), and helpers no longer stay busy after a model is switched or stopped.
- **Desktop icons:** Windows shows µSwarm's name and icon in the taskbar and notifications (the app id is `io.uswarm.desktop`), the Windows tray icon is sharp at every scale, and Linux gets a high-density tray icon.
- **The desktop app launches on Windows** from a repository path with a trailing backslash.
- **The command line:** every switch can undo a saved choice (`--no-share-new-models`, `--license-lookup`, `--no-peer-images`, `--public-network`); numbers must be plain decimals (`0x10`, `1e3` and empty values are refused); an empty `SIDECAR_ENGINE_KEYS` no longer stops the node; Ctrl-C during start-up shuts down cleanly, and twice exits at once.
- **Errors:** Anthropic-style errors carry `code` and `retry_max_tokens` when credit runs out, as OpenAI-style ones did; a failure to set up the pipeline environment keeps its status instead of becoming a 500.
- **The container image includes `workers/`**, which the GPU Pool needs.
- **Large downloads no longer leak listeners** when the disk falls behind.
- **The pairing controls name the code's real format** (8 characters, `XXXX-XXXX`), not "6-digit".
- **Docs that disagreed with the code**, including 23 settings missing from the settings page and three wrong defaults, routes missing from the API page, the agent skill's routing order, and the spec's types for the disclosure version and discover sorts.
- **A node whose DHT port Windows keeps for itself starts.** A node's DHT port is derived from its identity, and one that fell in a range Windows reserves (`netsh int ipv4 show excludedportrange protocol=udp`) stopped the node with `bind EACCES`; it now takes another port, as it already did for a port in use.

### Security
- **The control API needs a token from other machines.** With `--host 0.0.0.0`, as in the container image, anyone who reached the port could claim `Host: localhost` and take the wallet's recovery key or withdraw. A request from another machine now needs the control token (`control-token` in the data directory, printed at start), as a bearer token or through `/?token=<token>`; requests from this machine work as before.
- **BitTorrent downloads are verified.** The list of expected digests was never filled, so any torrent was accepted. A download that names a repository is now checked file by file against Hugging Face's digests at the pinned commit (LFS files by SHA-256, others by git blob id), and a file that differs or that the repository does not hold stops it before anything reaches `models_dir`; a repository the hub cannot answer for is not downloaded. A pasted magnet with no repository is checked only by BitTorrent's piece hashes and reported `verified: null`.
- **One loopback check.** Three copies disagreed (one took `127.0.0.1.evil` as loopback); the control listener, the swarm, the release downloads and the desktop updater now share `isLoopbackAddress`.
- **Release downloads** of the managed `llama-server` and the pipeline's `uv` follow redirects only to GitHub's own hosts and keep a file only when it matches the release's SHA-256.
- **The RPC URL no longer leaks** in a failed withdrawal's error; it often holds the provider's key.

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
- The repository URLs point to `bradAGI/uswarm`.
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
