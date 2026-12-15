# Development

The commands are in the Commands table of [AGENTS.md](../AGENTS.md#commands), with the rules every change follows. This page is the overview: where things are, how the tests run, what CI does and how a release is made.

## Project structure

The [repository guide](25-repository-guide.md) describes every file, folder by folder; the tree below is the overview.

```text
src/                  # All TypeScript, no build step (Node and Electron strip types)
  server/             # The node
    app.ts  cli.ts    #   wiring (startApp) and the uswarm command's entry point
    cli/              #   the uswarm commands, the banner, the client of a running node
    config/           #   settings store, OS-keychain secrets
    core/             #   UswarmError, error codes, the logger, request ids
    facade/           #   NodeFacade, what the HTTP layer calls, with its services and typed events
    http/             #   guards, routes/ (one file per API tag), OpenAI and Anthropic APIs, API keys, page files
    engines/          #   engine registry and detection, managed llama-server, Ollama starter
    models/           #   what a model is: GGUF and .rad headers, Hugging Face, licenses
    network/          #   iroh QUIC swarm, discovery (Nostr, DHT), peer network, groups
    economy/          #   ledger, accounting, receipts, spot checks
    payments/         #   wallet, x402 provider and buyer, payment journal, chain checks, denylist
    safety/           #   content check
    transfer/         #   model downloads from peers, BitTorrent and the magnet index
    cluster/          #   Clusters: llama.cpp RPC across your own machines
    pipeline/         #   the GPU Pool: one model split by layers across machines
    system/           #   child programs, file picker, loopback check, release downloads
  shared/             # Pure logic the node and the page share: protocol/, economy/, models/, ui/
  page/               # The page: index.html, lib/, node-api/, store/, components/, views/, styles/,
                      # icons/, images/ (see src/page/README.md)
  desktop/            # Electron shell: lifecycle/, window/, system/, menus/, updates/
workers/pipeline/     # Python stage workers of the GPU Pool and their direct tensor transport
scripts/              # install.sh (headless installer), make-tray-icons.ts, generate-api-client.ts
build/                # App and tray icons, installer terms and entitlements
docs/                 # These pages, numbered in reading order, and openapi.yaml
skills/uswarm/        # The agent skill for using a running node
tests/                # Laid out like src/: shared/, server/<domain>/, desktop/, regressions/, fuzz/,
                      # packaging/; support/ (helpers, test engines, relay), engines/ (the pinned
                      # llama.cpp build), models/ (pinned real models), fixtures/, docker/
Dockerfile, docker-compose.yml   # Container image and launcher
```

**Generated code:** `src/shared/protocol/api-client.ts` is written from `docs/openapi.yaml` by `npm run api:client` and committed; `tests/packaging/api-client.test.ts` fails while it differs from the generator's output. `npm run docs:api` builds the API reference page (`docs/api-reference.html`, not committed).

---

## Running tests

```bash
npm run test:setup     # once: download the pinned llama.cpp build the tests run, into .test-engines/
npm run test:doctor    # which optional pieces this machine has, and which tests skip without each
npm test               # the whole suite
npm run test:coverage  # the same, with coverage in coverage/lcov.info
npm run test:install   # the installer, in Linux containers and a scratch macOS home (Docker, network)
npm run test:starter   # the Ollama starter, in containers (Docker, network)
node --test tests/server/http/api-contract.test.ts   # one file
```

- **The engine:** `npm run test:setup` downloads the llama.cpp build pinned in `tests/engines/llama-cpp.json` (a CPU build for this machine, checked against its SHA-256), and `tests/support/test-engines.ts` puts it first on `PATH` for every test, with `llama-server`, `llama-gguf-split` and `llama-quantize`. Without it, the tests use whatever `llama-server` is on `PATH`. To move to a newer build, change the tag and every asset's digest in that file; CI reads the same file.
- **No public servers:** tests run a local Nostr relay, a private DHT, iroh with its relays off and an in-process Hardhat chain with a test token (`tests/fixtures/UsdcLikeToken.sol`), and replay saved Hugging Face answers. No test needs funds or reaches a public server.
- **Apple Silicon:** the MLX tests run `mlx_lm.server` through `uvx` as an engine (`mlx-community/SmolLM-135M-Instruct-4bit`, and `mlx-community/Qwen3-0.6B-4bit` for thinking), downloaded on first run.
- **The packaged app:** build it with `npm run dist -- --dir`, then `SIDECAR_BUILT_APP=<built executable> npm test` also runs the desktop test against it.

### Optional pieces and skipped tests

`npm test` passes on any machine with Node.js and `npm ci`: a test that needs a piece the machine
lacks is skipped with the reason (`needs llama-server (run npm run test:setup; see docs/21-development.md)`),
never failed, so a failure is always yours. `tests/support/requirements.ts` checks each piece once
per test process, and `npm run test:doctor` prints what is here, what is missing and which files
skip tests for it. Where a piece is present, its tests run as they always did.

| Piece | Without it | To get it |
|---|---|---|
| `llama-server` | Tests of llama-server's own behaviour (routers, relative paths, `/metrics` against real tokens, what it counts itself) are skipped. Tests that only need an engine serving the fixture run against `tests/support/engines/gguf-engine.ts`, a real HTTP server that serves the file as llama-server presents it (`/props`, `/v1/models`, `/metrics`, streamed replies with usage, embeddings with `--embedding`) without running it. | `npm run test:setup`, or llama.cpp on `PATH` |
| `llama-gguf-split`, `llama-quantize`, `llama-gguf` | Tests of split, quantized and mixture-of-experts files are skipped. | Same as `llama-server` |
| Python 3 with numpy | The pipeline's Python transport test is skipped. | python.org or a package manager, then `python3 -m pip install numpy` |
| Hardhat's EDR native module | The payment suites on a local chain are skipped. | `npm ci` on a platform `@nomicfoundation/edr` has a build for |
| `better-sqlite3` built for this Node.js | Nothing is skipped: the tests' Nostr relay keeps its events in `tests/support/memory-event-repository.ts` instead, the same relay over the same NIP-01 WebSocket protocol. | `npm ci` on a Node.js it has a prebuilt binary for |
| Playwright's Chromium | Tests that open the page in a headless browser are skipped. | `npx playwright install chromium` |
| Symbolic links | Tests of links out of a folder and of the Hugging Face cache's links are skipped. | On Windows, Developer Mode or an administrator |
| A POSIX system | Tests of file modes, of a node process stopped gracefully, of scripts run as programs, and the cluster tests are skipped on Windows. | macOS or Linux |

Real models and services stay opt-in through their variables, below.

### Real-model tests

Tests that need more than the fixture model skip unless their variable names a model: `SIDECAR_TOOL_MODEL`, `SIDECAR_THINKING_MODEL`, `SIDECAR_VISION_MODEL` with `SIDECAR_VISION_MMPROJ`, `SIDECAR_SAFETY_MODEL` and `SIDECAR_IMPOSTOR_MODEL`. Each model is pinned by repository, commit and SHA-256 in `tests/models/models.json`; one command downloads them all (about 2.5 GB) and prints the variables:

```bash
env $(node tests/models/fetch-models.ts ~/sidecar-test-models) npm test
```

`SIDECAR_OLLAMA_DOCKER=1` also runs the tests that need Ollama in Docker, and `SIDECAR_LIVE_HUB=1` the one test that asks huggingface.co itself.

---

## Continuous integration

| Workflow | Runs on | Jobs |
|---|---|---|
| [`test.yml`](../.github/workflows/test.yml) | every push to `main` and every pull request, Ubuntu 24.04 | `typecheck`: `npm run typecheck` (0 errors) and `npm run docs:api:lint`. `test`: `npm run test:coverage` under Xvfb, then an AppImage is built and started. `real-models`: the files that hold real-model tests (listed in the workflow), with the pinned models cached and `SIDECAR_OLLAMA_DOCKER=1`. |
| [`live-hub.yml`](../.github/workflows/live-hub.yml) | weekly, and on demand | the `SIDECAR_LIVE_HUB=1` test against huggingface.co |
| [`docs.yml`](../.github/workflows/docs.yml) | a push to `main` that changes `docs/openapi.yaml`, `package.json` or the workflow, and on demand | lints the spec, builds the API reference and publishes it with the spec to [GitHub Pages](https://bradagi.github.io/uswarm/). The owner must once set **Settings → Pages → Source** to **GitHub Actions**; until then the deploy job fails and nothing else depends on it. |
| [`release.yml`](../.github/workflows/release.yml) | a `v*` tag | every desktop installer, each platform on its own runner, into a draft release (below) |

The `test` and `real-models` jobs set up through `.github/actions/setup`, which runs `npm run test:setup`.

---

## Releases and installers

electron-builder makes every installer from `build` in `package.json`. Each installer that shows terms shows `build/installer/license.txt`: the MIT `LICENSE` word for word, then the terms of use (`tests/packaging/installer-license.test.ts` keeps the two together).

| Platform | Targets | What the installer does |
|---|---|---|
| Windows x64, arm64 | `nsis`, `zip` | The terms; then for you alone (no administrator) or for everyone on the computer (with an administrator's approval); the folder; desktop and Start Menu shortcuts named µSwarm. The uninstaller says the data folder is kept. The `.zip` is the unpacked app. |
| macOS arm64 | `dmg`, `pkg`, `zip` | The `.dmg` shows the terms, then the drag-to-Applications window. The `.pkg` shows them and installs into `/Applications` after an administrator's password. The `.zip` is what the updater reads. |
| Linux x64, arm64 | `AppImage`, `deb`, `rpm`, `tar.gz` | The `.deb` and `.rpm` install into `/opt/uSwarm` with a menu entry, the `uswarm://` and `magnet:` handlers and the `uswarm-desktop` command, so it never shadows a headless node's `uswarm`. The AppImage updates itself. |

Every file's name carries its platform and architecture (`artifactName`). Windows x64 and arm64 both write `latest.yml`; only the x64 one is published, so an arm64 install is updated by hand.

**Build locally:** `npm run dist` builds the current platform's targets into `dist/` and never publishes; `npm run dist -- --dir` builds only the unpacked app. The `.rpm` needs `rpmbuild` (`sudo apt-get install rpm` on Debian and Ubuntu). macOS targets build only on a Mac, and only for arm64.

**Release:** set `version` in `package.json`, add the release to `CHANGELOG.md`, and push the tag `v<version>`. The workflow refuses a tag that does not match `package.json`, builds each platform on its own runner (the iroh native module installs only for the machine npm runs on), and creates a draft release with every installer, `.blockmap`, `latest*.yml` and `SHA256SUMS.txt`. Check the draft, then publish it by hand.

**Signing (optional):** the secrets belong to the `release` environment (Settings → Environments → `release`, with required reviewers), so only an approved release build reads them. Without them the builds are unsigned and the Mac app is ad-hoc signed, which Apple Silicon needs to run it at all; the SmartScreen and Gatekeeper steps in [Getting Started](03-install.md#desktop-app-recommended) then apply.

| Secret | Used for |
|---|---|
| `WIN_CSC_LINK`, `WIN_CSC_KEY_PASSWORD` | Signing the Windows app, installer and uninstaller: a code-signing certificate as a base64 `.pfx` (or an `https` URL to one) and its password |
| `MAC_CSC_LINK`, `MAC_CSC_KEY_PASSWORD` | Signing the Mac app and `.pkg`: a *Developer ID Application* certificate (and *Developer ID Installer* for the `.pkg`) as a base64 `.p12`, and its password |
| `APPLE_ID`, `APPLE_APP_SPECIFIC_PASSWORD`, `APPLE_TEAM_ID` | Notarizing the signed Mac app; used only with `MAC_CSC_LINK` |

With `MAC_CSC_LINK` set, the workflow signs with the certificate instead of ad hoc, and notarizes when the three Apple secrets are there too. AGENTS.md says why the hardened runtime and its entitlement must stay.

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [Frequently Asked Questions](20-faq.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [Architecture and patterns](22-architecture.md) →
