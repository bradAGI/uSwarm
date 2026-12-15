# Development

## Project Structure

The [repository guide](25-repository-guide.md) describes every file in the repository, folder by folder; the tree below is the overview.

```text
src/                  # All TypeScript, no build step (Node and Electron strip types)
  server/             # The node
    app.ts  cli.ts    #   wiring (startApp) and the uswarm command's entry point
    cli/              #   the uswarm commands (start, status, chat...; commands/: models, config, keys, doctor), banner, node client (over the typed API client)
    config/           #   settings store, OS-keychain secrets
    core/             #   what every domain shares: UswarmError, error codes, the logger, request ids
    facade/           #   NodeFacade, what the HTTP layer calls, its feature services and typed events
    http/             #   HTTP server and its guards, routes/ (one file per API tag), Problem Details, health and metrics, OpenAI and Anthropic APIs, API keys, page files
    engines/          #   inference engines: registry, detection, managed llama-server, Ollama starter
    models/           #   what a model is: GGUF/.rad headers, Hugging Face, licenses
    network/          #   iroh QUIC swarm, discovery (Nostr, DHT), peer network, groups
    economy/          #   ledger, accounting, receipts, spot checks
    payments/         #   wallet, x402 provider and buyer, payment journal, chain checks, sanctions denylist
    safety/           #   content check
    transfer/         #   P2P model transfers, BitTorrent index
    cluster/          #   llama.cpp RPC clusters across your machines
    pipeline/         #   pipeline-parallel GPU swarms
    system/           #   child programs, native file picker, loopback check, release downloads, program lookup
  shared/             # Pure logic shared by the node and the page: protocol/, economy/, models/, ui/
    protocol/         #   wire contract, inference request, NodeState (node-state.ts), and api-client.ts, the typed HTTP client generated from docs/openapi.yaml
  page/               # The page: index.html, app.ts, lib/, node-api/, store/, components/, views/ (a folder per screen), styles/ (see its README.md)
  desktop/            # Electron shell: lifecycle/, window/, system/, menus/, updates/
workers/pipeline/     # Python MLX & PyTorch stage workers + pinned TLS 1.3 direct tensor transport
scripts/install.sh    # Headless Linux/macOS server installer & systemd/launchd setup
scripts/make-tray-icons.ts  # npm run icons:tray: the Windows and Linux tray icons, made from build/icon.png
scripts/generate-api-client.ts  # npm run api:client: writes src/shared/protocol/api-client.ts from docs/openapi.yaml
build/                # App icon (icon.png, 1024 px) and tray icons; see AGENTS.md
docs/                 # Pages numbered in reading order (NN-name.md), the index in README.md, openapi.yaml
skills/uswarm/        # The agent skill (SKILL.md) for using a running node
tests/                # Laid out like src/: shared/, server/<domain>/, desktop/, regressions/, fuzz/,
                      # packaging/; support/ (helpers, fake engines, relay), docker/, models/, fixtures/
Dockerfile          # Container build for headless deployments
docker-compose.yml  # One-command container launcher
```

---

## Running Tests

```bash
npm run test:setup     # Once: download the pinned llama-server the tests run (into .test-engines/)
npm test               # Full suite: unit tests, real-engine P2P tests, Hardhat payment tests, Electron E2E
npm run test:coverage  # Same with Node coverage summary + coverage/lcov.info
npm run test:install   # Real installer test inside Linux containers + scratch macOS home
npm run test:starter   # Starter flow inside containers
```

### Requirements & Local Behavior
- **Inference engine:** `npm run test:setup` downloads the llama.cpp build pinned in `tests/engines/llama-cpp.json` (a CPU build for this machine, checked against its SHA-256) into `.test-engines/`, and the tests put it first on `PATH` (`tests/support/test-engines.ts`). Without it they use a `llama-server` already on `PATH`. To move to a newer build, change the tag and every asset's digest in that file.
- **Zero external network:** Tests spin up a local Nostr relay, local DHT, and in-process Hardhat EVM chain (`tests/fixtures/UsdcLikeToken.sol`) with zero public servers or funds needed.
- **Apple Silicon:** Also exercises MLX stages via `uvx` (downloads a 135M fixture model on first run).
- **Built desktop smoke test:** Build with `npm run dist -- --dir` and pass `SIDECAR_BUILT_APP=dist/mac-arm64/uSwarm.app/Contents/MacOS/uSwarm npm test`.

### Real-Model Tests

Tests requiring larger capabilities (`SIDECAR_TOOL_MODEL`, `SIDECAR_THINKING_MODEL`, `SIDECAR_VISION_MODEL`, `SIDECAR_VISION_MMPROJ`, `SIDECAR_SAFETY_MODEL`, `SIDECAR_IMPOSTOR_MODEL`) skip automatically unless set. Fetch all pinned SHA-256 fixtures from `tests/models/models.json` (~2.5 GB) in one command:

```bash
env $(node tests/models/fetch-models.ts ~/sidecar-test-models) npm test
```

---

## Continuous Integration

- **[`.github/workflows/test.yml`](../.github/workflows/test.yml)** runs on every push to `main` and PR on Ubuntu 24.04:
  - `typecheck`: `npm run typecheck` (0 errors) and `npm run docs:api:lint`.
  - `test`: `npm run test:coverage` under Xvfb + AppImage build & startup smoke test.
  - `real-models`: runs the real-model suite against cached `tests/models/models.json` weights.
- **[`.github/workflows/live-hub.yml`](../.github/workflows/live-hub.yml)** runs `SIDECAR_LIVE_HUB=1` checks against `huggingface.co` weekly and on demand.
- **[`.github/workflows/docs.yml`](../.github/workflows/docs.yml)** runs on a push to `main` that changes `docs/openapi.yaml`, `package.json` or the workflow (and on demand): it lints the spec, builds the API reference with `npm run docs:api`, and publishes it with the spec to GitHub Pages, at [bradagi.github.io/uswarm](https://bradagi.github.io/uswarm/). GitHub publishes it only once the repository's owner has set **Settings → Pages → Source** to **GitHub Actions**, once; until then its deploy job fails, and nothing else depends on it.
- **[`.github/workflows/release.yml`](../.github/workflows/release.yml)** builds every desktop installer on `macos-arm64`, `windows-x64`, `windows-arm64`, `linux-x64` and `linux-arm64`, with `SHA256SUMS.txt`, into a draft release on `v*` tags (see below).

---

## Releases and installers

electron-builder makes every installer from `build` in `package.json`; the terms each one shows are `build/installer/license.txt` (the MIT `LICENSE`, word for word, then the terms of use; `tests/packaging/installer-license.test.ts` keeps the two from drifting). The file starts with a UTF-8 byte-order mark, which NSIS needs to read its µ.

| Platform | Targets | What the installer does |
|---|---|---|
| Windows x64, arm64 | `nsis`, `zip` | An assisted NSIS installer: the terms, then **Only for me** (per user, no administrator) or **Anyone who uses this computer** (per machine, UAC elevation; `perMachine: false` with `allowElevation: true`), the folder, a desktop and Start Menu shortcut named µSwarm, and the app started at the end. The uninstaller's first page says the data folder is kept (`build/installer/installer.nsh`; `deleteAppDataOnUninstall: false`). The installer and uninstaller carry the app icon made from `build/icon.png`. The `.zip` is the unpacked app. |
| macOS arm64 | `dmg`, `pkg`, `zip` | The DMG shows the terms when it opens, then the drag-to-Applications window. The `.pkg` shows them and installs into `/Applications` for every user, so macOS asks for an administrator's password. The `.zip` is what electron-updater reads. |
| Linux x64, arm64 | `AppImage`, `deb`, `rpm`, `tar.gz` | The `.deb` and `.rpm` install into `/opt/uSwarm` through the package manager, with a menu entry, the icon at every size, the `uswarm://` and `magnet:` handlers (`protocols`) and the `uswarm-desktop` command (`linux.executableName`, so it never shadows a headless node's `uswarm`). The AppImage is the build that updates itself. |

`artifactName` (`${productName}-${version}-${os}-${arch}.${ext}`) keeps every file's name apart between platforms and architectures; the `.deb` and `.rpm` name the architecture their own way (`amd64`, `x86_64`, `aarch64`). Windows x64 and arm64 both write `latest.yml`; the workflow publishes only the x64 one, so an arm64 install is updated by hand.

**Build locally:** `npm run dist` builds the current platform's targets into `dist/`, never published; `npm run dist -- --dir` builds only the unpacked app. The `.rpm` needs `rpmbuild` (`sudo apt-get install rpm` on Debian and Ubuntu). macOS targets build only on a Mac, and the Mac app only for arm64.

**Release:** set `version` in `package.json`, add the release to `CHANGELOG.md`, and push the tag `v<version>`. The workflow refuses a tag that does not match `package.json`, builds each platform on its own runner (the iroh native module installs only for the machine npm runs on), and creates a draft release with every installer, `.blockmap`, `latest*.yml` and `SHA256SUMS.txt`. Check the draft and publish it by hand.

**Signing (optional):** the secrets below belong to the `release` environment (Settings → Environments → `release`, with required reviewers), so only an approved release build can read them. Without them the builds are unsigned and the Mac app is ad-hoc signed (`mac.identity: "-"`), which Apple Silicon needs to run it at all; the Windows SmartScreen and macOS Gatekeeper warnings in [Getting Started](03-install.md#desktop-app-recommended) then apply.

| Secret | Used for |
|---|---|
| `WIN_CSC_LINK`, `WIN_CSC_KEY_PASSWORD` | Signing the Windows app, installer and uninstaller: a code-signing certificate as a base64 `.pfx` (or an `https` URL to one) and its password |
| `MAC_CSC_LINK`, `MAC_CSC_KEY_PASSWORD` | Signing the Mac app and `.pkg`: a *Developer ID Application* certificate (and, for the `.pkg`, *Developer ID Installer*) exported as a base64 `.p12`, and its password |
| `APPLE_ID`, `APPLE_APP_SPECIFIC_PASSWORD`, `APPLE_TEAM_ID` | Notarizing the signed Mac app with Apple; used only together with `MAC_CSC_LINK` |

With `MAC_CSC_LINK` set the workflow drops the ad-hoc identity so that electron-builder signs with the certificate, and notarizes when the three Apple secrets are there too. The Mac app is signed with the hardened runtime and `build/entitlements.mac.plist` either way: notarization requires the hardened runtime, and its `disable-library-validation` entitlement is what lets an ad-hoc signed Electron app load its own frameworks under it.

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [Frequently Asked Questions](20-faq.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [Architecture and patterns](22-architecture.md) →
