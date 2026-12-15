# Development

## Project Structure

```text
src/                  # All TypeScript, no build step (Node and Electron strip types)
  server/             # The node
    app.ts  cli.ts    #   wiring (startApp) and the uswarm command's entry point
    cli/              #   the uswarm commands (start, status, chat...; commands/: models, config, keys, doctor), banner, node client
    config/           #   settings store, OS-keychain secrets
    core/             #   what every domain shares: UswarmError, error codes, the logger, request ids
    facade/           #   NodeFacade, what the HTTP layer calls, and its feature services
    http/             #   HTTP server and its guards, routes/ (one file per API tag), Problem Details, OpenAI and Anthropic APIs, API keys, page files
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
  page/               # The page: index.html, app.ts, node-api/, store/, views/, styles/ (see its README.md)
  desktop/            # Electron shell: lifecycle/, window/, system/, menus/, updates/
workers/pipeline/     # Python MLX & PyTorch stage workers + pinned TLS 1.3 direct tensor transport
scripts/install.sh    # Headless Linux/macOS server installer & systemd/launchd setup
scripts/make-tray-icons.ts  # npm run icons:tray: the Windows and Linux tray icons, made from build/icon.png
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
npm test               # Full suite: unit tests, real-engine P2P tests, Hardhat payment tests, Electron E2E
npm run test:coverage  # Same with Node coverage summary + coverage/lcov.info
npm run test:install   # Real installer test inside Linux containers + scratch macOS home
npm run test:starter   # Starter flow inside containers
```

### Requirements & Local Behavior
- **Inference engine:** `llama-server` and `llama-gguf-split` on `PATH` (from `llama.cpp`).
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
- **[`.github/workflows/release.yml`](../.github/workflows/release.yml)** builds unsigned installers for `macos-arm64`, `windows-x64`, `windows-arm64`, `linux-x64`, and `linux-arm64` + `SHA256SUMS.txt` into a draft release on `v*` tags.

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [Frequently Asked Questions](19-faq.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [Architecture and patterns](21-architecture.md) →
