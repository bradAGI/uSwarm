# Development

## Project Structure

```text
index.html          # Single-file UI rendered directly by Electron or browser (no build step)
server/             # Node core: engines, iroh QUIC swarm, pipeline coordinator, ledger, wallet, HTTP API
lib/                # Shared pure logic: wire protocol, identity, pricing, credits, peer ranking, markdown
workers/pipeline/   # Python MLX & PyTorch stage workers + pinned TLS 1.3 direct tensor transport
desktop/            # Electron shell: main process, window, menu bar / tray, auto-updater
scripts/install.sh  # Headless Linux/macOS server installer & systemd/launchd setup
tests/              # Unit, integration, Hardhat EVM payment, pipeline GPU, and Electron E2E tests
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
- **Built desktop smoke test:** Build with `npm run dist -- --dir` and pass `SIDECAR_BUILT_APP=dist/mac-arm64/Sidecar.app/Contents/MacOS/Sidecar npm test`.

### Real-Model Tests

Tests requiring larger capabilities (`SIDECAR_TOOL_MODEL`, `SIDECAR_THINKING_MODEL`, `SIDECAR_VISION_MODEL`, `SIDECAR_VISION_MMPROJ`, `SIDECAR_SAFETY_MODEL`, `SIDECAR_IMPOSTOR_MODEL`) skip automatically unless set. Fetch all pinned SHA-256 fixtures from `tests/models.json` (~2.5 GB) in one command:

```bash
env $(node tests/fetch-models.js ~/sidecar-test-models) npm test
```

---

## Continuous Integration

- **[`.github/workflows/test.yml`](../.github/workflows/test.yml)** runs on every push to `main` and PR on Ubuntu 24.04:
  - `test`: `npm run test:coverage` under Xvfb + AppImage build & startup smoke test.
  - `real-models`: runs the real-model suite against cached `tests/models.json` weights.
- **[`.github/workflows/live-hub.yml`](../.github/workflows/live-hub.yml)** runs `SIDECAR_LIVE_HUB=1` checks against `huggingface.co` weekly and on demand.
- **[`.github/workflows/release.yml`](../.github/workflows/release.yml)** builds unsigned installers for `macos-arm64`, `windows-x64`, `windows-arm64`, `linux-x64`, and `linux-arm64` + `SHA256SUMS.txt` into a draft release on `v*` tags.
