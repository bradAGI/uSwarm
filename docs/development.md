# Development

## Project structure

```
index.html          # The page: a view of the local node (no build step)
server/             # The node: engines, peer network, ledger, settings, local HTTP server
lib/                # Wire protocol, peer identity, the credit, price and peer-ranking rules, and the chat's Markdown and storage
desktop/            # Electron shell: the node, its page in a window, the tray and the updater
Dockerfile          # The node as a container
docker-compose.yml  # One-command launcher for it
scripts/install.sh  # Installer for servers: the node, its service, and their removal
tests/              # Unit tests, and end-to-end tests with real engines and the real app
```

## Development

```bash
npm test               # unit tests, nodes against real engines, and the desktop app driven end to end
npm run test:coverage  # the same with Node's coverage: a summary table, and coverage/lcov.info
npm run test:install   # the installer, run for real in Linux containers and in a scratch home on a Mac
npm run test:starter   # the first-model offer against a real Ollama in containers
```

The payment tests settle on a real EVM chain that Hardhat runs inside the test process, with a USDC-like token compiled from `tests/fixtures/UsdcLikeToken.sol`. They need no testnet, funds or network.

To run the desktop tests against a built app as well, build it with `npm run dist -- --dir` and name its executable: `SIDECAR_BUILT_APP=dist/mac-arm64/Sidecar.app/Contents/MacOS/Sidecar npm test`.

The tests need `llama-server` and `llama-gguf-split` on `PATH`, both part of llama.cpp. `SIDECAR_OLLAMA_DOCKER=1 npm test` also checks the Ollama fingerprint against a real Ollama in a throwaway Docker container, which downloads a 90 MB model. They reach no public server: nodes meet through a Nostr relay and a private DHT started on this machine, and connect without iroh relays. On Apple Silicon they also run MLX through `uvx`, which downloads a 135M-parameter model on first use.

### Tests that need a real model

Some tests need more than the tiny fixture model and are skipped unless an environment variable names a GGUF file: `SIDECAR_TOOL_MODEL` (Qwen2.5-0.5B-Instruct, tool calls), `SIDECAR_THINKING_MODEL` (Qwen3-0.6B, reasoning; also the desktop test), `SIDECAR_VISION_MODEL` and `SIDECAR_VISION_MMPROJ` (SmolVLM-256M-Instruct and its projector), `SIDECAR_SAFETY_MODEL` (Llama Guard 3 1B, the content check) and `SIDECAR_IMPOSTOR_MODEL` (SmolLM2-135M-Instruct, spot checks). `tests/models.json` pins each to a Hugging Face repository, commit and SHA-256, and `tests/fetch-models.js` downloads them (about 2.5 GB), checks every file against its hash, and prints the variables:

```bash
env $(node tests/fetch-models.js ~/sidecar-test-models) npm test
```

A file already in the directory with the right hash is not downloaded again. To change a model, change its entry in `tests/models.json`; CI caches the downloads under that file's hash.

### What CI runs

`.github/workflows/test.yml` runs on every push to `main` and every pull request, in two jobs side by side on Ubuntu 24.04 with llama.cpp's Linux build:

- `test`: `npm run test:coverage` under a virtual display, with the coverage report kept as the `coverage` artifact (no threshold fails the build), then builds the AppImage and starts it.
- `real-models`: fetches the models above (cached) and runs the test files that use them with every variable set, and with `SIDECAR_OLLAMA_DOCKER=1`.

`.github/workflows/live-hub.yml` runs the `SIDECAR_LIVE_HUB=1` tests, which ask huggingface.co itself, weekly and on demand, so that a change on Hugging Face's side does not fail an unrelated push.

Not run in CI: the MLX tests (Apple Silicon only, skipped on Linux), `npm run test:install` and `npm run test:starter`, and `SIDECAR_BUILT_APP` against a Mac or Windows build. The cluster tests use llama.cpp's own `ggml-rpc-server` there, which its Linux build includes; on a machine whose llama.cpp was built without RPC they use the stand-ins in `tests/cluster/bin`. Coverage counts the test processes and the Node.js and Electron main processes they start, which inherit `NODE_V8_COVERAGE`; the page's scripts in the Electron window are not measured.

`npm run test:install` is kept apart because it needs Docker and the network. It installs from this working tree into Debian, Ubuntu 24.04 and Alpine containers, as root and as a user, starts the installed node, boots systemd in Debian and Ubuntu containers to run the service inside its sandbox, and removes everything again. The launchd agent is checked with `plutil` and never loaded.

`npm run test:starter` needs Docker and the network too. It pulls the `ollama/ollama` image, has a node start, use and stop a real Ollama inside a container, cancels a download, downloads `smollm2:135m` (271 MB, twice) through the page, chats with it, and compares the starter list with Ollama's registry. `npm test` covers the rest on the machine it runs on: what the starter finds installed, what it refuses, and what the page offers without Ollama.
