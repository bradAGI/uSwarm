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
npm run test:install   # the installer, run for real in Linux containers and in a scratch home on a Mac
npm run test:starter   # the first-model offer against a real Ollama in containers
```

The payment tests settle on a real EVM chain that Hardhat runs inside the test process, with a USDC-like token compiled from `tests/fixtures/UsdcLikeToken.sol`. They need no testnet, funds or network.

To run the desktop tests against a built app as well, build it with `npm run dist -- --dir` and name its executable: `SIDECAR_BUILT_APP=dist/mac-arm64/Sidecar.app/Contents/MacOS/Sidecar npm test`.

The tests need `llama-server` and `llama-gguf-split` on `PATH`, both part of llama.cpp. `SIDECAR_OLLAMA_DOCKER=1 npm test` also checks the Ollama fingerprint against a real Ollama in a throwaway Docker container, which downloads a 90 MB model. They reach no public server: nodes meet through a Nostr relay and a private DHT started on this machine, and connect without iroh relays. On Apple Silicon they also run MLX through `uvx`, which downloads a 135M-parameter model on first use.

`npm run test:install` is kept apart because it needs Docker and the network. It installs from this working tree into Debian, Ubuntu 24.04 and Alpine containers, as root and as a user, starts the installed node, boots systemd in Debian and Ubuntu containers to run the service inside its sandbox, and removes everything again. The launchd agent is checked with `plutil` and never loaded.

`npm run test:starter` needs Docker and the network too. It pulls the `ollama/ollama` image, has a node start, use and stop a real Ollama inside a container, cancels a download, downloads `smollm2:135m` (271 MB, twice) through the page, chats with it, and compares the starter list with Ollama's registry. `npm test` covers the rest on the machine it runs on: what the starter finds installed, what it refuses, and what the page offers without Ollama.
