<p align="center">
  <img src="sidecar.png" alt="Sidecar Banner" width="100%" />
</p>

# Sidecar

> **Experimental** — this project is under active development and not yet stable.

Decentralized AI inference in the browser. Run LLMs locally via WebAssembly/WebGPU or route to peers — no server required.

- **Chat-first UI** — land on a clean chat interface, pick a model, start talking
- **wllama** for GGUF inference in-browser via WASM, with WebGPU when the browser has it
- **P2P inference** — pick any model on the network; a peer that runs it answers, or one that holds it and has the memory loads it for you
- **Auto-routing** — tries P2P peers first, falls back to local inference
- **P2P model files** — download a model from the peers that hold it, then share it onward
- **Model-size credits** — larger models earn more credits per token
- **Decentralized leaderboard** — peer-vouched contribution rankings
- **Signed peer identities** — each browser holds a key pair; credits and vouches are tied to it
- **Nicknames** — pick a name, visible to all peers
- **Installable PWA** on Mac and Windows

## Getting Started

### Quick start (no Docker)

```bash
git clone https://github.com/bradAGI/sidecar.git
cd sidecar
uv run serve.py   # or python3 serve.py with Python 3.10 or newer
```

Open **http://localhost:8000** — serves the app with multi-threaded WASM headers and the OpenAI-compatible API. Needs Python 3.10+ and nothing else.

The server listens on loopback only and has no authentication. `uv run serve.py 9000 --host 0.0.0.0` changes the port and interface, but requests must still be addressed to `localhost`.

### Desktop app

The same app runs in its own window with Electron, with no server to start. On a Mac it gets the GPU through WebGPU.

```bash
npm install
npm run desktop
```

The desktop app does not include the OpenAI-compatible API yet; use the local server for that.

### With Docker

```bash
docker compose up -d
```

Open **http://localhost:8001** — stop with `docker compose down`

### Install as PWA

After opening the app (from any of the above):
- **Chrome/Edge**: Click the install icon in the address bar
- **Safari (Mac)**: File > Add to Dock

The PWA runs fully standalone from the browser cache — no server needed after install. Inference and storage work offline.

## OpenAI-Compatible API

Run `serve.py` (directly or via Docker) to get an API endpoint at `/v1/chat/completions`. The browser tab must be open with a model loaded — the server routes requests to the browser's inference engine.

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello!"}]}'
```

`messages` are passed to the model with its chat template applied. Supports `"mode": "auto"` (default), `"p2p"`, or `"local"`, plus `max_tokens` and `model` (a model name or id; anything else uses whichever model is loaded). Streaming is not supported. The response adds a `sidecar` object saying whether a peer or the local model answered.

## Headless node (no browser)

A server can join the network without a browser and serve a model from any OpenAI-compatible engine: Ollama, vLLM, llama-server, LM Studio, or MLX on Apple Silicon. Native engines are much faster than WebAssembly in a tab.

```bash
npm install
node server/node.js --upstream http://localhost:11434/v1 --model llama3.1:8b --model-size-gb 4.9 --nickname my-server
```

`--upstream` is the engine's OpenAI base URL and `--model` the name it uses. The node keeps its identity key and a ledger of what it has served in `~/.sidecar`. It only provides: it never asks other peers for inference, so a peer that has used up its allowance (`--refuse-threshold`, default -2048 credits) is refused until you raise it. Run `node server/node.js` with no arguments for all options. Set `SIDECAR_UPSTREAM_API_KEY` if the engine needs a key.

The model ID a node advertises is derived from the model name, so browser peers holding the same model as a GGUF file are listed separately.

On a Mac with Apple Silicon, MLX works as the engine through its own server:

```bash
uvx --from mlx-lm mlx_lm.server --model mlx-community/Qwen2.5-0.5B-Instruct-4bit --port 8080
node server/node.js --upstream http://localhost:8080/v1 --model mlx-community/Qwen2.5-0.5B-Instruct-4bit
```

A node can also offer GGUF files for browser peers to download, read in place from disk. It is the dependable source in a swarm, since browser peers only share while their tab is open:

```bash
node server/node.js --upstream http://localhost:8080/v1 --model my-model --seed ~/models/tiny.gguf
```

## How It Works

1. **Add a model** via URL (HuggingFace) or local file import
2. Models are stored in the browser's Origin Private File System (OPFS)
3. **Models load on demand** — a stored model is loaded when you chat with it, or when a peer asks for it and it fits in the memory you allow. Models loaded for peers are unloaded, least recently used first, to make room; a model you loaded yourself stays
4. **Share model files** — each stored model is offered to peers as a torrent; a peer that sees it under Models can download it from everyone who holds it, and the result is checked against the model's SHA-1 before it is kept
5. **Chat** — select a model from the picker, type a message. The conversation so far is sent along. Peers that already run the model are asked first, then peers that would have to load it (most free memory first), then this device with streaming output
6. **Leaderboard** ranks contributors by peer-vouched token service

## Configuration

Settings are editable from the Settings view and persisted to localStorage:

| Key | Default | Description |
|-----|---------|-------------|
| `nickname` | (empty) | Your display name visible to peers (max 24 chars) |
| `trackers` | two public WebTorrent trackers | WebSocket trackers used to find peers, one per line |
| `refuse_threshold` | `-2048` | Balance below which a peer's requests are refused; this is the credit a new peer starts with |
| `unchoke_slots` | `4` | Number of peers given priority service |
| `optimistic_unchoke_slots` | `1` | Slots reserved for new/random peers |
| `share_models` | `true` | Offer stored model files for peers to download |
| `serve_on_demand` | `true` | Load a stored model when a peer asks for it |
| `serve_memory_gb` | `0` | Memory for running models, in GB; `0` uses half of what the browser reports for the device |
| `wllama.threads` | `4` | WASM inference threads |
| `wllama.ctx_size` | `2048` | Model context window size |
| `wllama.gpu_layers` | `99` | GPU layers to offload (0 = CPU only) |

## Credit System

Credits scale with model size: `credits_per_token = max(1, round(model_size / 1GB))`. A 7B model earns ~4x more credits per token than a 1B model. Balance is simply `weighted_served - weighted_received` — no hidden multipliers.

> **WebGPU:** browsers with WebGPU get hardware-accelerated inference. Others fall back to CPU automatically.

## Peer identity

Each browser profile generates an ECDSA key pair on first run and keeps it in IndexedDB. The peer ID is derived from the public key, and every protocol message is signed, so a peer cannot spend another peer's credit or forge its leaderboard vouches. Creating a fresh identity is free, so the leaderboard still cannot stop someone from running many peers that vouch for each other.

## Project Structure

```
index.html          # App UI and wiring (no build step)
desktop/            # Electron shell: the app in its own window
lib/                # Logic shared by the browser app and the headless node, as ES modules
server/             # Headless node: a peer that serves a model from an OpenAI-compatible engine
vendor/wllama/      # wllama 3.13.0 engine build (from the @wllama/wllama npm package)
serve.py            # Local server: COOP/COEP headers + OpenAI API bridge to the browser tab
docker-compose.yml  # One-command launcher (runs serve.py)
sw.js               # Service worker for PWA offline support
manifest.json       # PWA manifest
icon.svg            # App icon
tests/              # Unit, server and browser-driven tests
```

## Development

```bash
npm install                        # local tracker used by the P2P test
uv run playwright install chromium # once
npm test                           # unit tests for lib/, and the desktop app driven end to end
uv run pytest                      # server tests and browser tests against the real app
                                   # (needs llama-server on PATH; on Apple Silicon it also runs MLX,
                                   # which downloads a 135M-parameter model on first use)
uv run ruff check .
```

## License & Disclaimer

This software is provided "as is", without warranty of any kind, express or implied, including but not limited to the warranties of merchantability, fitness for a particular purpose, and noninfringement. In no event shall the authors or copyright holders be liable for any claim, damages, or other liability, whether in an action of contract, tort, or otherwise, arising from, out of, or in connection with the software or the use or other dealings in the software. Users are responsible for complying with the licenses of any models they use.

By using Sidecar, you acknowledge that:
- P2P connections expose your IP address to other peers
- Model inference results are not guaranteed to be accurate or safe
- The authors are not responsible for any content generated or transmitted through this software
- You use this software entirely at your own risk
