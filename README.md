<p align="center">
  <img src="sidecar.png" alt="Sidecar Banner" width="100%" />
</p>

# Sidecar

> **Experimental** — this project is under active development and not yet stable.

Decentralized AI inference in the browser. Run LLMs locally via WebAssembly/WebGPU or route to peers — no server required.

- **Chat-first UI** — land on a clean chat interface, pick a model, start talking
- **wllama** for GGUF inference in-browser via WASM + WebGPU
- **P2P inference** — route prompts to peers running models you don't have loaded
- **Auto-routing** — tries P2P peers first, falls back to local inference
- **Model-size credits** — larger models earn more credits per token
- **Decentralized leaderboard** — peer-vouched contribution rankings
- **Nicknames** — pick a name, visible to all peers
- **Installable PWA** on Mac and Windows

## Getting Started

### Quick start (no Docker)

```bash
git clone https://github.com/bradAGI/sidecar.git
cd sidecar
python3 serve.py
```

Open **http://localhost:8000** — serves the app with multi-threaded WASM headers and the OpenAI-compatible API.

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

Supports `"mode": "auto"` (default), `"p2p"`, or `"local"`.

## How It Works

1. **Add a model** via URL (HuggingFace) or local file import
2. Models are stored in the browser's Origin Private File System (OPFS)
3. **Load a model** for local inference or to serve other peers
4. **Chat** — select a model from the picker, type a message. Auto-routes to P2P peers first, falls back to local inference with streaming output
5. **Leaderboard** ranks contributors by peer-vouched token service

## Configuration

Settings are editable from the Settings view and persisted to localStorage:

| Key | Default | Description |
|-----|---------|-------------|
| `nickname` | (empty) | Your display name visible to peers (max 24 chars) |
| `credit_line` | `512` | Max token credit extended to new peers |
| `refuse_threshold` | `-2048` | Balance below which requests are refused |
| `unchoke_slots` | `4` | Number of peers given priority service |
| `optimistic_unchoke_slots` | `1` | Slots reserved for new/random peers |
| `wllama.threads` | `4` | WASM inference threads |
| `wllama.ctx_size` | `2048` | Model context window size |
| `wllama.gpu_layers` | `99` | GPU layers to offload (0 = CPU only) |

## Credit System

Credits scale with model size: `credits_per_token = max(1, round(model_size / 1GB))`. A 7B model earns ~4x more credits per token than a 1B model. Balance is simply `weighted_served - weighted_received` — no hidden multipliers.

> **WebGPU:** Chrome 113+ with WebGPU enabled gets hardware-accelerated inference. Falls back to CPU automatically in other browsers.
>
> **Local inference** needs WebAssembly Memory64: Chrome or Edge 133+, or Firefox 134+. Browsers without it can still chat through peers.

## Project Structure

```
index.html          # App UI and wiring (no build step)
lib/                # Pure logic as ES modules: wire protocol, credits, SHA-1, inference queue
tests/js/           # Unit tests for lib/ (node --test tests/js/*.test.js)
serve.py            # Dev server with COOP/COEP headers + OpenAI API bridge
docker-compose.yml  # One-command launcher (runs serve.py)
sw.js               # Service worker for PWA offline support
manifest.json       # PWA manifest
icon.svg            # App icon
wllama/             # Local fork with Memory64 + WebGPU support
```

## License & Disclaimer

This software is provided "as is", without warranty of any kind, express or implied, including but not limited to the warranties of merchantability, fitness for a particular purpose, and noninfringement. In no event shall the authors or copyright holders be liable for any claim, damages, or other liability, whether in an action of contract, tort, or otherwise, arising from, out of, or in connection with the software or the use or other dealings in the software. Users are responsible for complying with the licenses of any models they use.

By using Sidecar, you acknowledge that:
- P2P connections expose your IP address to other peers
- Model inference results are not guaranteed to be accurate or safe
- The authors are not responsible for any content generated or transmitted through this software
- You use this software entirely at your own risk
