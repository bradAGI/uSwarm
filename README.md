<p align="center">
  <img src="sidecar.png" alt="Sidecar Banner" width="100%" />
</p>

# Sidecar

> **Experimental** — this project is under active development and not yet stable.

Peer-to-peer inference over the engines you already run. Sidecar connects your inference servers (vLLM, Ollama, llama-server, LM Studio, MLX) to a network of peers: you chat with any model on the network, and peers chat with yours.

![Models on this device and on the network](docs/screenshots/models.png)

- **Bring your own engine** — Sidecar runs no models itself. It talks to any OpenAI-compatible server, so every model format your engine supports works
- **Pick any model** — models from your engines and models peers serve appear in one list; a chat is answered locally when you have the model, by a peer when you do not
- **Share what you choose** — every model is offered to peers until you mark it private; a private model stays yours to chat with
- **Credits** — answering a peer earns credits, asking a peer spends them, and each peer stops serving you once you owe more than its limit
- **Leaderboard** — ranked by credits that other peers vouch for, not by what a peer claims
- **Signed peer identities** — every node holds a key pair; credits and vouches are tied to it
- **OpenAI-compatible API** on localhost, routed the same way as the app's own chats
- **Desktop app or headless** — the same node runs in a window, in a terminal, or in Docker, on macOS, Windows and Linux
- **Light and dark themes**

| | |
|---|---|
| ![Chat in the dark theme](docs/screenshots/chat-dark.png) | ![Connected peers](docs/screenshots/peers.png) |

## Getting started

Sidecar needs [Node.js](https://nodejs.org) 22 or newer, on macOS (Apple Silicon), Linux (x64 or arm64) or Windows (x64 or arm64). Intel Macs are not supported: the transport, [iroh](https://www.iroh.computer), ships no build for them.

```bash
git clone https://github.com/bradAGI/sidecar.git
cd sidecar
npm install
```

Then start it one of three ways.

**Desktop app**

```bash
npm run desktop
```

**In a terminal**, with the page at http://localhost:8000

```bash
npm start -- --engine http://localhost:11434/v1
```

**In Docker**, with the page at http://localhost:8001

```bash
docker compose up -d --build
```

An engine running on the Docker host is reached as `http://host.docker.internal:<port>/v1`. Behind Docker's network a node may reach some peers only through a relay, which is slower than a direct connection; run the node directly if that matters.

### Installers

`npm run dist` builds an installer for the platform it runs on: a `.dmg` on macOS, an NSIS installer on Windows, an AppImage on Linux. Build each one on its own platform.

## Engines and model formats

Add an engine's address under **Settings**, or pass `--engine` (repeat it for more than one). Sidecar lists whatever models the engine serves.

| Engine | Model formats | Platforms | Start it | Address |
|---|---|---|---|---|
| [vLLM](https://docs.vllm.ai) | Safetensors (Hugging Face), AWQ, GPTQ | Linux | `vllm serve <model>` | `http://localhost:8000/v1` |
| [Ollama](https://ollama.com) | GGUF | macOS, Windows, Linux | `ollama serve` | `http://localhost:11434/v1` |
| [llama-server](https://github.com/ggml-org/llama.cpp) | GGUF | macOS, Windows, Linux | `llama-server -m model.gguf` | `http://localhost:8080/v1` |
| [LM Studio](https://lmstudio.ai) | GGUF, MLX | macOS, Windows, Linux | Start its local server | `http://localhost:1234/v1` |
| [MLX](https://github.com/ml-explore/mlx-lm) | MLX | macOS on Apple Silicon | `mlx_lm.server --model <model>` | `http://localhost:8080/v1` |

Anything else that speaks the OpenAI chat completions API works the same way. vLLM listens on port 8000 by default, which is also Sidecar's; give one of them another port (`npm start -- --port 8001`).

Set `SIDECAR_ENGINE_API_KEY` if your engines need a bearer token.

## OpenAI-compatible API

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen2.5:0.5b","messages":[{"role":"user","content":"Hello!"}]}'
```

`model` is a model name or id from `GET /v1/models`; without one, the first model on this device answers. `"mode"` is `"auto"` (default: this device if it has the model, else a peer), `"local"`, or `"p2p"`. `max_tokens` defaults to 512. Streaming is not supported. The response adds a `sidecar` object saying whether an engine here or a peer answered.

The server listens on loopback only and has no authentication. `--host 0.0.0.0` changes the interface, but requests must still be addressed to `localhost`.

## How it works

1. Each node asks its engines which models they serve and offers those models to its peers, except the ones its owner keeps private
2. Nodes find each other on public Nostr relays and talk over QUIC, directly wherever the network allows it
3. A chat for a model one of your engines serves is answered there; otherwise it goes to a peer that serves it, trying the peers that owe you the most first
4. Both sides book the exchange: the provider's `served` and the consumer's `used` grow by the same credits
5. Each node tells its peers what it has received from whom, and the leaderboard adds up those vouches

A model's id is derived from its name, so two nodes serving `qwen2.5:0.5b` count as the same model, and the same weights under two different names do not.

### Credits

One token costs one credit, or `round(model size / 1 GB)` credits when the engine reports the model's size (llama-server does).

Both sides count the tokens of a reply the same way, from what was delivered: the smallest of the tokens the engine reported, the `max_tokens` that were asked for, and the most the text itself can hold. That last bound is one token per 4 visible characters, one per 16 whitespace characters, and 4 to spare, so a provider gains nothing by reporting more than it sent or by padding a reply. Text that runs to more tokens than that, such as Chinese or Japanese, is billed below what the engine counted.

Before a node serves a peer's request it sets aside the request's worst case, `max_tokens` at the model's rate, against that peer's balance. A request that could take the balance below the credit limit is refused, counting everything already set aside for the peer's other requests in flight, so a burst of requests cannot overshoot the limit together. When the reply is sent, the amount set aside is released and the actual cost is booked. A refused peer can ask for fewer tokens, or serve you back first.

A node serves at most `max_concurrent` peer requests at once and refuses the rest as busy; the asking node moves on to the next peer that serves the model, and its API answers 503 when every one of them was busy. Your own chats are not counted.

### Finding and reaching peers

No server of Sidecar's own is involved. Two kinds of public server are, and both can be replaced in the settings:

- **Nostr relays** are the bulletin board. Every two minutes, and whenever its address changes, a node posts its network address there as a signed note that expires after five minutes, and reads the notes of the others. The defaults are `wss://nos.lol`, `wss://relay.primal.net` and `wss://relay.snort.social`; any Nostr relay works, including [one you run](https://github.com/hoytech/strfry). Nodes meet only if they share at least one relay. With none, a node finds nobody.
- **iroh relays** help two nodes punch through their routers to a direct connection, and carry the traffic, encrypted end to end, for as long as that fails. The defaults are the four public relays of iroh's makers (`*.relay.n0.iroh.link`); you can run [your own](https://github.com/n0-computer/iroh/tree/main/iroh-relay). With none, a node connects only to peers it can reach directly, such as those on the same network.

Whoever connects is then authenticated by its peer identity, below; an address on the bulletin board proves nothing by itself.

### Peer identity

Each node generates an ECDSA key pair on first run and keeps it in its data directory, readable only by you. The peer ID is derived from the public key, and every protocol message is signed, so a peer cannot spend another peer's credit or forge its vouches. Creating a fresh identity is free, so the leaderboard still cannot stop someone from running many peers that vouch for each other.

## Settings

Edit these in the app, or pass them when starting a node. They are saved in `settings.json` in the data directory (`~/.sidecar`, or the app's own folder for the desktop app).

| Setting | Option | Default | Description |
|---|---|---|---|
| `nickname` | `--nickname` | (empty) | Your display name, visible to peers (24 characters at most) |
| `engines` | `--engine` | none | Base URLs of your inference servers |
| `refuse_threshold` | `--refuse-threshold` | `-2048` | Balance a peer's requests may not take it below, counting requests in flight at their worst case |
| `max_tokens` | `--max-tokens` | `2048` | Most tokens one peer request may generate |
| `max_concurrent` | `--max-concurrent` | `4` | Most peer requests served at once |
| `nostr_relays` | `--nostr-relays` | three public Nostr relays | Nostr relays (`ws` or `wss` URLs) where nodes find each other |
| `iroh_relays` | `--iroh-relays` | iroh's four public relays | iroh relays (`http` or `https` URLs) that help nodes connect |
| `private_models` | (none; the Models list or `PUT /api/settings`) | none | Names of your models that are not offered to peers (256 at most) |

`npm start -- --help` lists the remaining options (`--port`, `--host`, `--data-dir`).

## Project structure

```
index.html          # The page: a view of the local node (no build step)
server/             # The node: engines, peer network, ledger, settings, local HTTP server
lib/                # Wire protocol, peer identity and credit rules
desktop/            # Electron shell: the node and its page in one window
Dockerfile          # The node as a container
docker-compose.yml  # One-command launcher for it
tests/              # Unit tests, and end-to-end tests with real engines and the real app
```

## Development

```bash
npm test   # unit tests, nodes against real engines, and the desktop app driven end to end
```

The tests need `llama-server` on `PATH`. They reach no public server: nodes meet through a Nostr relay started on this machine and connect without iroh relays. On Apple Silicon they also run MLX through `uvx`, which downloads a 135M-parameter model on first use.

## License & disclaimer

This software is provided "as is", without warranty of any kind, express or implied, including but not limited to the warranties of merchantability, fitness for a particular purpose, and noninfringement. In no event shall the authors or copyright holders be liable for any claim, damages, or other liability, whether in an action of contract, tort, or otherwise, arising from, out of, or in connection with the software or the use or other dealings in the software. Users are responsible for complying with the licenses of any models they use.

By using Sidecar, you acknowledge that:
- Your node posts its IP addresses on public Nostr relays, where peers and anyone else can read them
- A prompt answered by a peer is read by that peer's machine
- Model inference results are not guaranteed to be accurate or safe
- The authors are not responsible for any content generated or transmitted through this software
- You use this software entirely at your own risk
