<p align="center">
  <img src="sidecar.png" alt="Sidecar Banner" width="100%" />
</p>

# Sidecar

> **Experimental** — this project is under active development and not yet stable.

Peer-to-peer inference over the engines you already run. Sidecar connects your inference servers (vLLM, Ollama, llama-server, LM Studio, MLX) to a network of peers: you chat with any model on the network, and peers chat with yours.

![Models on this device and on the network](docs/screenshots/models.png)

- **Bring your own engine** — Sidecar runs no models itself. It talks to any OpenAI-compatible server, so every model format your engine supports works
- **Pick any model** — models from your engines and models peers serve appear in one list; a chat is answered locally when you have the model, by a peer when you do not
- **A model is its exact weights** — two peers serve the same model only when they hold the same file, known by its fingerprint; nothing is guessed from a name
- **The best peer, chosen for you** — your node ranks the peers that serve a model by how they have treated your own requests (answers, speed, recent failures), by price and by credit standing, moves on when one is busy or drops out, and tells you who answered
- **Share what you choose** — every model is private until you share it, and one whose license forbids sharing, or that cannot chat, is never offered; a private model stays yours to chat with
- **A content check before strangers are served** — a built-in filter, your own blocked terms and, if you name one, a safety model judge every peer request before an engine reads it
- **One credit for the whole network** — answering any peer earns credit and asking any peer spends it, with no central keeper, blockchain or token: both sides sign a receipt for every request, and each node works out for itself, from the receipts, how much to honor
- **Posted prices** — every model has a price in credits per token, set from the size of its weights and moved by demand within bounds you choose; both sides bill the price that was posted when the request was made, and you see what peers typically ask for the same model
- **Activity** — what your node earned and spent, by day, model and peer over the last 7, 30 or 90 days, in credits and, where payments are on, in dollars, worked out from the receipts and the payment journal it already keeps, and exported as CSV
- **Wanted** — models you or your peers asked for and nobody served, how many peers want each, and the exact Ollama tag or Hugging Face revision to get it by where a peer stated one; nothing is ever downloaded for you
- **Leaderboard** — each node's own ranking, by the service that reached it, drawn from signed receipts and not from what a peer claims
- **Signed peer identities** — every node holds a key pair; credits and receipts are tied to it
- **Conversations** — several chats side by side, replies formatted as Markdown as they stream, a stop button, and a system prompt per conversation
- **OpenAI- and Anthropic-compatible API** on localhost (chat with tools and images, completions, embeddings), routed the same way as the app's own chats
- **Desktop app or headless** — the same node runs in a window, in a terminal, or in Docker, on macOS, Windows and Linux
- **Stays out of your way** — the desktop app keeps serving from the menu bar or tray with its window closed, can start at login, share only while you are away or on AC power, and updates itself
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

To keep a node running in the background on a server, see [Run on a server](#run-on-a-server).

### No engine yet?

Open **Models**. While this device has no model, the page offers a first one through [Ollama](https://ollama.com):

- **Ollama is not installed**: the page links to Ollama's download for your platform, and shows the install command where there is one (`brew install ollama` when Homebrew is present, Ollama's own install script on Linux). Sidecar never runs an installer for you. Come back to the window and it looks again.
- **Ollama is installed but not running**: **Start Ollama** runs `ollama serve` as a child of the node, on Ollama's usual address. The node stops it again when it closes. An Ollama that is already running is used as it is and never stopped.
- **Ollama is running**: pick one of the starter models. It is downloaded through Ollama's API with its progress shown, and can be canceled; Ollama keeps what it has and resumes from there. When it is done, Ollama is added to the node's engines and the model appears in the list. It is private like any other model unless you tick **Share the model with peers** before the download, and you can change that in the list at any time.

The starter models are small ones under Apache-2.0 or MIT, which let you serve them to other people:

| Model | From | Download | License |
|---|---|---|---|
| `smollm2:135m` | Hugging Face | 271 MB | Apache-2.0 |
| `qwen3:0.6b` | Alibaba | 523 MB | Apache-2.0 |
| `qwen3:1.7b` | Alibaba | 1.4 GB | Apache-2.0 |
| `granite3.3:2b` | IBM | 1.5 GB | Apache-2.0 |
| `phi4-mini:3.8b` | Microsoft | 2.5 GB | MIT |

The list lives in `server/starter-data.js`, with the registry entry each size and license was read from. It is only what is offered for download: once a model is on the device, its size, license and identity are read from the model itself. If `llama-server` or LM Studio's `lms` is installed, the page says how to start it; those fetch models their own way.
### The desktop app in the background

Closing the window does not stop the node: the app stays in the menu bar (macOS) or the tray (Windows, and Linux desktops that show one), and keeps serving peers. The icon's menu shows how many peers are connected and whether you are sharing, and offers **Open Sidecar**, **Pause sharing**, **Check for updates** and **Quit**. The same commands are in the application menu under **Node**, which is where to find them on a Linux desktop without a tray, such as GNOME without an indicator extension. Starting the app a second time brings the running one's window back.

Under **Settings → Sharing**:

- **Only while I am away** serves peers only once keyboard and mouse have been untouched for the number of minutes you set; a locked screen counts as away at once.
- **Only on AC power** never serves peers while the machine runs on its battery.

Under **Settings → General**:

- **Start at login** opens the app in the menu bar or tray, without a window, when you log in. It is offered by an installed app on macOS and Windows only; Sidecar does not set up autostart on Linux.
- **Check for updates at launch** is on by default.

While a rule holds peers off, a peer that asks is told the node is busy and moves on to another; a request already being answered is finished, and your own chats are never held back. **Pause sharing** and **Share now** in the menu override the rules until you choose the item again, or until the app restarts.

### Installers

`npm run dist` builds the installers for the platform it runs on, into `dist/`: a `.dmg` and a `.zip` on macOS, an NSIS installer on Windows, an AppImage on Linux. Build each one on its own platform. It never uploads anything.

### Updates

An installed app looks for a newer release on this repository's [GitHub Releases](https://github.com/bradAGI/sidecar/releases) at launch and when you choose **Check for updates**, downloads it in the background, and installs it when you quit or choose **Restart to update**. It uses [electron-updater](https://www.npmjs.com/package/electron-updater); the feed is the `repository` in `package.json`. An app run from source never checks.

The code for this is in place, but updates only reach anyone once all of the following are done, none of which the build does by itself:

- **Publish a release for every version.** Raise `version` in `package.json`, build on each platform, and attach to a published (not draft, not pre-release) GitHub release tagged `v<version>` everything the build wrote next to the installers: the `.dmg`, the `.zip`, the `.exe`, the `.AppImage`, their `.blockmap` files, and the `latest-mac.yml`, `latest.yml` and `latest-linux.yml` that tell an installed app what the newest version is. `npx electron-builder --publish always` with a `GH_TOKEN` uploads them for you. The repository must be public, or every installed app would need a token.
- **macOS: sign and notarize.** macOS refuses to install an update into an app that is not signed, and the new version must be signed with the same Developer ID certificate. electron-builder signs with a Developer ID Application certificate it finds in the keychain. Notarization is not configured: without it Gatekeeper blocks the first launch of a downloaded build. Give electron-builder notarization credentials (`APPLE_API_KEY`, `APPLE_API_KEY_ID` and `APPLE_API_ISSUER`, or `APPLE_ID`, `APPLE_APP_SPECIFIC_PASSWORD` and `APPLE_TEAM_ID`) when building a release. macOS updates are taken from the `.zip`, so it must be on the release beside the `.dmg`.
- **Windows: sign the installer.** With a code-signing certificate configured for electron-builder, an installed app accepts only updates signed by the same publisher. Unsigned builds update too, but nothing then proves where an update came from, and SmartScreen warns on every install.
- **Linux** updates only the AppImage, and only when it is run from a place the user can write to.

The Docker image and a node run from a terminal do not update themselves.

## Run on a server

`scripts/install.sh` installs a node on Linux or macOS and sets up a service that starts it at boot and restarts it if it fails. It needs Node.js 22 or newer and git, and installs neither: if Node.js is missing or too old it says where to get it and stops. Distribution packages are often older than that, and adding a third-party package source for you would mean running one more script as root.

Download it, read it, then run it:

```bash
curl -fsSLO https://raw.githubusercontent.com/bradAGI/sidecar/v3.0.0/scripts/install.sh
less install.sh
sudo sh install.sh        # the whole machine; without sudo, only your own account
```

The one-line form does the same without the reading:

```bash
curl -fsSL https://raw.githubusercontent.com/bradAGI/sidecar/v3.0.0/scripts/install.sh | sudo sh
```

**What you are trusting.** Piping a script from the network into a shell runs whatever the server sends, as the user you run it as; nothing checks the script first. Beyond that, the installer fetches the release with git and installs its dependencies from the npm registry:

- A tag or branch (`--version v3.0.0`, the default, or `--ref <name>`) is whatever the repository host says it is. The installer checks that the commit it fetched is the one the host names for that tag and prints the commit id, which you can compare with the release page. That catches a mix-up, not a host that lies.
- A full commit id (`--ref <40 hex digits>`) pins the content: git checks every object against it.
- Dependencies are the versions in `package-lock.json`, each checked by npm against the hash recorded there. Their install scripts are not run.

The script never calls `sudo` itself. What it does depends on who runs it:

| | As root | As yourself |
|---|---|---|
| Files | `/opt/sidecar` | `~/.local/share/sidecar` |
| Command | `/usr/local/bin/sidecar` | `~/.local/bin/sidecar` |
| Options | `/etc/sidecar/sidecar.env` | `~/.config/sidecar/sidecar.env` |
| Data (identity, settings, ledger) | `/var/lib/sidecar` | `~/.sidecar` |
| Runs as | a new system user, `sidecar` | you |
| Service | systemd unit `sidecar.service` | systemd user unit (Linux), launchd agent `app.sidecar.node` (macOS) |

On macOS only the per-user install exists. The system unit runs the node with no new privileges, a read-only file system apart from its data directory, no access to home directories, and a private `/tmp`; for that reason a system-wide install refuses a Node.js that lives in a home directory (nvm, for instance). A systemd user unit stops when you log out unless you turn lingering on: `loginctl enable-linger $USER`. On a system without systemd, such as Alpine, everything but the service is installed: have your init system run `/usr/local/bin/sidecar` as the `sidecar` user.

```bash
systemctl status sidecar            # as yourself: systemctl --user status sidecar
journalctl -u sidecar -f
sudoedit /etc/sidecar/sidecar.env   # then: sudo systemctl restart sidecar
```

The options file is created once and never overwritten. It sets the engines, the port, the relays and the engines' bearer token; every line starts commented out, and a value set there is applied at each start, over what the Settings page saved.

Other options: `--prefix <dir>`, `--source <directory or tarball>` to install from a copy you already have, `--repo <url>` for a mirror, `--no-start` to write the service without starting it. Running the installer again upgrades in place and keeps your options and data.

```bash
sudo sh /opt/sidecar/install.sh --uninstall            # as yourself: sh ~/.local/share/sidecar/install.sh --uninstall
sudo sh /opt/sidecar/install.sh --uninstall --purge    # the data directory too
```

Uninstalling removes what the installer created (files, command, options, service, and the `sidecar` user) and leaves the data directory, which holds your identity and credits, unless you add `--purge`.

### Reaching a node on a server

The page and the API listen on `127.0.0.1` only and have no authentication: anyone who can reach the port can chat through your node and change its settings. The installer keeps it that way. From your own machine, forward the port over SSH and open http://localhost:8000 there:

```bash
ssh -L 8000:localhost:8000 you@server
```

Never put the port on a public interface or behind a plain reverse proxy. `--host 0.0.0.0` exists for containers, where the runtime publishes the port on loopback; the server still answers only requests addressed to `localhost`. Peers do not use this port: they reach the node over iroh.

### Windows

There is no installer script for Windows; none has been tested. Install [Node.js](https://nodejs.org) 22 or newer and git, then in PowerShell:

```powershell
git clone --branch v3.0.0 https://github.com/bradAGI/sidecar.git
cd sidecar
npm ci --omit=dev
node server/node.js
```

To have it start when you sign in, create a task in Task Scheduler that runs that last command in that folder. The desktop app's installer (`npm run dist`) is the other way.

## Engines and model formats

Sidecar finds engines running on this device at their usual addresses and lists them under **Settings → Engines**: tick the ones to use. An engine elsewhere, or on another port, is added by its address there or with `--engine` (repeat it for more than one). Sidecar lists whatever models each engine serves. A model from a newly added engine is private: share it with the box in its row of the **Models** list, or share everything an engine lists with **Share all** under **Engines** there.

| Engine | Model formats | Platforms | Start it | Address |
|---|---|---|---|---|
| [vLLM](https://docs.vllm.ai) | Safetensors (Hugging Face), AWQ, GPTQ | Linux | `vllm serve <model>` | `http://localhost:8000/v1` |
| [Ollama](https://ollama.com) | GGUF | macOS, Windows, Linux | `ollama serve` | `http://localhost:11434/v1` |
| [llama-server](https://github.com/ggml-org/llama.cpp) | GGUF | macOS, Windows, Linux | `llama-server -m model.gguf --port 8080` | `http://localhost:8080/v1` |
| [LM Studio](https://lmstudio.ai) | GGUF, MLX | macOS, Windows, Linux | Start its local server | `http://localhost:1234/v1` |
| [MLX](https://github.com/ml-explore/mlx-lm) | MLX | macOS on Apple Silicon | `mlx_lm.server --model <model>` | `http://localhost:8080/v1` |

Anything else that speaks the OpenAI API works the same way. vLLM listens on port 8000 by default, which is also Sidecar's; give one of them another port (`npm start -- --port 8001`).

Set `SIDECAR_ENGINE_API_KEY` if your engines need a bearer token.

## Run a big model across your own machines

Sidecar never splits one model across strangers' machines: over the internet it is slow, fragile and less private. Across your own machines on a fast local network it lets you run a model that fits on none of them alone. llama.cpp does the splitting: `rpc-server` on each helper machine lends its memory, and `llama-server --rpc` on the main machine spreads the model's layers across them. Sidecar sets this up and lists the result as an ordinary local engine.

You need llama.cpp built with RPC (`-DGGML_RPC=ON`) on every machine: `rpc-server` (newer builds call it `ggml-rpc-server`) on the helpers and `llama-server` on the main machine. Many packaged builds leave RPC out; `llama-server --rpc 127.0.0.1:1 --version` prints "RPC not supported in this build" if yours does.

In **Settings → Engines → Cluster**, on every machine:

1. Tick **My machines share a network I trust** once you have checked that it is true (see below).
2. Pair the machines: press **Show a code** on one, then on the other choose it under **Pair a machine** and type that code. Each now lists the other under **Your machines**. A code works once and for five minutes.
3. On each helper, choose the interface your other machines reach it on under **Listen on**, then tick **Lend this machine's memory**.
4. On the main machine, tick the helpers, enter the full path of the GGUF file under **Model file**, and press **Start**.

The model then appears in **Models** like any other local model, by its exact file, and its details name the machines it runs on. **Stop** ends `llama-server` and tells each helper to stop its `rpc-server`. Closing either node stops what it started.

**Security.** `rpc-server` has no authentication: llama.cpp's own documentation says never to run it on an open network. Sidecar never exposes it. On a helper it listens on loopback only, runs only while a paired main machine has asked for it, and is reached solely through a tunnel that Sidecar puts on the interface you chose. Every connection to that tunnel must first answer a fresh challenge with a key the main machine sent over the signed, encrypted Sidecar link, so a device on your network that is not your main machine cannot use it, and strangers on the Sidecar network cannot start it at all. What the tunnel does not do is encrypt: the model's weights and activations, from which a prompt could be recovered, cross your network in the clear, and a device that can intercept and rewrite your traffic could take over a connection. Without a firewall rule, which needs administrator rights, Sidecar cannot do more. Use a cluster only on a network you trust, such as your home or office LAN, never on public or shared Wi-Fi.

## Local API (OpenAI and Anthropic)

A node answers OpenAI-style and Anthropic-style clients on `http://localhost:8000`. Every route goes through the same path: a model on this device answers if it has the model, else a peer that serves it, with the same billing, receipts and content check whichever API the client speaks.

| Route | Format | Supported |
|---|---|---|
| `POST /v1/chat/completions` | OpenAI | `messages` with text or a list of parts (`text`, `image_url` as a `data:` URL), roles `system`, `developer`, `user`, `assistant` (with `tool_calls`) and `tool` (with `tool_call_id`); `tools`, `tool_choice`, `parallel_tool_calls`; `temperature`, `top_p`, `seed`, `stop`, `frequency_penalty`, `presence_penalty`; `max_tokens` or `max_completion_tokens` (default 512); `response_format` (`json_object`, `json_schema`); `reasoning_effort: "none"` to turn a thinking model's thinking off; `stream` and `stream_options.include_usage`. Replies carry `tool_calls` with `finish_reason: "tool_calls"`, and a thinking model's reasoning as `reasoning_content`, streamed as deltas in OpenAI's shape. `n` must be 1; `logprobs` is refused |
| `POST /v1/completions` | OpenAI | `prompt` (one text), `max_tokens` (default 16), the sampling fields above, `stream`. `echo`, `suffix`, `best_of` and `n` above 1 are refused |
| `POST /v1/embeddings` | OpenAI | `input` as a text or a list of up to 256 texts, `encoding_format` `float` or `base64`. Token arrays and `dimensions` are refused |
| `POST /v1/messages` | Anthropic | `system`, `messages` with `text`, `image` (base64 source), `tool_use` and `tool_result` blocks, `tools`, `tool_choice` (`auto`, `any`, `tool`, `none`, `disable_parallel_tool_use`), `max_tokens` (required), `temperature`, `top_p`, `stop_sequences`, `thinking: {"type": "disabled"}`, `stream` with Anthropic's event sequence (`message_start`, `content_block_start`, `content_block_delta` with `text_delta`, `input_json_delta` or `thinking_delta`, `content_block_stop`, `message_delta`, `message_stop`). `stop_reason` is `end_turn`, `max_tokens` or `tool_use`; a matched stop sequence reads as `end_turn`, because OpenAI-compatible engines do not say which stop ended a reply. Errors come in Anthropic's shape. `x-api-key` and `anthropic-version` are accepted and ignored |
| `GET /v1/models` | both | OpenAI's list, with `sidecar.capabilities` per model (`chat`, `completions`, `embeddings`, `tools`, `images`, found by asking the engine once; `null` for a model of yours not asked yet, which happens once you share it). A request with an `anthropic-version` header, as Anthropic's SDKs send, gets Anthropic's list instead |

Unknown fields are ignored and never passed on. Requests are bounded: at most 8 images of 2 MiB each, 128 tools, 256 messages, 16 stop sequences, JSON schemas of 64 KiB, and 6 MiB in all; a request past a limit is refused with 400 and says which. Images travel inside the request as `data:` URLs; a node fetches no URLs. Whether an engine can use tools or images depends on how it was started: llama-server needs `--jinja` for tools (the default in recent builds) and `--mmproj` for images, vLLM needs `--enable-auto-tool-choice`, and llama-server needs `--embedding` to embed. Thinking is turned off through the chat template's `enable_thinking` (llama-server, mlx_lm.server, vLLM) and `reasoning_effort` (Ollama); an engine that knows neither just thinks. llama-server separates a model's reasoning from its answer with `--reasoning-format deepseek`.

```bash
# OpenAI
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen2.5:0.5b","messages":[{"role":"user","content":"Hello!"}]}'

# Anthropic
curl http://localhost:8000/v1/messages -H "Content-Type: application/json" -H "anthropic-version: 2023-06-01" \
  -d '{"model":"qwen2.5:0.5b","max_tokens":256,"messages":[{"role":"user","content":"Hello!"}]}'

# Embeddings
curl http://localhost:8000/v1/embeddings -H "Content-Type: application/json" \
  -d '{"model":"nomic-embed-text","input":["first text","second text"]}'
```

Pointing clients at it: no key is checked, but SDKs insist on one, so give any.

- OpenAI SDKs: `new OpenAI({ baseURL: "http://localhost:8000/v1", apiKey: "unused" })` (Python: `OpenAI(base_url="http://localhost:8000/v1", api_key="unused")`), or set `OPENAI_BASE_URL`.
- Anthropic SDKs: `new Anthropic({ baseURL: "http://localhost:8000", apiKey: "unused" })` (Python: `Anthropic(base_url="http://localhost:8000", api_key="unused")`), or set `ANTHROPIC_BASE_URL`. The SDK adds `/v1` itself.
- Open WebUI: Admin Settings → Connections → OpenAI API, URL `http://localhost:8000/v1` and any key. The node listens on loopback and answers only requests addressed to `localhost`, so a container must share the host's network (`--network host`) to reach it; `host.docker.internal` is refused.

`model` is a model name or id from `GET /v1/models`; without one, the first model on this device answers. An id names one exact model. A name can be shared by several: it then means the model on this device, else the one the most peers serve under that name. `"mode"` is `"auto"` (default: this device if it has the model, else a peer), `"local"`, or `"p2p"`. A peer is asked only if its catalog says its model can do what the request needs (tools, images, embeddings); a peer that cannot, or that does not take images from peers, refuses with a reason the asking node matches, and the next one is asked. The response adds a `sidecar` object saying who answered: `mode` (`local` or `p2p`), for a peer its `peer` id and `nickname`, the `price` per token and the `credits` the request cost, prompt and reply, and `truncated`, which is `true` when the reply stopped before it was finished. A stream carries it in its closing chunk (OpenAI) or its `message_delta` event (Anthropic).

A request that fails before any of its reply is answered with an ordinary error status: 400 when the request is malformed or no peer serving the model can do what it needs, 404 when nobody serves the model, 503 when every peer was busy, 422 when every peer declined the request after its content check, 502 for any other failure of an engine or of the peers. One that fails after part of the reply has been sent ends where it stopped: `finish_reason` `"length"` (`stop_reason` `"max_tokens"`), `sidecar.truncated` `true`, and no usage, because no engine reported one. Closing the connection cancels the request, streamed or not, and the engine stops generating, on your device or on the peer's.

The server listens on loopback only and has no authentication. `--host 0.0.0.0` changes the interface, but requests must still be addressed to `localhost`.

## How it works

1. Each node asks its engines which models they serve, works out which exact weights each one is, and offers its peers the models its owner has chosen to share
2. Nodes find each other from memory, through each other, on public Nostr relays and in the BitTorrent DHT, and talk over QUIC, directly wherever the network allows it
3. A chat for a model one of your engines serves is answered there; otherwise it goes to the best peer that serves it, and on to the next one if that peer is busy, refuses, has changed its price or drops out before it has sent any text. Before a node answers a peer it checks the conversation, and one the check declines never reaches an engine
4. The reply is passed on piece by piece as the engine generates it. A peer that stops midway leaves the reply cut short: another peer's text is never joined onto it
5. Both sides book the exchange at the price the provider posted: its `served` and the consumer's `used` grow by the same credits
6. The provider signs a receipt for it, the consumer checks it against its own figures and signs it too, and both pass it on to their peers
7. Every node works out from its own ledger and the receipts it holds how much credit each peer has with it, and ranks the peers it knows of

### What counts as the same model

**A model is its exact weights.** Two peers serve the same model only when they hold the same file. Every model has a fingerprint, and its id on the network follows from the fingerprint alone, so the name an engine gives a model changes nothing: the same file under two names is one model, and two files under one name are two.

The same model in another format or at another quantization is a separate entry, and that is deliberate. It answers differently. Measured on real models at temperature 0, the identical file agrees with itself on 99 to 100 percent of answers, and on 96 percent across two engines (llama-server and Ollama); an MLX 4-bit copy and a GGUF copy of the same small model agree on only 48 to 60 percent, no better than two neighboring models do. A request sent to "the same model" in another file would get another model's answer. Models' own metadata does not help either: only about one model in nine states which model it was converted from. So nothing is grouped by name, by family or by a rule such as "4-bit or better".

Where the fingerprint comes from:

| Engine | Fingerprint |
|---|---|
| llama-server | The SHA-256 of the GGUF file it loaded (for a model split over several files, of the files' SHA-256s) |
| Ollama | The SHA-256 of the weights file, which Ollama states. The same GGUF in llama-server has the same fingerprint, so the two serve one model. The digest of the tag's manifest, which also covers the template and parameters, is shown beside it and is not part of the identity |
| MLX, vLLM | The Hugging Face repository and the exact revision in the local cache |
| LM Studio, an engine on another machine | None: the engine states nothing to tell the weights by |

A model with no fingerprint goes by its name and is marked **not verified**. Two peers that give the same name for such a model are taken to serve the same one, because nothing better is known; it never counts as the same model as a fingerprinted one. A fingerprint a peer advertises is that peer's claim: nothing proves a peer runs the file it names.

Reading a file of many gigabytes takes a while. Until that is done the model is offered under its name, marked not verified; its id then changes once, to the one that follows from its fingerprint, and never again. Requests already on their way are still served, the chat keeps its chosen model, and the hash is kept in `model-facts.json` so the file is read once.

**Which copy others serve.** Each row of the Models list shows how many peers serve that exact model. When enough peers serve a different copy that calls itself by the same name as one of yours, and more than serve yours, the model's details say so and name that copy exactly: the Hugging Face repository and revision, or the file's SHA-256 and what peers call it. Peers count by their standing with you where any has some, so a crowd of new identities cannot make a copy look popular. It is a hint and nothing more: nothing is downloaded, replaced or ranked lower.

**Can it chat?** Engines also list speech, embedding and other models. When you share a model, the node asks it for one token; a model that fails is marked **Cannot chat** and is not offered to peers. Only models you share are asked, because an engine loads a model to answer. The answer is remembered per fingerprint; sharing the model again asks once more.

### The chat

The app keeps several conversations, each with its own messages, model and optional system prompt. A reply is drawn as Markdown while it arrives and can be stopped, which cancels it at the engine and keeps the text so far; the last reply can be regenerated and the last message edited and sent again. A thinking model's reasoning is shown folded away above its answer, and never sent back to the model; the **Thinking** switch beside the message box turns thinking off for a conversation. A reply that reached **Max tokens** (2048 by default, room for a small model to think and then answer) while the model was still thinking says so, with one click to retry with twice the tokens or without thinking. Links in a reply open only if they are `http` or `https`, images are never loaded, and nothing a model writes can become markup or script.

Conversations live in the browser profile's `localStorage`, never on the node. At most 50 conversations of 200 messages each are kept, in about four million characters all told; past any of these limits the oldest conversations go first, then the oldest messages of the open one.

### Choosing a peer

Your node scores every peer that serves the model and asks the best one first. The score uses only what your node has seen for itself, never what a peer says about itself:

- **Success rate** of your last 20 requests to it. A peer you have never asked ranks between a proven one and a failing one, and a reply that stopped midway counts as a failure.
- **Speed**, in billed tokens per second over those answers, timed from the first piece of each reply to its end. The wait before the first piece is left out: it grows with the length of your own prompt, so it says little about the peer.
- **Price** it posts for this model: cheaper is better, and a peer asking more than you are willing to pay is not asked at all (see [Prices](#prices)).
- **Standing**: your credit with the peer, as far as your node can tell from the receipts it holds. A peer you served, or whose own providers you served, is the likeliest to say yes.

A peer that failed its spot checks for the model (below) is not asked for it at all.

Between two peers that score the same, the one that says it has the model **loaded** now goes first: it answers without spending seconds or minutes reading the weights. It is the peer's own word, so it settles a tie and never outweighs anything above. Each node finds out from its engines, which announce nothing, by asking them every 30 seconds and whenever it lists their models or has just asked a model to chat, and tells its peers when the answer changes. The Models list shows each model as warm, cold, or unknown:

| Engine | Loaded or not |
|---|---|
| llama-server | Loaded while it runs; in router mode, as it reports each model's status |
| vLLM | Loaded while it runs |
| Ollama | The models it lists at `/api/ps` |
| LM Studio | The models with loaded instances at `/api/v1/models` |
| MLX (`mlx_lm.server`) and any other | Unknown: it does not say |

A peer that fails or says it is busy is held back for two seconds, doubling with each failure in a row up to five minutes, and its next answer clears that. While it is held back it is asked only after every other peer. The record is kept in memory and starts over when the node restarts. The Peers list shows each peer's success rate and speed, and every reply in the chat names who answered it.

### Spot checks

A model is its exact weights, so two honest peers that serve the same fingerprint answer the same short prompt at temperature 0 with the same first word almost every time: 99 to 100% for the same engine, about 96% across two different engines, in our measurements. Different weights agree far less. Your node uses this to catch a peer that claims a fingerprint and serves something else.

After about one in `spot_check_every` requests to the network for a model (50 by default; never more than `spot_checks_per_minute`, 2 by default), your node sends one of the model's providers, chosen at random, a short prompt made up on the spot from templates ("Continue: The fox carried the lamp and…"), asks for four tokens, and compares the first word of the answer with another source of the same fingerprint. With a copy of the model on your own engines, that copy is the source, and it is right by definition. Without one, it is another provider; when the two disagree a third breaks the tie and whoever stands alone is counted as wrong; with no third, nothing is recorded against either. Your own prompts are never used as probes.

A provider is marked "failed checks" for that model when its agreement over its last 50 probes is too low to be an honest copy's bad luck: a one-sided binomial test against 80% agreement, below anything honest copies reached, at a 0.1% level, and only after at least 12 probes, so one or two unlucky probes condemn nobody. A marked provider is not asked for that model, shown in the Peers list and in the model's details, and cleared once its recent probes agree again (the same test at 5%, so it does not flap). The counts are kept in `spot-checks.json` in the data directory.

What this does not do:

- A probe is an ordinary request and costs credits like one, on both sides' ledgers; a probe that needs a tie-breaker costs three.
- A peer that passes probes on to a real copy elsewhere, or learns the templates (they are in this repository) and answers what looks like one from a real copy, passes. So does a set of colluding peers that all serve the same wrong weights, when you hold no copy yourself.
- Samples are small and the first word is a coarse signal. The thresholds were chosen from one experiment on small models; a pair of different models that happen to agree often can take many probes to tell apart.

### One credit, no keeper

Credit is not a balance anyone holds for you. It is what each node, for itself, concludes from signed receipts.

**Receipts.** Every request carries a fresh nonce. When a reply that costs something ends, cut short or not, the provider signs a receipt: both peers' ids and public keys, the model, the price, the billed prompt and reply tokens, the total, the nonce and the time. The consumer works the same receipt out from its own figures and signs it only if they agree. Both keep it (`receipts.jsonl` in the data directory) and pass it on: connected nodes tell each other which receipts they hold, ask for the ones they lack, and get them in bounded batches, each verified before it is stored. A reply that cost nothing has no receipt.

**What everyone can see.** Receipts travel across the network and are meant to. Anyone can learn who served whom, how many tokens and credits, on which model and when. The prompt and the reply are never in a receipt.

**Standing.** A peer's standing with your node is the service it gave that leads back to you, less what you served it: what it served you, plus what it served a peer that served you, as far as that peer's service to you covers it. That is two hops and no further. What a peer has been served elsewhere is covered first, so the same work is not counted in two places once the receipts are seen. Your node reads its own dealings from its own ledger, never from receipts, so the two cannot disagree.

**Credit line.** How many more credits your node will serve a peer:

```
line = min(standing, its balance with you if positive + unconfirmed_credit_cap), at least 0
     + min(newcomer allowance - how far its standing is below zero, what is left of newcomer_budget)
```

The newcomer allowance is `refuse_threshold` without its sign, and what is left of `newcomer_budget` is that budget less everything peers owe you that no service of theirs covers. A request is served only if its worst case, with everything already in flight for that peer, fits the line. The Peers view shows each peer's standing and line.

**What this guarantees.** Two identities that sign receipts for each other gain nothing with a node neither has served, however large the receipts. A crowd of new identities gets one newcomer budget, not one allowance each. Nothing a peer says about itself counts: only receipts with both signatures, and your own ledger.

**Known limits.**

- Credit reaches two hops. Work for a peer three steps away from a node earns nothing there.
- One real peer that served you can let fake identities behind it draw up to twice what it served you.
- A peer can spend the same work with several nodes at once, before the receipts of its spending get around. Each node honors at most `unconfirmed_credit_cap` of such standing at a time, so this is brief and capped, not prevented. Two providers that never hear of each other's receipts would each honor it until the standing ran out.
- A consumer can take a reply and not sign. The provider keeps its own ledger entry and has nothing to show others for that request. A peer that leaves three offers in a row unsigned for 30 seconds each is refused until the provider restarts; one signature in between clears the count.
- A node keeps the newest 1,024 receipts per peer it dealt with and 50,000 others, and asks one peer for at most 512 at once and 32 a second after that. Older service slowly stops counting with others.
- If the two sides bill a reply differently, which happens when a consumer gives up on a reply the provider is still writing, the consumer does not sign, and that request has no receipt.

### What the network wants

When a chat asks for a model nobody serves (no peer lists it, or every peer that does refused or failed), or a peer asks your node for a model it does not offer, your node notes that demand: the model, its name, fingerprint and Ollama tag where known, how often it was asked for, by which peers and when. It tells its peers the 32 models it most recently saw wanted, in a `wanted` message sent at most every 10 seconds and only when the list has changed.

What a peer says it wants is its claim. Each peer counts once per model however often it asks or repeats itself, a new list from a peer replaces its last one, a list over 32 models is refused whole, one that comes less than 5 seconds after the last is dropped, and one peer can put at most 32 models on your node's own list. Demand not seen again for 24 hours is forgotten.

The **Wanted** filter of the Models view lists what is wanted that your node does not offer, most wanted first: how many peers want it, how many requests reached you, and, where it is known, the exact identifier to get it by: `ollama pull <tag>` for a tag a peer stated, or the Hugging Face repository and revision a fingerprint names. Nothing is ever downloaded for you.

### Prices

Every model a node offers has a price in credits per token, posted in the node's catalog.

**The default price** is one credit per token for each started gigabyte (10⁹ bytes) of the model's weights on disk, and never less than 1. The size is read from the model itself: the GGUF file, what Ollama reports, or the safetensors files in the Hugging Face cache. File size is the most direct measure of what serving costs, the memory an engine has to hold and read through for every token, and it already reflects both the parameter count and the quantization. A 4.7 GB file costs 5 credits per token, a 271 MB file 1, a 42.5 GB file 43. A model whose size cannot be read costs the base price of 1, and the page says its size is not known.

**What you pay.** Your node skips a peer whose price is too high, by two settings:

- `max_price`, a multiple. Where other peers serve the same exact model, a peer's price is measured against what those others typically ask (their median). A peer cannot move that by what it asks or by what it claims about the model: a provider that advertises a 400 GB model for a fingerprint others serve at 1 credit is held to 4. Where a peer is the only one serving a model there is no market to compare with, and the multiple is of the default price for the model's size: the size of your own copy if you hold the model, else the size the peer advertises, which is its claim and cannot be checked.
- `max_price_credits`, a ceiling in credits per token that holds whatever anyone claims. It is the real protection against a lone provider, or a crowd of made-up ones, claiming a huge model.

Demand moves the price. Each request a node has to turn away because all `max_concurrent` slots are full raises that model's price by half its default price, and each request it serves lowers it by a quarter, always between `price_floor` and `price_ceiling` times the default. Prices are whole credits. Nothing runs on a timer: a price changes only when a request arrives.

A request carries the price its sender read from the catalog. The provider serves it only while that is still the posted price and otherwise refuses it as repriced; the asking node, which has received the new catalog by then, tries its other peers and then asks again at the new price. So both sides always multiply the same token count by the same price.

Each node sees every price its peers post. Beside your own price, or the best one on offer for a model you do not have, the Models list shows the typical price: the median among the peers that serve that exact model, which one peer asking a great deal cannot move. A price more than twice the typical one is marked: yours in the list, each peer's in the model's details.

### Activity

The **Activity** view adds up what your node served and used, and the money it received and paid, over the last 7, 30 or 90 days: totals, a chart by day (UTC), and a table by model, by peer or by day. Credits come from the receipts both sides signed, payments from the journal once settled, so the figures are your ledger's and your journal's, split by day and model. Your ledger may hold a little more than the receipts show: a reply a peer left unsigned, or one older than the receipts kept; the view says how much. **Export CSV** writes the period's rows, one per day, peer and model: `day`, `peer_id`, `model_id` (empty for a payment), `served`, `used`, `received_usd`, `paid_usd`.

### Credits

Both sides count the tokens of a reply the same way, from what was delivered: the smallest of the tokens the engine reported, the `max_tokens` that were asked for, and the most the text itself can hold. That last bound is one token per 4 visible characters, one per 16 whitespace characters, and 4 to spare, so a provider gains nothing by reporting more than it sent or by padding a reply. Text that runs to more tokens than that, such as Chinese or Japanese, is billed below what the engine counted.

A reply that stops early (the engine failed, you canceled, or the connection dropped) is billed for its text alone, at that same bound and never above `max_tokens`, since no engine count exists for it. The provider bills the text it sent and the consumer the text it received. Those are the same text whenever the connection outlives the reply, which includes a cancel: the consumer waits for the provider's closing message before it books anything. Only when the connection itself drops can they differ, by the pieces that were on their way at that moment, which the provider books and the consumer does not. A reply that produced no text costs nothing, and neither does one whose engine never reported its token usage: that reply ends as cut short on both sides.

What a model writes is reply text whatever form it takes: the answer, a thinking model's reasoning (the engine counts those tokens too) and the name and arguments of each tool call all count toward the bound above. Tool definitions are prompt text. An image in a prompt is billed as a flat 512 prompt tokens, because engines turn images into very different numbers of tokens and neither side can check the other's count. Embeddings have no reply: each input is billed as prompt tokens, at the same bound, once its embedding was delivered.

The prompt is billed as well, because reading a long conversation is work. Neither side takes the other's word for its length. Both count it from the conversation they both hold: each message at the same bound as a reply's text, plus 4 tokens for what a chat template wraps around a message. When the engine counted fewer prompt tokens than that, its count is used. A prompt token costs a quarter of a reply token: an engine takes in a prompt in one batched pass, several times faster per token than it writes, and hosted APIs price input at about a quarter of output for the same reason. A request therefore costs its price times the reply's tokens plus a quarter of the prompt's, rounded up to a whole token. At 18 credits per token, a 400-token prompt and a 200-token reply cost 18 × (200 + 100) = 5,400 credits.

A reply that stops early has no engine count, so its prompt is billed at the bound: the prompt was read even though the reply was cut short. A request that produced no text at all still costs nothing, prompt included. A consumer that received nothing has no evidence that its prompt was ever read, and a provider must not be able to earn by accepting requests and answering none of them.

Before a node serves a peer's request it sets aside the request's worst case, `max_tokens` plus the prompt's share, which is known up front, at the posted price, against that peer's balance. A request that could take the balance below the credit limit is refused, counting everything already set aside for the peer's other requests in flight, so a burst of requests cannot overshoot the limit together. When the reply ends, or the peer cancels or disconnects, the engine is stopped, the amount set aside is released and the actual cost is booked. A refused peer can ask for fewer tokens, or serve you back first.

A node serves at most `max_concurrent` peer requests at once and refuses the rest as busy; the asking node moves on to the next peer that serves the model, and its API answers 503 when every one of them was busy or changing its price. Your own chats are not counted.

### The content check

A node checks every conversation a peer sends before any engine reads it: a built-in word filter against sexual content involving minors, the owner's `blocked-terms.txt`, and the safety model named in `moderation_model` if there is one. The owner's own chats are not checked. A request the check declines is answered with a refusal that says only that; the engine is never called, nothing is billed on either side, and nothing of the conversation is logged or stored. If the safety model is served by no engine or gives no clear verdict, every peer request is refused until that is put right.

Each provider judges for itself, so the asking node takes a declined request to the next peer that serves the model, and a refusal for content does not count against the peer that gave it. When every peer that serves the model declined, the API answers **422** and says so; nothing a peer disliked about the request is passed on. The Peers view shows how many requests your own node refused, by category, and never their text.

### Model licenses

A model is under the license it declares: the `general.license` of its GGUF file, or the `license` of its model card. Nothing is inferred from a model's name. `server/license-terms.js` records, per license and never per model, whether sharing and paid serving are allowed, the conditions, and where the terms were read. Each model on your device is shown with that.

A model whose license forbids sharing is not offered to peers, whatever you choose. A model that declares no license, or one nobody has read, is unknown: it can still be shared for credit, marked "license unknown", and is never sold. `licenses.json` in the data directory states terms of your own; see the [operator's guide](docs/OPERATORS.md). The state the node pushes carries, for each model, `shareable` and `sellable`; `sellable` is true only when the license allows paid serving, and nothing is sold yet.

**Looking a license up.** MLX and vLLM serve a Hugging Face repository from the local cache, and the cache often holds the weights without the model card. For such a model the node asks Hugging Face what the card declares:

```
GET https://huggingface.co/api/models/<repository>/revision/<commit>?expand[]=cardData
```

- **What is sent:** the repository's name and the commit the cache holds, to huggingface.co, under the client name `sidecar`. No token is sent, even when one is in the environment or the Hugging Face cache, and nothing about you, your other models or your chats. This request, and the one for a conversion's base model below, are the only requests the node makes to an outside service about a model.
- **When:** once per repository and revision, in the background, two at a time; neither starting nor serving waits for it. The answer is kept in `model-facts.json` with the URL read, the revision and the time, and is not asked for again. A lookup that fails is kept with its reason and tried again after 15 minutes, then after twice as long each time, up to a week; a rate limit is waited out for as long as Hugging Face says.
- **Which license:** the one the card declared at the revision you hold, not what the repository says today. A gated repository answers like any other. A renamed one is read where Hugging Face redirects to, and a redirect to any other site is not followed. A private or deleted repository cannot be read, and its model stays unknown.
- **Conversions:** a re-upload such as an `mlx-community` conversion is under the license its own card declares, which is the converter's word. When that card declares a license and names `base_model`s (up to eight), each base's card is read to compare: from the local cache when it is there, otherwise with a second request to the same endpoint, at the revision you hold of the base or, when you hold none, at `main`, once, and kept like any other answer. If a base declares a license that permits otherwise, in sharing, paid serving or conditions, the model is marked conflicting and the stricter applies: per permission, forbidden beats unknown beats allowed, and the conditions of both hold. If every base agrees, that is shown as a confirmation; a base that states nothing or cannot be read leaves the license unconfirmed. When the conversion declares none, the model is unknown and its base is not asked about: a base's license is never taken in its place.
- **Turning it off:** untick **Look up licenses on Hugging Face** under Settings → General, set `license_lookup` to `false`, or start the node with `--no-license-lookup`. It stops base lookups too. What was already learned is kept.

A license looked up decides sharing and selling exactly as a declared one does, since it is the same card read from its publisher instead of from your disk. The details pane of each model says what was checked: where its license was read (the model file, Ollama, the card in the local cache, the model's page on Hugging Face with the date it was checked, or your `licenses.json`, which always wins over everything, a base's conflict included), a source that was read and states no license, a lookup that failed with its reason and when it is tried again, or why nothing was looked up (lookups are off, the model is not from Hugging Face, or its engine runs on another machine). The state carries the same as `license.provenance` (`status`, `source`, `url`, `checked_at`, `failure`, `retry_at`, `reason`) and the comparison with the base as `license.base_check` (`verdict` and each base's own license and provenance).

### Finding and reaching peers

No server of Sidecar's own is involved. A node learns where other nodes are in four ways that do not depend on each other, so no one kind of server has to be up:

- **Remembered peers.** A node keeps the addresses of the peers it has connected to in `peers.json` in its data directory (256 at most, each for 30 days after it was last met) and dials them when it starts, before it asks anyone else. Nodes that have met find each other again with every server below gone, as long as their addresses still hold.
- **Peer exchange.** Connected peers tell each other whom else they are connected to, so one connection leads to the rest of the network. A node passes on only addresses it is connected through itself, takes 16 addresses per message and lets one peer start 64 dials over the life of a connection, and remembers an address only once the peer it was told about has authenticated there.
- **Nostr relays** are a bulletin board. Every two minutes, and whenever its address changes, a node posts its network address there as a signed note that expires after five minutes, and reads the notes of the others. The defaults are nine public relays run by different people (`nos.lol`, `relay.primal.net`, `relay.snort.social`, `nostr.mom`, `offchain.pub`, `relay.nostr.net`, `nostr.bitcoiner.social`, `relay.ditto.pub`, `relay.nostr.wirednet.jp`); any Nostr relay works, including [one you run](https://github.com/hoytech/strfry). Every relay is used independently of the others, so two nodes meet this way if they share one relay that works.
- **The BitTorrent DHT** has millions of nodes and no operator. A node announces the UDP port of its DHT socket under a key all Sidecar nodes share, and a node that finds that port there asks it for the same signed note. The DHT is entered through `dht_bootstrap` (`dht.transmissionbt.com:6881` and `dht.libtorrent.org:25401` by default), which only make the introduction: if both are down, a node that is starting cannot enter the DHT. The limit of this way: the note is fetched from the announcing node itself, so only a node whose DHT port strangers can reach is found through the DHT. A node behind a home router usually is not, unless that port is forwarded to it; it still finds the nodes that are, and learns of the rest from them through peer exchange.

Emptying `nostr_relays` or `dht_bootstrap` turns that way off. A private network can run on remembered peers and peer exchange alone: let each new node meet one member once, through a relay you run or a DHT of your own, and then empty both lists.

Connecting is a separate matter, and it does still lean on servers:

- **iroh relays** help two nodes punch through their routers to a direct connection, and carry the traffic, encrypted end to end, for as long as that fails. The defaults are the four public relays of iroh's makers (`*.relay.n0.iroh.link`); you can run [your own](https://github.com/n0-computer/iroh/tree/main/iroh-relay). With none, a node connects only to peers it can reach directly, such as those on the same network or with a public address. Two nodes that are both behind routers need a relay they share to connect at all, however they found each other.

A node listens on two UDP ports that follow from its identity and so stay the same from one run to the next: one for connections and one for the DHT. They are what a peer remembers and what you would forward on a router; the node prints both when it starts. If another program holds one of them, the node takes any free port for that run.

Whoever connects is then authenticated by its peer identity, below; an address proves nothing by itself, wherever it came from. That does not stop someone from running many nodes, so a flood of real but useless nodes can still crowd the list of remembered peers.

### Private groups

A node can also be in private groups: invite-only networks of named peers, such as friends, a team or a company, with no server of their own. A group is two things:

- **A secret** of 32 random bytes. The place members announce themselves at (a Nostr `d` tag and a DHT key) and the key that seals their announcements (AES-GCM) both follow from it, and each node announces under a Nostr key of its own for each group. Without the secret, a group's announcements cannot be read or linked to the public network or to each other.
- **A roster**: the peer IDs of its members, signed by the node that created the group, its owner. A peer is a member only if its authenticated peer ID is on the newest roster your node holds; knowing the secret lets nobody in.

To invite someone, they send you their peer ID (Settings, Groups); you make an invite for it, which adds them to the roster, and send them the invite. It holds the group's name, its secret, your public key and the roster, and no private key: whoever holds it can neither join as anyone else nor change who is in the group. Only the owner changes the roster. Members pass the newest roster to each other when they meet. Removing a member takes effect at once on your node: it is served nothing more and let go. Other members stop serving it as soon as the new roster reaches them, and the removed node leaves the group when it reads it.

A node can be in the public network and in groups at once, or, with `public_network` off, in its groups alone: it then announces itself only on its groups' channels and closes every connection from a peer that is not a member, once that peer has said who it is. Models are shared separately: `shared_models` for the public network, and a list per group. Each peer is offered the models shared with the groups it is in with you, plus your public ones while you are public, and nothing else; a request for any other model is refused before an engine sees it. Peer exchange and receipts follow the same lines: your node introduces two peers, or passes on a receipt naming a peer, only when they are in a group together or both are outside all of your groups. Credit works as everywhere else.

Limits: a removed member keeps the secret, so it can still read the group's announcements and learn members' addresses, though every member that has the new roster refuses it. A member that was offline when someone was removed serves them until it meets another member. The owner's identity key is the group's: if it is lost, nobody can change the roster again. Within a group, members see each other's receipts and nicknames as on the public network. Groups are kept in `groups.json` in the data directory, readable only by you, since it holds the secrets.

### Peer identity

Each node generates an ECDSA key pair on first run and keeps it in its data directory, readable only by you. The peer ID is derived from the public key, and every protocol message is signed, so a peer cannot spend another peer's credit, and a receipt needs both peers' keys. Creating a fresh identity is free, and identities can sign receipts for each other at no cost; such receipts are stored and shown, and earn nothing with anyone they did not serve.

## Payments (optional)

Payments are off. Credit earned by serving stays the way peers trade, and nothing about it changes when payments are on. They add one thing: a node that has no credit left with a provider can buy some from that provider, in USDC on Base, straight from its own wallet to the provider's. None of this is legal or tax advice; read the [operator's guide](docs/OPERATORS.md) first.

Payments have their own view, **Wallet**, which says plainly whether they are on. It holds two switches, and they are separate: **accept payments** (sell credit) and **pay automatically** (buy it). Neither can be turned on until you have accepted the disclosure the page shows, and a switch shows on only once the node says it is; the node stores which text you accepted and when, and asks again when the text changes.

**How a payment goes.** A request that would pass a peer's credit line is refused, as always. A provider that accepts payments first sends the peer standard [x402](https://docs.x402.org) terms (`exact` scheme, an EIP-3009 transfer authorization): so many credits, at its price in USDC per 1,000 credits, to its address, with a signed binding that shows the address belongs to that peer. A node that pays automatically asks every other provider first, and pays only if nobody answers without payment and the terms are within its limits. It signs, the provider's facilitator submits the transfer, the provider records the credit once the transfer has settled, and the node asks again.

- **How much is asked.** Enough for the request in hand four times over, and at least `payment_min_sale`. What is bought pays first for what the peer was already served, so a peer you extend credit to is served first and pays afterwards, a little at a time; one you extend none buys a little ahead.
- **The buyer's limits.** A maximum price per 1,000 credits, a cap per payment, a cap per 24 hours, one network and one token, the wallet's balance, and the sanctions list. Past any of them nothing is signed. A provider that was paid and still refuses for lack of credit is not paid again until the node restarts.
- **What bought credit is.** Credit with that one provider, for models whose license allows paid serving. It is recorded apart from credit earned by serving, is never standing and is on no leaderboard, and cannot be moved to another peer or turned back into money. A payment buys credit, not a particular answer: the content check applies to paid requests as to any other.
- **Licenses.** A model is priced in money only when its license is known to allow paid serving. Any other is still served for credit.
- **Finality.** A transfer cannot be reversed. A payment whose answer was lost is asked about again when the two nodes next connect, and the provider answers from its journal, so it is neither lost nor made twice. A provider notes each payment in its journal before it has it settled; one that stops in between looks the transfer up on the chain when it is back, which needs an RPC server.
- **Checking the provider.** With an RPC server set, your node checks on the chain that the transaction the provider reports really used your authorization, before it calls the payment final. Without one it records the payment as unconfirmed, and the page says so.

**The wallet.** Each node has one, created on your machine the first time a switch is on, its key in `wallet.json` in the data directory, readable only by you. It is a hot wallet for small amounts: whoever can read the data directory can spend it, and losing the directory loses the funds. The Wallet view shows its address, its balance, what you have spent and earned, the latest payments, and an export of every payment as CSV. It shows the recovery key only after you confirm.

**Who settles.** A facilitator is a service that checks a payment, submits it and pays the gas. The project runs none, and none is set by default: you name one by URL, or let your node submit transfers itself through your RPC server, from its own wallet, which then needs ETH for gas. Settling by yourself screens nobody beyond the address list on your machine.

**The address list.** Before paying and before accepting a payment, your node checks the other wallet against the addresses on the US Treasury's [SDN list](https://www.treasury.gov/ofac/downloads/sdn.xml) and your own `sanctions.txt` in the data directory (one address per line, read at start). While payments are on it fetches the Treasury's list from `sanctions_list_url` when it starts and once a day, into `sanctions-ofac.txt`. When a fetch fails, the copy fetched before and the dated one that ships in `server/ofac-snapshot.txt` stay in force, and the page says so.

What the project does not do: it holds nobody's funds or keys, routes no payment, takes no fee, and operates no facilitator. USDC is booked at one US dollar.

## Settings

Edit these in the app, or pass them when starting a node. In the app, Settings is split into General, Engines, Sharing, Using peers, Groups and Advanced (credit caps and the ways of finding peers); payment settings are in the Wallet view. They are saved in `settings.json` in the data directory (`~/.sidecar`, or the app's own folder for the desktop app).

| Setting | Option | Default | Description |
|---|---|---|---|
| `nickname` | `--nickname` | (empty) | Your display name, visible to peers (24 characters at most) |
| `engines` | `--engine` | none | Base URLs of your inference servers |
| `refuse_threshold` | `--refuse-threshold=<n>` | `-2048` | How far below zero a peer's balance may go with nothing behind it; without its sign, the credit a newcomer gets, which is how the page shows it ("How far a new peer may go into debt"). Requests in flight count at their worst case |
| `unconfirmed_credit_cap` | `--unconfirmed-credit-cap` | `2048` | Most extra credit a peer gets at a time for work it did for others, which your node knows only from receipts; `0` honors only what a peer did for you |
| `newcomer_budget` | `--newcomer-budget` | `16384` | Most all peers together may owe you with nothing behind it; past it, newcomers get no credit. Not below the credit one newcomer gets |
| `max_tokens` | `--max-tokens` | `2048` | Most tokens one peer request may generate |
| `max_concurrent` | `--max-concurrent` | `4` | Most peer requests served at once |
| `license_lookup` | `--no-license-lookup` | `true` | For a model from Hugging Face whose card is not on this device, ask huggingface.co once what license its repository declares, and for a conversion what its base model's card declares; only repository names and revisions are sent |
| `moderation_model` | `--moderation-model` | (empty) | Name of a safety model one of your engines serves, asked about every peer request; while it cannot answer, peer requests are refused |
| `peer_images` | `--peer-images` | `false` | Serve peers' requests that carry images. The built-in content check reads text only; turn this on only with a safety model that looks at images. Your own requests may carry images either way |
| `price_floor` | `--price-floor` | `1` | Lowest price asked for a model, as a multiple of its default price |
| `price_ceiling` | `--price-ceiling` | `4` | Highest price demand may push a model to, as a multiple of its default price; not below `price_floor` |
| `max_price` | `--max-price` | `4` | Most you pay a peer, as a multiple of what the other peers serving the same exact model typically ask, or of the model's default price where it is the only one; a peer that asks more is skipped |
| `max_price_credits` | `--max-price-credits` | `256` | Most you pay a peer in credits per token, whatever the model and whatever the peer claims about it |
| `public_network` | `--no-public-network` | `true` | Be in the public network as well as in your private groups; off, announce only to your groups and refuse every peer that is not a member |
| `spot_check_every` | `--spot-check-every` | `50` | About one spot check per this many requests to the network for a model; `0` for none. Each check is billed like a request |
| `spot_checks_per_minute` | (none) | `2` | Most spot checks started in any minute, from 0 to 60 |
| `nostr_relays` | `--nostr-relays` | nine public Nostr relays | Nostr relays (`ws` or `wss` URLs) where nodes find each other; empty to use none |
| `dht_bootstrap` | `--dht-bootstrap` | two public entry points | Entry points to the BitTorrent DHT (`host:port`, IPv4), where nodes also find each other; empty to stay out of the DHT |
| `iroh_relays` | `--iroh-relays` | iroh's four public relays | iroh relays (`http` or `https` URLs) that help nodes connect |
| `accept_payments` | (none; the page, after its disclosure) | `false` | Sell credit to a peer that has none left, for models whose license allows paid serving |
| `payment_price` | `--payment-price` | none | What 1,000 credits cost, in base units of the token (USDC: `1000000` is one dollar). Required to accept payments. The page proposes `1000`: one dollar per million tokens of a model priced at one credit per token |
| `payment_min_sale` | (none) | `10000` | The least a peer is asked to pay at a time, in base units |
| `payment_facilitator` | `--payment-facilitator` | none | Who settles what you are paid: an x402 facilitator's URL, or `self`. Required to accept payments |
| `payment_pay_to`, `payment_pay_to_signature` | (none; the page) | (empty) | An address to be paid at instead of the node's wallet, and that wallet's signature of the statement the page shows |
| `payment_network`, `payment_asset` | (none; the page) | Base (`eip155:8453`) and its USDC | The chain and token of payments, both ways. The page also offers Base Sepolia, for testing |
| `payment_rpc_url` | (none; the page) | (empty) | JSON-RPC server of that chain: for the balance, for checking payments made, for looking up a payment that was interrupted, and for settling by yourself. Never shown again in full |
| `sanctions_list_url` | (none; the page) | the US Treasury's SDN list | Where the list of sanctioned wallet addresses is fetched from while payments are on; empty to never fetch |
| `pay_automatically` | (none; the page, after its disclosure) | `false` | Buy credit from a provider that refuses for lack of it |
| `payment_max_price` | `--payment-max-price` | `2000` | Most paid for 1,000 credits, in base units |
| `payment_max_per_payment` | `--payment-max-per-payment` | `100000` | Most paid at a time, in base units (ten cents) |
| `payment_max_per_day` | `--payment-max-per-day` | `1000000` | Most paid in any 24 hours, in base units (one dollar) |
| `shared_models` | `--share` (repeat it), the Models list or `PUT /api/settings` | none | Names of your models, as their engines report them, that are offered to peers (256 at most). Every other model is private |
| `share_when_idle` | (none; desktop app) | `false` | Serve peers only once keyboard and mouse have been untouched for `idle_minutes` |
| `idle_minutes` | (none; desktop app) | `10` | Minutes away before peers are served, when `share_when_idle` is on |
| `share_on_ac_only` | (none; desktop app) | `false` | Serve peers only while the machine is not on its battery |
| `start_at_login` | (none; installed desktop app on macOS and Windows) | `false` | Start the app at login, in the menu bar or tray |
| `auto_update` | (none; installed desktop app) | `true` | Look for a new version at every launch |
| `own_machines` | (none; the page) | none | Peer ids of your other machines, added by pairing. Only these may use this machine in a cluster, or be used by it |
| `cluster_helper` | (none; the page) | `false` | Lend this machine's memory to a model one of your machines runs. Needs `cluster_interface` and `cluster_network_trusted` |
| `cluster_interface` | (none; the page) | (empty) | The address of the interface a helper's tunnel listens on; never every interface at once |
| `cluster_network_trusted` | (none; the page) | `false` | You confirm that the network between your machines is trusted |
| `cluster_helpers`, `cluster_model` | (none; the page) | none | As the main machine: which of your machines help, and the full path of the GGUF file to run |

`npm start -- --help` lists the remaining options (`--port`, `--host`, `--data-dir`).

Earlier versions shared every model except those in `private_models`. A settings file that still has that list keeps its meaning once: the first time the node starts and has asked its engines, every model they list that is not in the old list is put in `shared_models`, the file is rewritten without `private_models`, and one line in the log says how many models stay shared. A model that appears later is private. An engine that cannot be reached at that first start contributes no models, so its models end up private; share them again in the Models list.

The data directory also holds the identity key, the ledger (`ledger.json`), the receipts (`receipts.jsonl`) and what was read of your model files (`model-facts.json`: headers, hashes, what each model can do, and the licenses looked up on Hugging Face; delete it and it is worked out again). Two more files in it are yours to write, and are read when the node starts: `blocked-terms.txt`, words and phrases the content check refuses (one per line, `#` for comments), and `licenses.json`, the license terms you hold for your models.

The data directory also holds the identity key, the ledger (`ledger.json`), the receipts (`receipts.jsonl`), your private groups (`groups.json`), what spot checks found (`spot-checks.json`) and, once payments were ever switched on, the wallet's key (`wallet.json`), the payment records (`payments.jsonl`) and the disclosure you accepted (`payment-disclosure.json`). Three more files in it are yours to write, and are read when the node starts: `blocked-terms.txt`, words and phrases the content check refuses (one per line, `#` for comments), `licenses.json`, the license terms you hold for your models, and `sanctions.txt`, wallet addresses your node neither pays nor accepts payment from.

## Operators

If you serve other people, read the [operator's guide](docs/OPERATORS.md): what a peer can see, what the content check does and does not do, what to do about illegal content, model licenses, and what taking or making payments makes you responsible for.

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

`npm run test:install` is kept apart because it needs Docker and the network. It installs from this working tree into Debian and Alpine containers, as root and as a user, starts the installed node, boots systemd in a container to run the service inside its sandbox, and removes everything again. The launchd agent is checked with `plutil` and never loaded.

`npm run test:starter` needs Docker and the network too. It pulls the `ollama/ollama` image, has a node start, use and stop a real Ollama inside a container, cancels a download, downloads `smollm2:135m` (271 MB, twice) through the page, chats with it, and compares the starter list with Ollama's registry. `npm test` covers the rest on the machine it runs on: what the starter finds installed, what it refuses, and what the page offers without Ollama.

## License & disclaimer

This software is provided "as is", without warranty of any kind, express or implied, including but not limited to the warranties of merchantability, fitness for a particular purpose, and noninfringement. In no event shall the authors or copyright holders be liable for any claim, damages, or other liability, whether in an action of contract, tort, or otherwise, arising from, out of, or in connection with the software or the use or other dealings in the software. Users are responsible for complying with the licenses of any models they use.

By using Sidecar, you acknowledge that:
- Your node posts its IP addresses on public Nostr relays and announces itself in the BitTorrent DHT, where peers and anyone else can read them, and the peers you connect to pass your address on to their peers
- A prompt answered by a peer is read by that peer's machine
- Every request a peer answers for you, or you for a peer, leaves a signed receipt that travels across the network: who served whom, how much, on which model and when
- Model inference results are not guaranteed to be accurate or safe
- The authors are not responsible for any content generated or transmitted through this software
- You use this software entirely at your own risk
