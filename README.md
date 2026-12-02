<p align="center">
  <img src="sidecar.png" alt="Sidecar Banner" width="100%" />
</p>

# Sidecar: peer-to-peer inference over the engines you already run

**Documentation:** [docs](docs/README.md) · [API](docs/api.md) · [Settings](docs/settings.md) · [Operator's guide](docs/OPERATORS.md)

> **Experimental** — this project is under active development and not yet stable.

Sidecar connects your inference servers (vLLM, Ollama, llama-server, LM Studio, MLX) to a network of peers: you chat with any model on the network, and peers chat with yours. It runs no models itself. A chat is answered on your device when you have the model and by the best peer that serves it when you do not, paid for in credit that every node earns by serving and spends by asking, counted in credits and kept by no central keeper. A credit is a unit for counting work, 10,000 base units to a credit (the API, `settings.json` and receipts count base units); it is not money, has no cash value and is never cashed out. Your programs reach it through an OpenAI- and Anthropic-compatible API on localhost.

| | |
|---|---|
| ![Models on this device and on the network](docs/screenshots/models.png) | ![A thinking model answering in the chat](docs/screenshots/chat-thinking.png) |

## Documentation

**Read the [Sidecar docs](docs/README.md)**: getting started, how routing, credit and prices work, the local API, and every setting.

## Installation

Sidecar needs [Node.js](https://nodejs.org) 22 or newer, on macOS (Apple Silicon), Linux (x64 or arm64) or Windows (x64 or arm64).

```bash
git clone https://github.com/bradAGI/sidecar.git
cd sidecar
npm install
npm run desktop                                    # the desktop app
npm start -- --engine http://localhost:11434/v1    # or headless, with the page at http://localhost:8000
```

Docker, servers, Windows and a first model for a device with none are in [Getting started](docs/install.md) and [Run on a server](docs/server.md).

## Use it from your code

Point any OpenAI or Anthropic SDK at your node. No key is checked, but the SDKs want one.

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
reply = client.chat.completions.create(
    model="qwen2.5:0.5b",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(reply.choices[0].message.content)
```

The desktop app listens on port 47600 instead of 8000. To let friends use your node from elsewhere, give them [API keys](docs/api.md#api-keys). Tools, images, embeddings, streaming and Anthropic's `/v1/messages` are in the [API reference](docs/api.md).

## License & disclaimer

This software is provided "as is", without warranty of any kind, express or implied, including but not limited to the warranties of merchantability, fitness for a particular purpose, and noninfringement. In no event shall the authors or copyright holders be liable for any claim, damages, or other liability, whether in an action of contract, tort, or otherwise, arising from, out of, or in connection with the software or the use or other dealings in the software. Users are responsible for complying with the licenses of any models they use.

By using Sidecar, you acknowledge that:
- Your node posts its IP addresses on public Nostr relays and announces itself in the BitTorrent DHT, where peers and anyone else can read them, and the peers you connect to pass your address on to their peers
- A prompt answered by a peer is read by that peer's machine
- Every request a peer answers for you, or you for a peer, leaves a signed receipt that travels across the network: who served whom, how much, on which model and when
- Model inference results are not guaranteed to be accurate or safe
- The authors are not responsible for any content generated or transmitted through this software
- You use this software entirely at your own risk
