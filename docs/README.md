# Sidecar docs

Sidecar connects the inference servers you already run to a network of peers. These pages cover installing it, how it decides who answers, how credit works, and every setting.

## Overview

- **Bring your own engine** — Sidecar runs no models itself. It talks to any OpenAI-compatible server, so every model format your engine supports works
- **Pick any model** — models from your engines and models peers serve appear in one list; a chat is answered locally when you have the model, by a peer when you do not
- **A model is its exact weights** — two peers serve the same model only when they hold the same file, known by its fingerprint; nothing is guessed from a name
- **The best peer, chosen for you** — your node ranks the peers that serve a model by how they have treated your own requests (answers, speed, recent failures), by price and by credit standing, moves on when one is busy or drops out, and tells you who answered
- **Share what you choose** — every model is private until you share it, and one whose license forbids sharing, or that cannot chat, is never offered; a private model stays yours to chat with
- **A content check before strangers are served** — a built-in filter, your own blocked terms and, if you name one, a safety model judge every peer request before an engine reads it
- **One credit for the whole network** — answering any peer earns credit and asking any peer spends it, with no central keeper, blockchain or token: both sides sign a receipt for every request, and each node works out for itself, from the receipts, how much to honor
- **Posted prices** — every model has a price in credits per million tokens, to read and to write, suggested from the size of the weights it reads per token, set by its owner where they want another, and moved by demand within bounds you choose; both sides bill the price that was posted when the request was made, and you see what peers typically ask for the same model
- **Activity** — what your node earned and spent, by day, model and peer over the last 7, 30 or 90 days, in credits and, where payments are on, in USDC paid and received, worked out from the receipts and the payment journal it already keeps, and exported as CSV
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
| ![Chat in the dark theme](screenshots/chat-dark.png) | ![Connected peers](screenshots/peers.png) |

## Getting started

1. [Getting started](install.md): install, start the app, a terminal node or Docker, get a first model, run in the background, installers and updates
2. [Engines and model formats](engines.md): which inference servers work and how to connect them
3. [Run on a server](server.md): the installer, its service, reaching a remote node, Windows

## Diving deeper

- [How it works](how-it-works.md): the path of a request, what counts as the same model, the chat
- [Choosing a peer and checking it](choosing-peers.md): how a provider is ranked, warm and cold models, spot checks
- [Credit, prices and demand](economy.md): receipts, standing and credit lines, prices, billing, activity, what the network wants
- [Content check and model licenses](safety-and-licenses.md): what is checked before a peer is served, and how licenses are read and looked up
- [Finding peers, groups and identity](network.md): discovery, relays, private groups, peer keys
- [Payments (optional)](payments.md): buying and selling credit with USDC over x402
- [Run a big model across your own machines](cluster.md): llama.cpp RPC clusters, and their security
- [Encrypted cross-vendor pipeline clusters](pipeline-cluster.md): pooling Apple MLX, NVIDIA CUDA, and AMD ROCm GPUs with pinned TLS 1.3, Head-and-Tail Shielded privacy, speculative decoding, and continuous batching

## Reference

- [Local API](api.md): the OpenAI and Anthropic routes, their fields, limits and errors
- [Settings](settings.md): every setting, its option and default, and what the data directory holds
- [Operator's guide](OPERATORS.md): if you serve other people, read it: what a peer can see, what the content check does and does not do, what to do about illegal content, model licenses, and what taking or making payments makes you responsible for
- [Development](development.md): project structure and the test suites

## FAQ

- [Frequently asked questions](faq.md)
