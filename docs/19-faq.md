# Frequently Asked Questions

### Does µSwarm run models itself?
For single-machine models, µSwarm talks to OpenAI-compatible inference servers you run — including a **1-click managed `llama-server`** inside the app, `mlx_lm.server`, `vLLM`, `LM Studio`, `radiance`, or any other OpenAI-compatible endpoint. See [Engines & Model Formats](04-engines.md).

For models too large for one device, µSwarm's [Encrypted Pipeline Clusters](15-pipeline-cluster.md) run lightweight MLX / PyTorch stage workers across multiple machines (Mac + NVIDIA + AMD).

### Can my code use µSwarm as a drop-in OpenAI or Anthropic API?
Yes. Every node exposes `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/messages` (Anthropic), and `/v1/models` on localhost:
- **Desktop app:** `http://127.0.0.1:47600`
- **Headless CLI (`npm start`):** `http://127.0.0.1:8000`

No API key is required on localhost; pass any placeholder string to your SDK. See [Local API Reference](06-api.md).

### Who can see my prompts?
- **Local models:** Prompts never leave your machine.
- **Head-and-Tail Shielded pipeline clusters:** Embeddings and final sampling stay on your machine; remote helpers only execute middle transformer layers and never see raw prompts or output tokens.
- **Whole-model remote peers:** A peer answering a full request on its machine can see that prompt. Signed receipts shared on the network record only who served whom, how much, on which model, and when — never prompt or reply content.

### How does P2P model downloading work?
Under **Models → Discover**, you can search both the µSwarm P2P swarm and Hugging Face in one table. When you pull a model, µSwarm fetches verified shards from peers over encrypted QUIC whenever available and falls back automatically to **Hugging Face HTTPS**. Every file is verified against official LFS **SHA-256** checksums under a strict static-file allowlist (never pulling `.py` scripts or pickle checkpoints), and automatically seeds to the swarm once saved.

### Is µSwarm free? Do I need crypto?
Yes, it's free — **no crypto or wallet is needed**. Peers earn credits by serving models and spend credits when using other peers' models (`10,000` base units = `1` credit; credits are not money and have no cash value). Optional Base USDC top-ups and payouts live in the **Wallet** tab and are off by default. See [Credits & Pricing](09-economy.md) and [Optional USDC Wallet](10-payments.md).

### Why isn't my local model being shared?
Every local model starts **private** until you tick its **Sharing** box (or turn on **Share new models automatically** for models whose license explicitly permits sharing). A shared model reaches the public swarm only when:
1. Its license is known to allow public sharing (unknown licenses default to **Private Groups only**, unless you explicitly enable the public override in its General tab; licenses that forbid sharing are never offered).
2. It passes µSwarm's capability probe (`chat`, `completions`, or `embeddings`).

Check **Models → Needs attention** in the sidebar to see the exact reason for any model.

### Why was a chat refused for lack of credit?
Every peer serving that model would have had to extend more credit than your remaining line covers for the requested `max_tokens`. The chat offers a 1-click **Retry with N tokens** sized to your available credit. Share a model and leave your node running to earn more credit — or optionally enable auto-pay in **Wallet**.

### Why did a thinking model return no visible answer?
It used the entire **Max tokens** budget (`2048` by default) inside its reasoning trace. The chat flags this automatically with 1-click buttons to retry with `2×` tokens or with **Thinking** toggled off.

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [Reference](18-reference.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [Development](20-development.md) →
