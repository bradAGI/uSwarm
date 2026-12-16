# Frequently Asked Questions

## Using µSwarm

### Does µSwarm run models itself?
No. A node talks to OpenAI-compatible inference servers ("engines"): the managed `llama-server` the app can install for you, Ollama, `mlx_lm.server`, vLLM, LM Studio, radiance, or any other OpenAI-compatible endpoint. See [Engines & Model Formats](04-engines.md).

For a model too large for one device, there are two ways to spread it across machines: a [GPU Pool](15-pipeline-cluster.md) splits it by layers across Apple, NVIDIA and AMD GPUs, and a [Cluster](14-cluster.md) runs one GGUF model across your own machines with llama.cpp's RPC.

### Can my code use µSwarm as a drop-in OpenAI or Anthropic API?
Yes. Every node answers `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/messages` (Anthropic) and `/v1/models`:
- desktop app: `http://127.0.0.1:47600`
- headless node (`npm start` or `uswarm start`): `http://127.0.0.1:8000`

On this machine no key is needed; give your SDK any placeholder. To let another program or person in, open the keyed listener (`api_listen`) and give them an [API key](06-api.md#api-keys). See [Local API](06-api.md).

### How do I get a model?
Open **Get Models**. It searches peers, the magnet index and Hugging Face. A download comes from peers over QUIC when one shares the files, through BitTorrent, or from Hugging Face over HTTPS, and only static files are taken, never `.py` scripts or pickle weights. What is checked:
- from Hugging Face: each LFS file by its SHA-256;
- from peers: every piece and every whole file by SHA-256;
- through BitTorrent: each file against Hugging Face's digests at the pinned commit, LFS files by SHA-256 and others by git blob id;
- a pasted magnet that names no repository: only BitTorrent's piece hashes, so it is reported `verified: null`.

## Privacy

### Who can see my prompts?
- **Local models:** nobody; prompts never leave your machine.
- **A peer that answers the whole request** sees that prompt and its reply.
- **A GPU Pool (split processing):** your machine runs the opening and closing layers so helpers receive intermediate activations rather than plaintext directly, **but a motivated helper can still reconstruct most or all of the prompt and reply from those activations**. Use only helpers you trust (or a local model, locked with the per-chat trust scope) when prompts must stay confidential. In All-Cloud mode (`pipeline_all_cloud`), every layer runs remotely and helpers receive prompts directly.
- **Relay-only mode (`privacy_relay_only`):** hides your IP address and nickname from peers, not message content.
- **Receipts** record who served whom, how much, on which model and when; never prompt or reply text.

## Credit

### Is µSwarm free? Do I need crypto?
Yes — µSwarm is 100% free and has no cryptocurrency, wallet, or payments. You earn **Swarm Points** by serving peers and use them by asking theirs, tracked as your **Swarm Ratio** (`shared ÷ used`). Swarm Points are non-monetary ratio units only: they are not money, have no cash value, and cannot be bought, transferred, or cashed out ([Economy](10-economy.md)).

### Why was a chat refused for lack of Swarm Points?
Every peer serving the model would have had to extend more Swarm Points than you have left there for the `max_tokens` you asked. The chat offers **Retry with N tokens**, sized to what fits. Share a model or lend your GPU to build your swarm ratio, or chat with models on your own device or in a private group.

## Troubleshooting

### Why isn't my local model being shared?
Every local model is private until you tick its **Sharing** box, or turn on **Share new open-license models automatically**. To reach anyone, a model must also answer the capability probe (`chat`, `completions` or `embeddings`) and have a license that does not forbid sharing. To reach the public network, its license must be known to allow sharing; an unknown license reaches only your private groups unless you turn on the public override in its General tab, and a license that forbids sharing is never offered.

The **⚠ Needs attention** filter in the Library, flagged by the badge on Library in the sidebar, gives each model's reason.

### Why did a thinking model return no visible answer?
It spent the whole **Max tokens** budget (2,048 by default) on its reasoning. The chat says so and offers to retry with twice the tokens or without thinking.

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [Reference](18-reference.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [Development](20-development.md) →
