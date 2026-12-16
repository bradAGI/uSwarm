# Privacy Notice

µSwarm is open-source peer-to-peer software that runs locally on your own computer. The µSwarm project operates no central inference servers, collects no analytics, and sends no telemetry or crash reports.

## What leaves your device by default

When you run a µSwarm node, it connects directly to third-party public services and other peers unless you turn them off in Settings:

- **Nostr relays** (`nostr_relays`): used to publish and discover signed node connection announcements.
- **BitTorrent Mainline DHT** (`dht_bootstrap`): used to discover peers and seed/download model files. Disabled automatically in Relay-only mode (`privacy_relay_only`).
- **iroh relay servers** (`iroh_relays`): help peers connect across NAT/firewalls, and carry all peer traffic when Relay-only mode is enabled.
- **Hugging Face (`huggingface.co`)**: contacted once per local model revision to read declared license metadata (`license_lookup`, which you can turn off in Settings → General), when you browse or pull models in Get Models, and to verify BitTorrent model file digests. License lookups send no Hugging Face token and nothing about your chats.
- **GitHub (`github.com`)**: contacted only when you check for app updates (`auto_update` is off by default) or install the managed `llama-server` / GPU Pool Python runtime.

## What other peers see

- **Prompts and replies:**
  - **Local model:** stays on your device.
  - **Single remote peer** or **GPU Pool All-Cloud mode (`pipeline_all_cloud`)**: the remote peer(s) running the model receive your full prompt, prior conversation turns, and generated replies in plain text.
  - **GPU Pool Shielded mode (`standard`, `enhanced`, `maximum`)**: opening and closing layers run on your device so remote helpers only receive intermediate hidden-state activations rather than raw text. This is a best-effort heuristic defense, not cryptographic encryption — run the full model locally for sensitive prompts.
- **IP address and nickname:** connected peers see your IP address and nickname unless **Relay-only mode (`privacy_relay_only`)** is turned on.
- **Signed receipts:** every billed peer inference request produces a receipt signed by both peers (`provider`, `consumer`, `model_id`, token counts, rate, timestamp) that nodes gossip to calculate Swarm Points and Swarm Ratios. Receipts never contain prompt or reply text.

## What stays on your device

Your identity key (`identity.json`), settings (`settings.json`), Swarm Points ledger (`ledger.json`), receipts (`receipts.jsonl`), API keys (`api-keys.json`), and browser chat history (`localStorage`) stay on your computer. Uninstalling the app leaves your data folder in place; delete it manually to erase all local state.

See [Operator's guide](docs/13-operators.md) and [Settings](docs/16-settings.md) for every privacy toggle.
