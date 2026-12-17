# Privacy Notice

µSwarm is open-source peer-to-peer software that runs locally on your own computer. The µSwarm project operates no central inference servers, collects no analytics, and sends no telemetry or crash reports.

## What leaves your device

Brand-new desktop installations start local-first (`public_network: false`, `license_lookup: false`), making no Nostr, Mainline DHT, or Hugging Face requests until you opt in during Welcome or in Settings (default `iroh_relays` remain configured on the iroh endpoint unless cleared in Settings). Headless CLI nodes (`uswarm start`) connect to the public discovery services below unless you turn them off in Settings or flags:

- **Nostr relays** (`nostr_relays`): used to publish and discover signed node connection announcements when `public_network` or a private group is active.
- **BitTorrent Mainline DHT** (`dht_bootstrap`): used for public peer discovery (announcing and finding public node endpoints) when `public_network` is enabled. Private groups never announce on the public Mainline DHT (they use encrypted Nostr announcements with hourly rotating tags instead). Disabled automatically in Relay-only mode (`privacy_relay_only`) or when `public_network` is off.
- **iroh relay servers** (`iroh_relays`): help peers connect across NAT/firewalls, and relay peer traffic when direct addresses are omitted in Relay-only mode. Relay servers see the IP address you connect from.
- **Hugging Face (`huggingface.co`)**: contacted when you browse or pull models in Get Models, or (when `license_lookup` is enabled) once per local model revision to read declared license metadata. If you configure an optional `hf_token` for gated repositories, it is sent only to `huggingface.co` (never to CDN download redirects, and never during license lookups); nothing about your chats is sent.
- **GitHub (`github.com`)**: contacted only when you check for app updates (`auto_update` is off by default) or install the managed `llama-server` / GPU Pool Python runtime.
- **Remote engines you configure (`engines`)**: if you add a non-localhost OpenAI-compatible engine URL, prompts routed to that engine are sent to that server.

## What other peers see

- **Prompts and replies:**
  - **Local model:** stays on your device.
  - **Single remote peer** or **GPU Pool All-Cloud mode (`pipeline_all_cloud`)**: the remote peer(s) running the model receive your full prompt, prior conversation turns, and generated replies in plain text.
  - **GPU Pool Split processing (Head + Tail, `pipeline_shielded`)**: opening and closing layers run on your device so remote helpers receive intermediate hidden-state activations rather than raw text directly. Helpers can still reconstruct text from intermediate activations (this is not cryptographic encryption) — run the full model locally or on trusted devices you own for sensitive prompts.
  - **Chat prompt redaction:** applies only in the µSwarm Chat UI (not raw `/v1/*` API calls from external tools).
- **IP address and nickname:** connected peers see your IP address and nickname by default. Turning on **Relay-only mode (`privacy_relay_only`)** omits direct IP addresses from announcements and dials, disables Mainline DHT, and hides your nickname from peers on a best-effort basis (relay servers still see your IP address, and iroh's underlying transport does not guarantee suppression of direct path upgrades if a peer already has a direct address).
- **Signed receipts:** every billed peer inference request produces a receipt signed by both peers (`provider`, `consumer`, `model_id`, token counts, rate, timestamp) that nodes gossip to calculate Swarm Points and Swarm Ratios. Receipts never contain prompt or reply text.

## What stays on your device

Your identity key (`identity.json`), settings (`settings.json`), Swarm Points ledger (`ledger.json`), receipts (`receipts.jsonl`), and API keys (`api-keys.json`) stay in the node's data folder on your computer. Chat conversations are stored in the browser or Electron window's `localStorage` on your device (unencrypted at rest by default; use **Clear chat** or clear site storage to erase them). Uninstalling the app leaves the data folder in place; delete it manually to erase all local state.

See [TERMS.md](TERMS.md), [Operator's guide](docs/13-operators.md), and [Settings](docs/16-settings.md) for every privacy toggle.
