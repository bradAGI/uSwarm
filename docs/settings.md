# Settings

Edit these in the app, or pass them when starting a node. In the app, Settings is split into General, Engines, Sharing, Using peers, Groups and Advanced (credit caps and the ways of finding peers); payment settings are in the Wallet view. They are saved in `settings.json` in the data directory (`~/.sidecar`, or the app's own folder for the desktop app).

| Setting | Option | Default | Description |
|---|---|---|---|
| `nickname` | `--nickname` | (empty) | Your display name, visible to peers (24 characters at most) |
| `engines` | `--engine` | none | Base URLs of your inference servers |
| `engine_keys` | `SIDECAR_ENGINE_KEYS="<url>=<key> ..."` in the environment, Settings, Engines, or `PUT /api/settings` | none | Bearer keys of the engines that need one, by engine URL; each must be one of `engines` and is sent to that engine only. A change names only the keys it sets, and `""` for those it removes: `{"engine_keys": {"https://engine.example/v1": "<key>"}}`. Taking an engine off `engines` forgets its key. Keys are stored in `settings.json`, readable by its owner only, and never shown back: the state says only whether each engine has one (`has_key`) |
| `refuse_threshold` | `--refuse-threshold=<n>` | `-2048` | How far below zero a peer's balance may go with nothing behind it; without its sign, the credit a newcomer gets, which is how the page shows it ("How far a new peer may go into debt"). Requests in flight count at their worst case |
| `unconfirmed_credit_cap` | `--unconfirmed-credit-cap` | `2048` | Most extra credit a peer gets at a time for work it did for others, which your node knows only from receipts; `0` honors only what a peer did for you |
| `newcomer_budget` | `--newcomer-budget` | `16384` | Most all peers together may owe you with nothing behind it; past it, newcomers get no credit. Not below the credit one newcomer gets |
| `max_tokens` | `--max-tokens` | `2048` | Most tokens one peer request may generate |
| `max_concurrent` | `--max-concurrent` | `4` | Most peer requests served at once |
| `license_lookup` | `--no-license-lookup` | `true` | For a model from Hugging Face whose card is not on this device, ask huggingface.co once what license its repository declares, and for a conversion what its base model's card declares; only repository names and revisions are sent |
| `moderation_model` | `--moderation-model` | (empty) | Name of a safety model one of your engines serves, asked about every peer request; while it cannot answer, peer requests are refused |
| `peer_images` | `--peer-images` | `false` | Serve peers' requests that carry images. The built-in content check reads text only; turn this on only with a safety model that looks at images. Your own requests may carry images either way |
| `model_prices` | The model's Pricing tab in the Models view, or `PUT /api/settings` | none | Your base price for a model, by the name its engine reports, in whole credits per million tokens read (`input`) and written (`output`), in place of the price its size suggests: `{"model_prices": {"llama3.3:70b": {"input": 17500000, "output": 70000000}}}`. Either part may be left out and is then the suggested one. Demand still moves both between `price_floor` and `price_ceiling` times this price. A peer that holds no copy of the model and sees no one else serving it pays at most `max_price` times the price suggested for the size you advertise (a gigabyte's when unknown), so for a model of unknown size state its size (`model_sizes`) rather than only a high price |
| `model_sizes` | The model's Pricing tab in the Models view (in GB), or `PUT /api/settings` (in bytes) | none | The size of a model's weights in bytes, by the name its engine reports, for a model whose size the node cannot read, such as one behind an engine on another machine: `{"model_sizes": {"llama3.3:70b": 66000000000}}`. The suggested price follows from it, and peers are sent it as the model's size, which is your claim and nothing checks it. It is used only while no size can be read: a size read from the weights, or reported by the engine, always wins, and the statement stays in the file unused |
| `model_sources` | The model's General tab in the Models view, or `PUT /api/settings` | none | The Hugging Face repository a model's weights were converted from, by the name its engine reports, for a model whose own files say nothing of it, such as custom weights behind an engine on another machine: `{"model_sources": {"flashnext": "Qwen/Qwen3-0.6B"}}`. A repository id (`org/name`), not a URL. The model then joins that repository's listing here and on peers, which are sent it as your claim and nothing checks; it is still billed, receipted and spot-checked as its own model. A source the model declares always wins, and the statement stays in the file unused. It never gives the model a license: see [Model licenses](safety-and-licenses.md#model-licenses) |
| `price_floor` | `--price-floor` | `1` | Lowest price asked for a model, as a multiple of its base price (the one its size suggests, or yours from `model_prices`) |
| `price_ceiling` | `--price-ceiling` | `4` | Highest price demand may push a model to, as a multiple of its base price; not below `price_floor` |
| `max_price` | `--max-price` | `4` | Most you pay a peer, as a multiple of what the other peers serving the same exact model typically ask, or of the price the model's active size suggests where it is the only one; it holds for reading and for writing each by itself, and a peer that asks more is skipped |
| `max_price_per_million` | `--max-price-per-million` | `256000000` | Most you pay a peer in credits per million tokens, read or written, whatever the model and whatever the peer claims about it: 256 credits a token |
| `public_network` | `--no-public-network` | `true` | Be in the public network as well as in your private groups; off, announce only to your groups and refuse every peer that is not a member |
| `spot_check_every` | `--spot-check-every` | `50` | About one spot check per this many requests to the network for a model; `0` for none. Each check is billed like a request |
| `spot_checks_per_minute` | (none) | `2` | Most spot checks started in any minute, from 0 to 60 |
| `nostr_relays` | `--nostr-relays` | nine public Nostr relays | Nostr relays (`ws` or `wss` URLs) where nodes find each other; empty to use none |
| `dht_bootstrap` | `--dht-bootstrap` | two public entry points | Entry points to the BitTorrent DHT (`host:port`, IPv4), where nodes also find each other; empty to stay out of the DHT |
| `iroh_relays` | `--iroh-relays` | iroh's four public relays | iroh relays (`http` or `https` URLs) that help nodes connect |
| `accept_payments` | (none; the page, after its disclosure) | `false` | Sell credit to a peer that has none left, for models whose license allows paid serving |
| `payment_price` | `--payment-price` | none | What 1,000 credits cost, in base units of the token (USDC: `1000000` is one dollar). Required to accept payments. The page proposes `1000`: one dollar per million tokens of a model that asks 1,000,000 credits for them, a credit a token |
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
| `share_new_models` | `--share-new-models`, or Settings, Sharing | `false` | Share a model the first time an engine lists it, when its license is known to allow sharing; it is offered once it shows it can answer. A model whose license is not known, or one listed before, stays private. The node remembers the names its engines have listed, in `listed_models` beside the settings, so a model is new once and one you took back is not shared again |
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


The data directory also holds the identity key, the ledger (`ledger.json`), the receipts (`receipts.jsonl`), your private groups (`groups.json`), what spot checks found (`spot-checks.json`), how peers answered your requests and where demand left your prices (`network-memory.json`) and, once payments were ever switched on, the wallet's key (`wallet.json`), the payment records (`payments.jsonl`) and the disclosure you accepted (`payment-disclosure.json`). Three more files in it are yours to write, and are read when the node starts: `blocked-terms.txt`, words and phrases the content check refuses (one per line, `#` for comments), `licenses.json`, the license terms you hold for your models, and `sanctions.txt`, wallet addresses your node neither pays nor accepts payment from.
