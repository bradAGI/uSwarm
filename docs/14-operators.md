# Running a µSwarm node

Read this before serving others. It is not legal advice, and laws differ by country.

## Who sees what

- **The peer that answers a request** reads the prompt and reply in plain text.
- **Every peer you connect to** sees your IP address, and your announcements carry it and your nickname, unless relay-only mode (`privacy_relay_only`) is on.
- **The whole network** can learn who served whom, how much, on which model and when, never the text: receipts both peers sign are passed on. Yours are in `receipts.jsonl`.

## What you share

Every model is private until you share it (Library, or `--share <name>`). The public network gets only models whose license is known to allow sharing; others reach only your groups unless you override that per model, at your own risk.

Sharing a model also shares its files: with `share_model_files` (on by default) peers can download the weights of models you share, and with `seed_models_dir` (on by default) files in your models folder are seeded even when no engine loads them. Redistributing weights is not serving them; check the license allows both.

## Credit and its limits

Each node honors work done for it or for a peer that served it, plus a small allowance for strangers. Known limits:

- Credit reaches two hops, no further.
- All the identities behind one real peer together draw no more from you than that peer's service carries, but each new identity also gets `newcomer_credit`, within `newcomer_credit_budget`.
- The same work can briefly be spent with several nodes; `receipt_credit_cap` bounds what each honors.
- An asker can refuse to sign a receipt; after three in a row your node stops serving it.

Some peers are served past their credit:

- **Idle seeding, on by default.** While your node serves nothing, any public peer is served whatever its credit; peers that share models or lend a public GPU are, even while you are busy. `max_concurrent` and the content check still apply, and models sold while payments are on are excluded. Turn it off with `idle_seeding`.
- **Your groups and paired machines** have no credit limit.

## The content check

Your node checks all the text of a request from a peer or an API key's holder before an engine reads it; your own requests are not checked. It uses a built-in word filter against sexual content involving minors, your `blocked-terms.txt`, and optionally a safety model named in `moderation_model`; if that model is missing or unclear, peer requests are refused. Refusals are not billed and are counted, never stored or logged.

**Images are not inspected.** Peer and key requests with images are refused unless `peer_images` is on; turn it on only if your safety model reads images.

The check lowers risk and guarantees nothing: the word filter is English only, misses rewording and refuses some harmless requests; a safety model also errs.

## If you believe you have encountered illegal content

- Do not copy, save or forward it, or keep anything beyond what the software keeps.
- In the United States, report to NCMEC's CyberTipline: https://report.cybertip.org/ or 1-800-843-5678.
- INHOPE lists other countries' hotlines: https://www.inhope.org/
- Whether an individual operator has a legal duty to report is unsettled.

## API keys

A key lets someone use your engines, then peers on your credit, within its limits, never your wallet. The keyed listener does not encrypt; put TLS in front of it ([Run on a server](13-server.md#letting-others-use-your-node)). Revoke a key that leaks.

## Clusters and GPU Pools

A cluster's tunnel to llama.cpp's `rpc-server` is authenticated but not encrypted: use it only on a network you trust. Pairing gives a machine unlimited free service from yours, so forget one you no longer own.

With `pipeline_public_helper` on, any public peer may run GPU Pool layers on your GPU, one session at a time. Shielded helpers never see the text but see activations, which can in principle be inverted; all-cloud mode (`pipeline_all_cloud`) turns shielding off, so helpers see the tokens. The direct tensor lane listens on every interface, behind TLS with a pinned server certificate and a token ([GPU Pool](16-pipeline-cluster.md#privacy)).

## Private groups

A group serves its models only to peers on the roster you sign. A removed member keeps the group's secret and can still learn members' addresses; a member offline at the removal serves them until it hears; lose your identity key and nobody can change the roster again.

## Spot checks

Your node sometimes compares a provider's answer with another copy and stops asking one that answers like other weights. Each probe is billed. A peer that relays probes to a real copy passes.

## Model licenses

µSwarm reads the license a model declares, never its name. The verdict can be wrong, and you remain responsible; `licenses.json` states your own terms ([Model licenses](12-safety-and-licenses.md#model-licenses)).

## Payments

Optional and off; the project holds no key or funds and takes no fee ([Payments](11-payments.md)).

- **Disclosure.** Neither switch works until you accept the disclosure in the page (or `POST /api/payments/disclosure`).
- **Finality.** A transfer cannot be reversed. Keep the limits small.
- **Hot wallet.** The key is in `wallet.json`: whoever reads it can spend the wallet, and losing it loses the funds. Keep small amounts there, or be paid at another wallet.
- **Taxes.** What you earn is generally taxable; keep the page's CSV export.
- **Sanctions.** You are responsible for whom you transact with. Your node checks the other wallet against your `sanctions.txt`, a bundled snapshot of the US Treasury's SDN addresses, and the list it fetches daily while payments are on (a failed fetch leaves the others in force). It is one country's list of addresses, not of people or places.
- **Facilitator.** On the Base Sepolia test chain the page fills in x402.org's. Base Mainnet has none: unless you name one, your node settles itself over a Base RPC server, which needs ETH for gas (issue #14). A facilitator sees every payment you receive; read its terms.
- **Licenses.** A model is sold only when its license is known to allow paid serving; that verdict can be wrong.
- **Your own law.** Selling a service for digital assets is regulated differently from place to place.

What it does not do:

- **No refunds.** Nothing returns a payment. A credit is a unit of work, never money, never cashed out.
- **A payment buys credit, not an answer.** If the provider's content check declines your request, the credit stays there.
- **Buying costs standing elsewhere.** A paid request leaves the same receipt as any other.
- **A provider can take a payment and not serve.** Your node pays it nothing more until it restarts; the day's cap bounds the loss.
- **An interrupted settlement needs an RPC server.** A provider that stops between settling and recording a payment finds it on the chain when back; without an RPC server it stays uncredited.
- **Facilitators that want a login are not supported,** nor is being paid at a contract wallet.
- **Untried with real money.** Payments have run only on a test chain. The disclosure has not been read by a lawyer, and suggested prices rest on one day's market figures.

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [Run on a server](13-server.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [Cluster (llama.cpp RPC)](15-cluster.md) →
