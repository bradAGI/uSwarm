# Running a µSwarm node

Read this before serving other people. It is not legal advice: laws differ by country, so consult a lawyer.

## What a peer can see

The peer that answers a request reads the prompt and the reply in plain text: you can read what strangers send you, and whoever serves you can read what you send.

## What the whole network can see

Every request that costs something leaves a receipt signed by both peers, and nodes pass receipts on. Anyone on the network can learn who served whom, how much, on which model and when; never the text. Yours are in `receipts.jsonl`.

## Credit and its limits

Each node decides what to honor: work done for it or for a peer that served it, plus a small allowance for strangers. Known limits:

- Credit reaches two hops, no further.
- Fake identities behind one real peer can draw up to twice what that peer served you.
- The same work can briefly be spent with several nodes; `receipt_credit_cap` bounds what each honors.
- A consumer can refuse to sign a receipt; after three in a row your node stops serving it.

## The content check

Before an engine reads a request from a peer or an API key's holder, your node checks all of its text (messages, tools, prompts, inputs to embed); your own requests are not checked. It uses a built-in word filter against sexual content involving minors, your `blocked-terms.txt`, and optionally a safety model on one of your engines (Llama Guard, ShieldGemma, Granite Guardian 3.x) named in `moderation_model`. If that model is missing or unclear, peer requests are refused. A refused peer is not billed and asks another provider; refusals are counted, never stored or logged.

**Images are not inspected.** Requests with images from peers or key holders are refused unless you turn on `peer_images`; do that only if your safety model reads images.

The check lowers risk and guarantees nothing. The word filter is English only, misses rewording, and refuses some harmless requests. A safety model catches more and also errs.

## If you believe you have encountered illegal content

- Do not copy, save or forward it.
- Do not keep anything beyond what the software already keeps.
- In the United States, report to NCMEC's CyberTipline: https://report.cybertip.org/ or 1-800-843-5678.
- Other countries have their own hotlines. INHOPE lists them: https://www.inhope.org/
- Consult a lawyer about your own duties. Whether an individual operator has a legal duty to report is unsettled.

## What you share

Every model is private until you share it (Models list, `--share <name>`). The public network gets only models whose license is known to allow sharing; others reach only your groups unless you override that per model, at your own risk. A model that cannot chat, complete or embed is not offered.

## API keys

A key lets someone you choose use your API from elsewhere: your engines, then peers on your credit within its limits, never your wallet. The keyed listener does not encrypt; put TLS in front of it. Revoke a key that leaks.

## Clusters of your own machines

A cluster runs one model across your paired machines through llama.cpp's `rpc-server`, reached only through an authenticated tunnel. The tunnel does not encrypt: use a cluster only on a network you trust, and forget a machine you no longer own.

## Private groups

A group serves its models only to peers on the roster you sign. A removed member keeps the group's secret and can still learn members' addresses; a member that was offline when you removed someone serves them until it hears; lose your identity key and nobody can change the roster again. Members read each other's prompts like any peer.

## Spot checks

Your node sometimes compares a provider's answer with another copy of the model and stops asking one that answers like other weights. Each probe is billed. A peer that relays probes to a real copy passes.

## Model licenses

µSwarm reads the license a model declares, never its name, and for a Hugging Face model without its card on your device asks huggingface.co, sending only the repository's name and revision (`--no-license-lookup` turns this off). A conversion's license is compared with its base model's, and the stricter applies. A license that forbids sharing keeps the model from peers; an unknown one reaches only your groups and is never sold. The verdict can be wrong, and you remain responsible. To state your own terms, write `licenses.json` in the data directory; see [Content check and model licenses](12-safety-and-licenses.md#model-licenses).

## Payments

Optional, and off.

The project holds no key or funds, routes no payment and takes no fee: money goes from one user's wallet to another's.

- **Disclosure.** Neither switch works until you accept the disclosure in the page (or `POST /api/payments/disclosure`).
- **Finality.** A transfer cannot be reversed or charged back. Keep the limits small.
- **Hot wallet.** The key is in `wallet.json` in the data directory: whoever reads it can spend the wallet, and losing it loses the funds. Keep small amounts there, or be paid at a wallet you hold elsewhere.
- **Taxes.** What you earn is generally taxable; keep the page's CSV export.
- **Sanctions.** You are responsible for whom you transact with. Your node checks the other wallet against your `sanctions.txt` and the US Treasury's SDN addresses, refreshed daily while payments are on. It is one country's list of addresses and knows nothing of people or places.
- **Facilitator.** None is set or suggested. The one you choose sees every payment you receive; read its terms.
- **Licenses.** A model is sold only when its license is known to allow paid serving. That verdict can be wrong; the license is yours to read.
- **Your own law.** Selling a service for digital assets is regulated differently from place to place.

What it does not do:

- **No refunds.** Nothing returns a payment. A credit counts work (10,000 base units, which the API, settings and receipts count), has no cash value and is never cashed out.
- **A payment buys credit, not an answer.** If the provider's content check then declines your request, the credit stays with that provider.
- **Buying costs standing elsewhere.** A paid request leaves the same receipt as any other, so other nodes count it as something you were served.
- **A provider can take a payment and not serve.** Your node pays it nothing more until it restarts; the day's cap bounds the loss. A peer refused over the sanctions list is tried again after a restart, and refused again.
- **An interrupted settlement needs an RPC server.** A provider that stops between settling a payment and recording it finds the transfer on the chain when it is back; without an RPC server the payment stays uncredited.
- **Facilitators that want a login are not supported,** nor is being paid at a contract wallet.
- **Untried with real money.** Payments have run only on a test chain, never on Base or through a real facilitator. The disclosure's wording has not been read by a lawyer, and suggested prices rest on one day's market figures.

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [Run on a server](13-server.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [LAN RPC Clusters (`llama.cpp`)](15-cluster.md) →
