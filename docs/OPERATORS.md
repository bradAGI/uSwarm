# Running a Sidecar node

Read this before serving other people. None of it is legal advice: laws differ by country and change, so consult a lawyer about your situation.

## What a peer can see

The peer that answers a request reads the prompt and the reply in plain text: you can read what strangers send you, and whoever serves you can read what you send.

## What the whole network can see

Every request that costs credits leaves a receipt signed by both peers, and nodes pass receipts on. Anyone on the network can learn who served whom, how much, on which model and when; never the text. Yours are in `receipts.jsonl` in the data directory.

## Credit and its limits

Each node decides for itself what to honor: work done for it or for a peer that served it, plus a small allowance for strangers. Receipts between identities that served nobody you dealt with earn nothing. Known limits:

- Credit reaches two hops, no further.
- Fake identities behind one real peer can draw up to twice what that peer served you.
- The same work can briefly be spent with several nodes; `unconfirmed_credit_cap` bounds what each honors at a time.
- A consumer can refuse to sign a receipt; after three in a row your node stops serving it.

## The content check

Before an engine reads a peer's request, your node checks all of its text: every message, tool call, tool result and tool description, a completion's prompt, and the inputs to embed. Your own requests are not checked.

- A built-in word filter refuses requests that combine sexual content with indicators of minors (words, stated ages, school grades), however they are spelled.
- Your own list: `blocked-terms.txt` in the data directory, one phrase per line, read at start.
- Optionally, a safety model on one of your engines (Llama Guard, ShieldGemma, Granite Guardian 3.x), named in `moderation_model`. If no engine serves it, or it gives no clear verdict, peer requests are refused, and the Peers view says why.

A refused peer learns only that the check declined, is not billed, and asks another provider. The Peers view counts refusals by category; their text is never shown, stored or logged.

**Images are not inspected.** The word filter reads text only, so your node refuses peers' requests that carry images unless you turn on `peer_images` (`--peer-images`). Turn it on only if your safety model accepts images and you serve images to strangers knowingly; otherwise leave it off. Your own requests may carry images either way.

The check lowers risk and guarantees nothing. The word filter is English only, misses rewording, and refuses some harmless requests. A safety model catches more and also errs.

## If you believe you have encountered illegal content

- Do not copy, save or forward it.
- Do not keep anything beyond what the software already keeps.
- In the United States, report to NCMEC's CyberTipline: https://report.cybertip.org/ or 1-800-843-5678.
- Other countries have their own hotlines. INHOPE lists them: https://www.inhope.org/
- Consult a lawyer about your own duties. Whether an individual operator has a legal duty to report is unsettled.

## What you share

Every model is private until you share it: tick it in the Models list, use **Share all** on an engine, or start the node with `--share <name>`. A model is its exact weights, so the same model in another file or format is a separate entry. A model that cannot chat is not offered.

## Clusters of your own machines

A cluster lends one machine's memory to a model another of your machines runs, through llama.cpp's `rpc-server`, which has no authentication. Sidecar keeps it on loopback, starts it only for machines you paired, and lets only an authenticated tunnel reach it. It cannot encrypt that traffic or stop a device on your network from intercepting it: use a cluster only on a network you trust, never on public Wi-Fi, and forget a machine you no longer own. A model in a cluster is shared with peers only if you share it, like any other.

## Private groups

A group (Settings, Groups) is an invite-only network: only peers on the roster you sign are served its models, and with **Stay in the public network** off your node meets nobody else. Limits: a removed member keeps the group's secret and can still learn members' addresses, though they refuse it; a member that was offline when you removed someone serves them until it hears; lose your identity key and nobody can change the roster again. Members read each other's prompts like any peer.

## Spot checks

Your node sometimes sends a provider a made-up prompt and compares the answer with another copy of the model; one that answers like other weights is no longer asked. Each probe is a billed request. A peer that relays probes to a real copy passes, and a few probes prove little either way.

## Model licenses

A model's license decides whether you may serve it and whether you may charge. Sidecar reads the license a model declares, never its name, and looks it up in `server/license-terms.js`. The Models view says what was checked: where a license was read, a source that states none, a failed lookup, or why nothing was looked up.

- For a Hugging Face model whose card is not on your device, the node asks huggingface.co once, sending only the repository's name and revision: no token, nothing about you or your prompts. Settings or `--no-license-lookup` turns this off.
- What it finds counts like a declared license: it is the publisher's own statement about that repository.
- A re-upload, such as a community conversion, states its own license, which may be wrong. When it also names the model it was made from, the node reads that model's card too: a second request to huggingface.co per base model, with only its name and revision, unless the card is on your device.
- If the two permit different things, the model is "conflicting" and the stricter applies: forbidden beats unknown beats allowed, and both sets of conditions hold. A base that states nothing leaves the conversion's license unconfirmed; it never supplies a missing one. You remain responsible.
- A license that forbids sharing keeps the model from peers.
- No license, or one nobody has read, is `unknown`: shared for credit, marked "license unknown", not sold.

To state your own terms, write `licenses.json` in the data directory, keyed by the model's name as your engine reports it, and restart:

```json
{
  "mistral-large:123b": {
    "license": "Mistral commercial license",
    "paid_serving": "allowed",
    "sharing": "allowed",
    "conditions": [],
    "source_url": null
  }
}
```

An entry replaces what the model declares, and any conflict with its base. Fields left out count as unknown.

## Payments

Optional, and off. Not legal or tax advice.

Sidecar is software you run. The project holds no key and no funds, routes no payment, takes no fee and runs no payment service: money goes from one user's wallet to another's.

- **Disclosure.** Neither switch works until you accept the disclosure in the page. A node without a page accepts it through its API: `POST /api/payments/disclosure`, then `PUT /api/settings`.
- **Finality.** A transfer cannot be reversed or charged back. Keep the limits small.
- **Hot wallet.** The key is in `wallet.json` in the data directory. Whoever reads that directory can spend the wallet, and losing it loses the funds. Keep small amounts there and the recovery key somewhere safe, or be paid at a wallet you hold elsewhere.
- **Taxes.** What you earn is generally taxable. The page exports every payment as CSV; keep it.
- **Sanctions.** You are responsible for whom you transact with. Your node checks the other wallet, before paying or accepting, against the addresses on the US Treasury's SDN list and your `sanctions.txt`. A match is refused and not retried. While payments are on, the list is fetched at start and once a day; when that fails, the last copy stays in force. It is one country's list of addresses and knows nothing of people or places. Settling payments yourself screens nothing more.
- **Facilitator.** None is set or suggested. The one you choose sees every payment you receive; read its terms.
- **Licenses.** A model is sold only when its license is known to allow paid serving. That verdict can be wrong; the license is yours to read.
- **Your own law.** Selling a service for digital assets is regulated differently from place to place.

What it does not do, so that you know:

- **No refunds.** Nothing in Sidecar returns a payment, and bought credit cannot be turned back into money.
- **A payment buys credit, not an answer.** If the provider's content check then declines your request, the credit stays with that provider.
- **Buying costs standing elsewhere.** A paid request leaves the same receipt as any other, so other nodes count it as something you were served.
- **A provider can take a payment and not serve.** Your node then pays it nothing more until it restarts, and the day's cap bounds the loss. The same holds for a peer refused over the sanctions list: after a restart it can be tried again, and is refused again.
- **An interrupted settlement needs an RPC server.** A provider that stops between settling a payment and recording it finds the transfer on the chain when it is back. Without an RPC server it cannot, and the payment stays marked as being settled, uncredited.
- **Facilitators that want a login are not supported,** nor is being paid at a contract wallet.
- **Untried with real money.** Payments have run only on a test chain on one machine, never on Base or through a real facilitator. The disclosure's wording has not been read by a lawyer, and the proposed price is a round number, not a market rate.
