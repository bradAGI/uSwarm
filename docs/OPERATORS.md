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

Before an engine reads a peer's request, your node checks the conversation. Your own chats are not checked.

- A built-in word filter refuses requests that combine sexual content with indicators of minors (words, stated ages, school grades), however they are spelled.
- Your own list: `blocked-terms.txt` in the data directory, one phrase per line, read at start.
- Optionally, a safety model on one of your engines (Llama Guard, ShieldGemma, Granite Guardian 3.x), named in `moderation_model`. If no engine serves it, or it gives no clear verdict, peer requests are refused, and the Peers view says why.

A refused peer learns only that the check declined, is not billed, and asks another provider. The Peers view counts refusals by category; their text is never shown, stored or logged.

The check lowers risk and guarantees nothing. The word filter is English only, misses rewording, and refuses some harmless requests. A safety model catches more and also errs.

## If you believe you have encountered illegal content

- Do not copy, save or forward it.
- Do not keep anything beyond what the software already keeps.
- In the United States, report to NCMEC's CyberTipline: https://report.cybertip.org/ or 1-800-843-5678.
- Other countries have their own hotlines. INHOPE lists them: https://www.inhope.org/
- Consult a lawyer about your own duties. Whether an individual operator has a legal duty to report is unsettled.

## What you share

Every model is private until you share it: tick it in the Models list, use **Share all** on an engine, or start the node with `--share <name>`. A model is its exact weights, so the same model in another file or format is a separate entry. A model that cannot chat is not offered.

## Model licenses

A model's license decides whether you may serve it and whether you may charge. Sidecar reads the license a model declares, never its name, and looks it up in `server/license-terms.js`. The Models view says where each was read.

- For a Hugging Face model whose card is not on your device, the node asks huggingface.co once, sending only the repository's name and revision: no token, nothing about you or your prompts. Settings or `--no-license-lookup` turns this off.
- What it finds counts like a declared license: it is the publisher's own statement about that repository.
- A re-upload, such as a community conversion, states its own license, which may differ from the original's and may be wrong. You remain responsible.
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

An entry replaces what the model declares. Fields left out count as unknown.

## Taxes

Income from serving is generally taxable. The app can export your payment records; keep them.

## Sanctions

You are responsible for who you transact with. Receive payments through a facilitator that screens the parties.
