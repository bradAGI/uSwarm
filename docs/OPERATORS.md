# Running a Sidecar node

Read this before serving other people. None of it is legal advice.

## What a peer can see

The peer that answers a request reads the prompt and the reply in plain text: you can read what strangers send you, and whoever serves you can read what you send.

## The content check

Before an engine reads a peer's request, your node checks the conversation. Your own chats are not checked.

- A built-in word filter refuses requests that combine sexual content with indicators of minors (words, stated ages, school grades), however they are spelled.
- Your own list: `blocked-terms.txt` in the data directory, one phrase per line, read at start.
- Optionally, a safety model on an engine of yours (Llama Guard, ShieldGemma, Granite Guardian 3.x), named in the `moderation_model` setting. If no engine serves it, or it gives no clear verdict, peer requests are refused, and the Peers view says why.

A refused peer learns only that the check declined, is not billed, and asks another provider. The Peers view counts refusals by category; their text is never shown, stored or logged.

The check lowers risk and guarantees nothing. The word filter is English only, misses rewording, and refuses some harmless requests. A safety model catches more and also errs.

## If you believe you have encountered illegal content

- Do not copy, save or forward it.
- Do not keep anything beyond what the software already keeps.
- In the United States, report to NCMEC's CyberTipline: https://report.cybertip.org/ or 1-800-843-5678.
- Other countries have their own hotlines. INHOPE lists them: https://www.inhope.org/
- Consult a lawyer about your own duties. Whether an individual operator has a legal duty to report is unsettled.

## Model licenses

A model's license decides whether you may serve it to others and whether you may charge. Sidecar's table (`server/license-data.js`) records, per model, whether sharing and paid serving are `allowed`, `forbidden` or `unknown`, the conditions attached, and the source read. The Models view shows it.

- A model whose license forbids sharing is not offered to peers.
- A model the table does not recognize is `unknown`: still shared for credit, marked "license not verified", and not sold. Check its license yourself.
- A fine-tune or re-upload takes the base model's license only if its name starts with the base model's.

To state your own terms, create `licenses.json` in the data directory, keyed by the model's name as your engine reports it, and restart the node:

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

An entry replaces the table's record. Fields left out count as unknown.

## Taxes

Income from serving is generally taxable. The app can export your payment records; keep them.

## Sanctions

You are responsible for who you transact with. Receive payments through a facilitator that screens the parties.

## Not legal advice

Laws differ by country and change; for your situation, consult a lawyer.
