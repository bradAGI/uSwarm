# Running a Sidecar node

Read this before you serve other people. None of it is legal advice.

## What a peer can see

The peer that answers a request reads the prompt and the reply in plain text. That holds both ways: you can read what strangers send you, and the peer that serves you can read what you send.

## The content check

Before your node answers a stranger, it checks the conversation:

- A built-in word filter refuses requests that combine sexual content with indicators of minors (words, stated ages, school grades). It sees through changes of case, spacing and common character substitutions.
- Your own list: `blocked-terms.txt` in the data directory, one word or phrase per line.
- Optionally, a safety model on one of your engines (Llama Guard, ShieldGemma, or Granite Guardian 3.x). If it cannot be reached or gives no clear verdict, the request is refused.

The check lowers risk. It is not a guarantee. The word filter is English only, misses rewording, and refuses some harmless requests, such as a parent asking how to talk to a child about sex. A safety model catches more and also makes mistakes.

Refusals are counted by category. Their text is never written to disk or to a log.

## If you believe you have encountered illegal content

- Do not copy, save or forward it.
- Do not keep anything beyond what the software already keeps.
- In the United States, report to NCMEC's CyberTipline: https://report.cybertip.org/ or 1-800-843-5678.
- Other countries have their own hotlines. INHOPE lists them: https://www.inhope.org/
- Consult a lawyer about your own duties. Whether an individual operator has a legal duty to report is unsettled.

## Model licenses

A model's license decides whether you may serve it to others and whether you may charge for it. Sidecar keeps a table (`server/license-data.js`) that records, for each model, whether sharing and paid serving are `allowed`, `forbidden` or `unknown`, the conditions attached (a required notice, a cap on users), and the source that was read.

- A model the table does not recognize is `unknown`. Unknown models are not sold.
- A fine-tune or re-upload takes the base model's license only when its name starts with the base model's name.

Only you know what you are entitled to do. To state it, create `licenses.json` in the data directory, keyed by the model's name exactly as your engine reports it:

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

An entry replaces the table's record for that model. Fields you leave out count as unknown.

## Taxes

Income from serving is generally taxable. The app can export your payment records; keep them.

## Sanctions

You are responsible for who you transact with. Receive payments through a facilitator that screens the parties.

## Not legal advice

This guide describes what the software does. Laws differ by country and change. For your own situation, consult a lawyer.
