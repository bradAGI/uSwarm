# Content check and model licenses

## The content check

A node checks every conversation a peer sends before any engine reads it: a built-in word filter against sexual content involving minors, the owner's `blocked-terms.txt`, and the safety model named in `moderation_model` if there is one. The owner's own chats are not checked. A request the check declines is answered with a refusal that says only that; the engine is never called, nothing is billed on either side, and nothing of the conversation is logged or stored. If the safety model is served by no engine or gives no clear verdict, every peer request is refused until that is put right.

Each provider judges for itself, so the asking node takes a declined request to the next peer that serves the model, and a refusal for content does not count against the peer that gave it. When every peer that serves the model declined, the API answers **422** and says so; nothing a peer disliked about the request is passed on. The Peers view shows how many requests your own node refused, by category, and never their text.

## Model licenses

A model is under the license it declares: the `general.license` of its GGUF file, or the `license` of its model card. A radiance `.rad` container declares none itself; the `README.md` card in its folder, which is the card it was published with, is read for it exactly as a card from Hugging Face is (`license: other` with a `license_name` names the license by that name), and the models that card names as its `base_model` are only ever compared with it. Nothing is inferred from a model's name. `src/server/models/license-terms.ts` records, per license and never per model, whether sharing and paid serving are allowed, the conditions, and where the terms were read. Each model on your device is shown with that.

A model whose license forbids sharing is not offered to peers, whatever you choose. A model that declares no license, or one nobody has read, is unknown: it is never sold, and shared it reaches only your private groups, whose members you chose. The public network gets a model only when its license is known to allow sharing (a license whose terms leave sharing unknown, such as the Qwen Community License, counts as not known), unless you set `public_override` for it: the checkbox **Offer it on the public network anyway** in the model's details. That is your decision and your responsibility; it is never on by default, `share_new_models` never sets it, and it cannot override a license that forbids sharing. `licenses.json` in the data directory states terms of your own (see below). The state the node pushes carries, for each model, `shareable`, `shared_publicly`, `public_override` and `sellable`; `sellable` is true only when the license allows paid serving, and nothing is sold yet.

To state your own terms, write `licenses.json` in the data directory, keyed by the model's name as your engine reports it, and restart. An entry replaces what the model declares, and any conflict with its base; fields left out count as unknown.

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

**Looking a license up.** MLX and vLLM serve a Hugging Face repository from the local cache, and the cache often holds the weights without the model card. For such a model the node asks Hugging Face what the card declares:

```
GET https://huggingface.co/api/models/<repository>/revision/<commit>?expand[]=cardData
```

- **What is sent:** the repository's name and the commit the cache holds, to huggingface.co, under the client name `sidecar`. No token is sent, even when one is in the environment or the Hugging Face cache, and nothing about you, your other models or your chats. This request, and the ones for a conversion's base model and for a source you stated below, are the only requests the node makes to an outside service about a model.
- **When:** once per repository and revision, in the background, two at a time; neither starting nor serving waits for it. The answer is kept in `model-facts.json` with the URL read, the revision and the time, and is not asked for again. A lookup that fails is kept with its reason and tried again after 15 minutes, then after twice as long each time, up to a week; a rate limit is waited out for as long as Hugging Face says.
- **Which license:** the one the card declared at the revision you hold, not what the repository says today. A gated repository answers like any other. A renamed one is read where Hugging Face redirects to, and a redirect to any other site is not followed. A private or deleted repository cannot be read, and its model stays unknown.
- **Conversions:** a re-upload such as an `mlx-community` conversion is under the license its own card declares, which is the converter's word. When that card declares a license and names `base_model`s (up to eight), each base's card is read to compare: from the local cache when it is there, otherwise with a second request to the same endpoint, at the revision you hold of the base or, when you hold none, at `main`, once, and kept like any other answer. If a base declares a license that permits otherwise, in sharing, paid serving or conditions, the model is marked conflicting and the stricter applies: per permission, forbidden beats unknown beats allowed, and the conditions of both hold. If every base agrees, that is shown as a confirmation; a base that states nothing or cannot be read leaves the license unconfirmed. When the conversion declares none, the model is unknown and its base is not asked about: a base's license is never taken in its place.
- **A source you stated:** for a model whose files the node cannot read, such as custom weights behind an engine on another machine, you can state the Hugging Face repository they were converted from (`model_sources`, in the model's General tab). That repository's card is read like a base's: from the local cache, or at `main` with the same request, once. What it declares is shown beside the model as **Stated source** and is never the model's license, nor does it confirm or restrict one: a base is named by the card of the weights themselves, while a stated source rests only on your word about weights the node has not read, and a card cannot speak for weights nobody can show are its own. The model stays unknown until you state its terms in `licenses.json`, which you can do knowingly from what the source declares.
- **Turning it off:** untick **Look up licenses on Hugging Face** under Settings → General, set `license_lookup` to `false`, or start the node with `--no-license-lookup`. It stops base lookups too. What was already learned is kept.

A license looked up decides sharing and selling exactly as a declared one does, since it is the same card read from its publisher instead of from your disk. The details pane of each model says what was checked: where its license was read (the model file, Ollama, a card on your device (in the local cache, or beside a `.rad` container), the model's page on Hugging Face with the date it was checked, or your `licenses.json`, which always wins over everything, a base's conflict included), a source that was read and states no license, a lookup that failed with its reason and when it is tried again, or why nothing was looked up (lookups are off, the model is not from Hugging Face, or its engine runs on another machine). The state carries the same as `license.provenance` (`status`, `source`, `url`, `checked_at`, `failure`, `retry_at`, `reason`) and the comparison with the base as `license.base_check` (`verdict` and each base's own license and provenance).

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [Optional USDC Wallet (Base / x402)](10-payments.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [Run on a server](12-server.md) →
