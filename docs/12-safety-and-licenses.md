# Content check and model licenses

## The content check

A node checks every request from a peer or an [API key](06-api.md#api-keys) before any engine reads it. Your own chats are not checked. The check reads every text a request carries: messages, tool calls and results, tool definitions, response schemas, completion prompts and embedding inputs.

| Check | Source | Set by |
|---|---|---|
| Sexual content involving minors | A built-in word filter | always on |
| Blocked terms | `blocked-terms.txt` in the data directory: one term per line, `#` starts a comment | you |
| A safety model | The model named in `moderation_model`, served by one of your engines | you |

A declined request gets a fixed refusal that says only that. The engine is never called, nothing is billed, and nothing of the request is logged or stored. If the safety model is served by no engine or gives no clear verdict, every peer request is refused until that is fixed.

Images are not checked, so peer and API-key requests with images are refused unless `peer_images` is on (off by default).

Each provider judges for itself. The asker takes a declined request to the next peer serving the model, and a content refusal does not count against the peer. When every peer declined, the API answers **422**. The Peers view shows how many requests your node refused, by category, never their text.

`blocked-terms.txt` and `licenses.json` are read once, at start.

## Model licenses

A model is under the license it declares: the `general.license` of its GGUF file, or the `license` of its model card. A radiance `.rad` container declares none itself; the `README.md` card beside it is read as a Hugging Face card is (`license: other` with a `license_name` names the license by that name). Nothing is inferred from a model's name. `src/server/models/license-terms.ts` records, per license and never per model, whether sharing and paid serving are allowed, the conditions, and where the terms were read.

**Swarms** records private group access only. Changing a license later cannot turn that
selection into public access. **Public** requests public access and can override unclear
terms. Review **Public pending** after upgrading. Earlier releases could record a Swarms
selection as a public request. Choose **Swarms** again or **Off** to clear that request.

What a license allows decides where a model can go:

| The license, on sharing | Your private groups | The public network | Sold for USDC |
|---|---|---|---|
| Allowed | yes | yes | only if it also allows paid serving |
| Unknown (none declared, none read, or terms that leave it open, such as the Qwen Community License) | yes | only with `public_override` | only if it allows paid serving |
| Forbidden | no | no | no |

`public_override` is the checkbox **Offer it on the public network anyway** in the model's details. It is your decision and your responsibility; it is never on by default, `share_new_models` never sets it, and it never lifts a license that forbids sharing. How credit is sold is in [Payments](11-payments.md). The state carries, per model, `shareable`, `shared_publicly`, `public_override` and `sellable`.

### Your own terms

To state terms yourself, write `licenses.json` in the data directory, keyed by the model's name as your engine reports it, and restart. An entry replaces what the model declares, and any conflict with its base. Fields left out count as unknown.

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

`paid_serving` and `sharing` are `allowed`, `unknown` or `forbidden`; `conditions` is a list of strings; `source_url` a URL or `null`. A file with any other field, or a bad value, is rejected whole and the node does not start, so a typo cannot put a model up for sale.

### Looking a license up

MLX and vLLM serve a Hugging Face repository from the local cache, which often holds the weights without the model card. For such a model the node asks Hugging Face what the card declares:

```
GET https://huggingface.co/api/models/<repository>/revision/<commit>?expand[]=cardData
```

- **What is sent:** the repository and the commit the cache holds, under the client name `sidecar`. No token, even when one is in the environment or the cache, and nothing about you, your other models or your chats. These lookups, for a model, its bases and a source you stated, are the only requests the node makes about a model's license. Downloads, the Get Models search and torrent verification reach Hugging Face too.
- **When:** once per repository and revision, in the background, two at a time; nothing waits for it. The answer is kept in `model-facts.json` with the URL, revision and time. A failed lookup is retried after 15 minutes, then twice as long each time, up to a week; a rate limit is waited out as Hugging Face asks.
- **Which license:** the one the card declared at the revision you hold, not what the repository says today. A renamed repository is followed where Hugging Face redirects; a redirect to any other site is not. A private or deleted one stays unknown.
- **Conversions:** a re-upload such as an `mlx-community` conversion is under the license its own card declares. When that card declares one and names `base_model`s (up to eight), each base's card is read to compare: from the cache, or at the revision you hold, or at `main`. If a base permits otherwise, the model is marked conflicting and the stricter applies, per permission (forbidden beats unknown beats allowed), with every condition of both. If every base agrees, that is shown as a confirmation; a base that states nothing or cannot be read leaves it unconfirmed. Until every base's answer is in, the model counts as unknown. A base's license is never taken in place of a conversion's.
- **A source you stated:** for weights the node cannot read, you can state the Hugging Face repository they came from (`model_sources`, in the model's General tab). Its card is read like a base's and shown as **Stated source**, but never becomes, confirms or restricts the model's license: it rests only on your word. The model stays unknown until you state its terms in `licenses.json`.
- **Turning it off:** untick **Look up licenses on Hugging Face** in Settings → General, set `license_lookup` to `false`, or start with `--no-license-lookup`. Base lookups stop too; what was learned is kept.

A license looked up counts exactly as a declared one.

### What the details pane shows

Each model's details say where its license came from. The state carries the same as `license.provenance` (`status`, `source`, `url`, `checked_at`, `failure`, `retry_at`, `reason`) and the base comparison as `license.base_check`.

| `source` | Shown as |
|---|---|
| `model-file` | The model file |
| `ollama` | Ollama's report of the file |
| `local-card` | A card on your device: in the Hugging Face cache, or beside a `.rad` container |
| `hugging-face` | The model's page on Hugging Face, with the date checked |
| `owner` | Your `licenses.json`, which wins over everything, a base's conflict included |

`status` is `stated`, `none-stated` (read, no license), `failed` (with the reason and the retry time), `looking-up`, or `not-looked-up`, whose `reason` is `lookup-off`, `not-hugging-face` or `remote-engine`.

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [Payments](11-payments.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [Run on a server](13-server.md) →
