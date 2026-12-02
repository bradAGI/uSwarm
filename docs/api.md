# Local API (OpenAI and Anthropic)

A node answers OpenAI-style and Anthropic-style clients on `http://localhost:8000`. Every route goes through the same path: a model on this device answers if it has the model, else a peer that serves it, with the same billing, receipts and content check whichever API the client speaks.

| Route | Format | Supported |
|---|---|---|
| `POST /v1/chat/completions` | OpenAI | `messages` with text or a list of parts (`text`, `image_url` as a `data:` URL), roles `system`, `developer`, `user`, `assistant` (with `tool_calls`) and `tool` (with `tool_call_id`); `tools`, `tool_choice`, `parallel_tool_calls`; `temperature`, `top_p`, `seed`, `stop`, `frequency_penalty`, `presence_penalty`; `max_tokens` or `max_completion_tokens` (default 512); `response_format` (`json_object`, `json_schema`); `reasoning_effort: "none"` to turn a thinking model's thinking off; `stream` and `stream_options.include_usage`. Replies carry `tool_calls` with `finish_reason: "tool_calls"`, and a thinking model's reasoning as `reasoning_content`, streamed as deltas in OpenAI's shape. `n` must be 1; `logprobs` is refused |
| `POST /v1/completions` | OpenAI | `prompt` (one text), `max_tokens` (default 16), the sampling fields above, `stream`. `echo`, `suffix`, `best_of` and `n` above 1 are refused |
| `POST /v1/embeddings` | OpenAI | `input` as a text or a list of up to 256 texts, `encoding_format` `float` or `base64`. Token arrays and `dimensions` are refused |
| `POST /v1/messages` | Anthropic | `system`, `messages` with `text`, `image` (base64 source), `tool_use` and `tool_result` blocks, `tools`, `tool_choice` (`auto`, `any`, `tool`, `none`, `disable_parallel_tool_use`), `max_tokens` (required), `temperature`, `top_p`, `stop_sequences`, `thinking: {"type": "disabled"}`, `stream` with Anthropic's event sequence (`message_start`, `content_block_start`, `content_block_delta` with `text_delta`, `input_json_delta` or `thinking_delta`, `content_block_stop`, `message_delta`, `message_stop`). `stop_reason` is `end_turn`, `max_tokens` or `tool_use`; a matched stop sequence reads as `end_turn`, because OpenAI-compatible engines do not say which stop ended a reply. Errors come in Anthropic's shape. `x-api-key` and `anthropic-version` are accepted and ignored |
| `GET /v1/models` | both | OpenAI's list, with `sidecar.capabilities` per model (`chat`, `completions`, `embeddings`, `tools`, `images`, found by asking the engine once; `null` for a model of yours not asked yet, which happens once you share it). A request with an `anthropic-version` header, as Anthropic's SDKs send, gets Anthropic's list instead |

Unknown fields are ignored and never passed on. Requests are bounded: at most 8 images of 2 MiB each, 128 tools, 256 messages, 16 stop sequences, JSON schemas of 64 KiB nested at most 32 deep (and an Anthropic `tool_use` input as deep), and 6 MiB in all, counted as UTF-8 as it crosses to a peer (where a quote or a backslash takes four bytes); a request past a limit is refused with 400 and says which. Images travel inside the request as `data:` URLs; a node fetches no URLs. Whether an engine can use tools or images depends on how it was started: llama-server needs `--jinja` for tools (the default in recent builds) and `--mmproj` for images, vLLM needs `--enable-auto-tool-choice`, and llama-server needs `--embedding` to embed. Thinking is turned off through the chat template's `enable_thinking` (llama-server, mlx_lm.server, vLLM) and `reasoning_effort` (Ollama); an engine that knows neither just thinks. llama-server separates a model's reasoning from its answer with `--reasoning-format deepseek`.

```bash
# OpenAI
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen2.5:0.5b","messages":[{"role":"user","content":"Hello!"}]}'

# Anthropic
curl http://localhost:8000/v1/messages -H "Content-Type: application/json" -H "anthropic-version: 2023-06-01" \
  -d '{"model":"qwen2.5:0.5b","max_tokens":256,"messages":[{"role":"user","content":"Hello!"}]}'

# Embeddings
curl http://localhost:8000/v1/embeddings -H "Content-Type: application/json" \
  -d '{"model":"nomic-embed-text","input":["first text","second text"]}'
```

Pointing clients at it: no key is checked, but SDKs insist on one, so give any.

- OpenAI SDKs: `new OpenAI({ baseURL: "http://localhost:8000/v1", apiKey: "unused" })` (Python: `OpenAI(base_url="http://localhost:8000/v1", api_key="unused")`), or set `OPENAI_BASE_URL`.
- Anthropic SDKs: `new Anthropic({ baseURL: "http://localhost:8000", apiKey: "unused" })` (Python: `Anthropic(base_url="http://localhost:8000", api_key="unused")`), or set `ANTHROPIC_BASE_URL`. The SDK adds `/v1` itself.
- Open WebUI: Admin Settings → Connections → OpenAI API, URL `http://localhost:8000/v1` and any key. The node listens on loopback and answers only requests addressed to `localhost`, so a container must share the host's network (`--network host`) to reach it; `host.docker.internal` is refused.

`model` is a model name or id from `GET /v1/models`; without one, the first model on this device answers. An id names one exact model. A name can be shared by several: it then means the model on this device, else the one the most peers serve under that name. `"mode"` is `"auto"` (default: this device if it has the model, else a peer), `"local"`, or `"p2p"`. A peer is asked only if its catalog says its model can do what the request needs (tools, images, embeddings); a peer that cannot, or that does not take images from peers, refuses with a reason the asking node matches, and the next one is asked. The response adds a `sidecar` object saying who answered: `mode` (`local` or `p2p`), for a peer its `peer` id and `nickname`, its `price` (`{ "input", "output" }`, in microdollars per million tokens read and written; `null` for this device), what the request cost, prompt and reply, as `cost` (whole microdollars) and `cost_usd` (the same in dollars, written out exactly, such as `"0.00003"`), `model_id` (the exact model that answered), `first_token_ms` (milliseconds from the request to the first piece of the reply; `null` when none came), `tokens_per_second` (tokens written per second from that first piece to the end; `null` when nothing was measured), and `truncated`, which is `true` when the reply stopped before it was finished. A stream carries it in its closing chunk (OpenAI) or its `message_delta` event (Anthropic).

**Money in the API.** A credit is a microdollar, $0.000001. Every amount the API gives as a number is a whole number of microdollars, to compare and add up: prices (`{ input, output }` per million tokens, which read as dollars per million once divided by a million), costs, and in the state `served`, `used`, `standing`, `credit`, `prepaid` and `credit_to_spend` of each peer, the leaderboard, `totals`, the activity rows and what spot checks `spent`. A field whose name ends in `_usd` is an exact decimal amount of dollars as text, to show: `cost_usd`, the payment journal's `usd`, the wallet's `earned_usd` and `spent_usd`, and the activity's `received_usd` and `paid_usd`. `GET /api/activity/export` writes `served_usd`, `used_usd`, `received_usd` and `paid_usd` that way.

## Listings

`model` may also name a listing: `hf:` and the Hugging Face repository the copies declare they were converted from, in any case (`hf:Qwen/Qwen3-0.6B` and `hf:qwen/qwen3-0.6b` are the same listing; `listing_id` in the state gives it in lowercase) ([Copies of one model](how-it-works.md)). The request then goes to whichever copy the route picks, here first when a copy is on this device, and each reply is billed and receipted as the exact file that gave it, named by `sidecar.model_id` and by the response's `model`. `sidecar.min_bits_per_weight` keeps out copies below a precision. An id still names one exact file.

The state (`GET /api/state`, `/api/events`) lists, beside the per-file `network_models` and the models of each engine:

- `network_listings`: per listing, `listing_id`, `base` (the repository as its copies write it: the form the most providers declare, then the first in code-point order; or `null` for a model that declares none), `name`, `providers` (peers serving any copy), `price_range` (`{ input: { min, max }, output: { min, max } }`), `best_tokens_per_second` (the fastest this node measured for any copy, or `null`), and `copies`, each with `model_id`, `name`, `verified`, `format`, `bits_per_weight`, `file_bytes`, `providers`, `price_range` and `typical_price`.
- `local_listings`: the same for this device's models, each copy with its own `price`, `shared`, `share_requested` and `peers` (how many peers serve that exact file), and `price_range` across the copies.

`route_sorts` lists the values `provider.sort` takes, for a page to offer beside the balanced default. Each offer of a network model (`network_models[].offers`) carries `success_rate`, `tokens_per_second` and `first_token_ms` as this node measured them for that peer and that exact model, each `null` until this node asked that peer for that model. Each of `peers` carries the same three over every model this node asked it for, pooled: an overview of the peer that routing never uses.

## Routing

Every inference route (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/messages`, and so the chat page, which posts to the first) takes OpenRouter's routing fields where they mean something on this network. They choose among peers only: an engine on this device still answers first in `"auto"` mode, and none of this is sent to a peer.

| Field | Meaning here |
|---|---|
| `provider.sort` | `"price"` (what the request could cost at worst with each peer, by its tokens read and written), `"throughput"` (tokens per second this node has measured), `"latency"` (this node's measured time to first token), or `{ "by": ... }` naming one. Left out, the order is balanced ([Choosing a peer](choosing-peers.md#choosing-a-peer)). A sort puts what it names first; the balanced score decides between peers that are equal on it, a peer cooling down after a failure stays behind the rest, and a peer that failed spot checks is never asked. `partition` may only be `"model"`: each model's peers are tried before the next model's |
| `provider.order` | Peer ids asked first, in this order; the rest follow by the sort |
| `provider.only`, `provider.ignore` | Peer ids: the only peers asked, and peers never asked. Peers are named by peer id (32 hexadecimal digits, `peer_id` in the state), because nicknames are not unique |
| `provider.allow_fallbacks` | `false` asks only the peers in `order`, or the one ranked first when `order` names none |
| `provider.require_parameters` | Taken, either value: a peer is only ever asked when its catalog says it can do everything the request needs |
| `provider.data_collection: "allow"`, `provider.zdr: false`, `provider.enforce_distillable_text: false` | Taken; they ask for nothing |
| `models` | Models (names or ids) to try in order after `model`, or from the first when there is no `model`. The next one is tried only when the one before finds nobody to answer before any of its reply has arrived: nobody serves it, no peer that does can do what the request needs or is one the request allows, or every peer asked refused or failed. A reply that has begun is never continued with another model, however it ends. The response's `model` and `sidecar.model_id` name the model that answered; when every model fails, the failure of the last one is the answer. At most 8 |
| `provider.max_price` | OpenRouter's `{ "prompt", "completion" }`, either part optional: the most this request pays, in dollars per million tokens read and written, as on OpenRouter (`{ "prompt": 0.1, "completion": 0.4 }`), on top of the node's own limits (`max_price`, `price_cap_per_million` in [settings](settings.md)) |
| `sidecar.min_bits_per_weight` | The fewest bits per weight a provider's copy may have, by what its catalog claims; a copy that states none is left out |

Refused with 400, because the node cannot honor them and a client must not be answered by a provider it ruled out: `provider.max_price.image` and `.request` (an image is billed as prompt tokens, and nothing is priced per request), a `max_price` part that is not above 0 or is finer than a microdollar (more than 6 decimals), `provider.quantizations` (no copy's quantization is known by its label; use `sidecar.min_bits_per_weight`), `provider.preferred_min_throughput` and `provider.preferred_max_latency` (use `sort`), `provider.data_collection: "deny"` and `provider.zdr: true` (no node can tell what a peer keeps), `provider.enforce_distillable_text: true`, `provider.sort.partition: "none"`, and any other `provider` or `sidecar` field. OpenRouter's `:nitro` and `:floor` model suffixes are not read: they are part of the name, which no model has. Limits: 64 peer ids per list, 8 fallback models.

A request whose own `only`, `ignore`, `allow_fallbacks`, `provider.max_price` or `sidecar.min_bits_per_weight` leaves no peer that serves the model is answered with 404, as finding no provider, and nobody is asked.

A request that fails before any of its reply is answered with an ordinary error status: 400 when the request is malformed or no peer serving the model can do what it needs, 404 when nobody serves the model or none is one the request allows, 503 when every peer was busy, 422 when every peer declined the request after its content check, 502 for any other failure of an engine or of the peers. When every peer refused for lack of credit, the 502's OpenAI error also carries `"code": "insufficient_credit"` and `retry_max_tokens`, the longest `max_tokens` whose worst case fits the credit those peers said they extend to you, or `null` when not even one token does. One that fails after part of the reply has been sent ends where it stopped: `finish_reason` `"length"` (`stop_reason` `"max_tokens"`), `sidecar.truncated` `true`, and no usage, because no engine reported one. Closing the connection cancels the request, streamed or not, and the engine stops generating, on your device or on the peer's.

The server listens on loopback only and has no authentication. `--host 0.0.0.0` changes the interface, but requests must still be addressed to `localhost`.
