# Local API (OpenAI and Anthropic)

A machine-readable [OpenAPI 3.2 spec](openapi.yaml) covers every route below. `npm run docs:api` builds a browsable reference from it (`docs/api-reference.html`), published from `main` at [bradagi.github.io/uswarm](https://bradagi.github.io/uswarm/), and `npm run docs:api:lint` validates it. [Build on µSwarm](07-build-on-uswarm.md) shows how to use all this from an app, a tool, a program or a script, with samples.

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
- Open WebUI: Admin Settings → Connections → OpenAI API, URL `http://localhost:8000/v1` and any key. The node listens on loopback and answers only requests addressed to `localhost`, so a container must share the host's network (`--network host`) to reach it; `host.docker.internal` is refused. A node started with `--host 0.0.0.0` also takes the [control token](#authentication) as the key.

`model` is a model name or id from `GET /v1/models`; without one, the first model on this device answers. An id names one exact model. A name can be shared by several: it then means the model on this device, else the one the most peers serve under that name. `"mode"` is `"auto"` (default: this device if it has the model, else a peer), `"local"`, or `"p2p"`. A peer is asked only if its catalog says its model can do what the request needs (tools, images, embeddings); a peer that cannot, or that does not take images from peers, refuses with a reason the asking node matches, and the next one is asked. The response adds a `sidecar` object saying who answered: `mode` (`local` or `p2p`), for a peer its `peer` id and `nickname`, its `price` (`{ "input", "output" }`, in base units of credit per million tokens read and written; `null` for this device), what the request cost, prompt and reply, as `cost` (base units), `model_id` (the exact model that answered), `first_token_ms` (milliseconds from the request to the first piece of the reply; `null` when none came), `tokens_per_second` (tokens written per second from that first piece to the end; `null` when nothing was measured), and `truncated`, which is `true` when the reply stopped before it was finished. A stream carries it in its closing chunk (OpenAI) or its `message_delta` event (Anthropic).

**Credit in the API.** A credit is a unit for counting work, 10,000 base units to a credit. Every amount of credit the API gives or takes is a whole number of base units, as in `settings.json` and on receipts; only the page, the command line and the activity export are in credits. That covers prices (`{ input, output }` per million tokens), costs, and in the state `served`, `used`, `standing`, `credit`, `prepaid` and `credit_to_spend` of each peer, the leaderboard, `totals`, the activity rows and what spot checks `spent`. Credit is not money, has no cash value and is never cashed out. Only payments are money: a field whose name ends in `_usd` is an exact decimal amount of USDC as text (the payment journal's `usd`, the wallet's `earned_usd` and `spent_usd`, the activity's `received_usd` and `paid_usd`). `GET /api/activity/export` writes `served_credits` and `used_credits` in credits, as exact decimal text, and `received_usd` and `paid_usd` as USDC.

## Listings

`model` may also name a listing: `hf:` and the Hugging Face repository the copies declare they were converted from, in any case (`hf:Qwen/Qwen3-0.6B` and `hf:qwen/qwen3-0.6b` are the same listing; `listing_id` in the state gives it in lowercase) ([Copies of one model](01-how-it-works.md)). The request then goes to whichever copy the route picks, here first when a copy is on this device, and each reply is billed and receipted as the exact file that gave it, named by `sidecar.model_id` and by the response's `model`. `provider.quantizations` keeps the copies in the quantization levels it names, and `sidecar.min_bits_per_weight` keeps out copies below a precision. An id still names one exact file.

The state (`GET /api/state`, `/api/events`) lists, beside the per-file `network_models` and the models of each engine:

- `network_listings`: per listing, `listing_id`, `base` (the repository as its copies write it: the form the most providers declare, then the first in code-point order; or `null` for a model that declares none), `name`, `providers` (peers serving any copy), `price_range` (`{ input: { min, max }, output: { min, max } }`), `best_tokens_per_second` (the fastest this node measured for any copy, or `null`), and `copies`, each with `model_id`, `name`, `verified`, `format`, `bits_per_weight`, `quantization`, `file_bytes`, `providers`, `price_range` and `typical_price`.
- `local_listings`: the same for this device's models, each copy with its own `price`, `shared`, `share_requested` and `peers` (how many peers serve that exact file), and `price_range` across the copies.

`route_sorts` lists the values `provider.sort` takes, for a page to offer beside the balanced default. Each network model also carries `answered`, how many of the receipts this node holds are for it (the answers to requests for it that this node knows of, its own and those it learned from peers), and `license_terms`, `{ license, sharing, paid_serving }` for the license id its providers name, read from the terms this node knows (`unknown` for an id it has not read). Each offer of a network model (`network_models[].offers`) carries `success_rate`, `tokens_per_second` and `first_token_ms` as this node measured them for that peer and that exact model, each `null` until this node asked that peer for that model. Each of `peers` carries the same three over every model this node asked it for, pooled: an overview of the peer that routing never uses.

Each of `peers` also carries `found_by` (where the address came from that led to the connection: `remembered`, `exchange`, `nostr`, `dht`, or `inbound` for a peer that connected to this node) and `connection`, how traffic with it goes now: `{ kind: "direct", address: "<ip:port>", relay: null }`, `{ kind: "relayed", relay: "<relay URL>", address: null }`, or `null` while no path is in use. It follows the path the connection has selected, so a relay kept open beside a direct path as a fallback does not make it `relayed`, and a change is pushed on `/api/events` as it happens.

## Routing

Every inference route (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/messages`, and so the chat page, which posts to the first) takes OpenRouter's routing fields where they mean something on this network. They choose among peers only: an engine on this device still answers first in `"auto"` mode, and none of this is sent to a peer.

| Field | Meaning here |
|---|---|
| `provider.sort` | `"price"` (what the request could cost at worst with each peer, by its tokens read and written), `"throughput"` (tokens per second this node has measured), `"latency"` (this node's measured time to first token), or `{ "by": ... }` naming one. Left out, the order is balanced ([Choosing a peer](09-choosing-peers.md#choosing-a-peer)). A sort puts what it names first; the balanced score decides between peers that are equal on it, a peer cooling down after a failure stays behind the rest, and a peer that failed spot checks is never asked. `partition` may only be `"model"`: each model's peers are tried before the next model's |
| `provider.order` | Peer ids asked first, in this order; the rest follow by the sort |
| `provider.only`, `provider.ignore` | Peer ids: the only peers asked, and peers never asked. Peers are named by peer id (32 hexadecimal digits, `peer_id` in the state), because nicknames are not unique |
| `provider.allow_fallbacks` | `false` asks only the peers in `order`, or the one ranked first when `order` names none |
| `provider.require_parameters` | Taken, either value: a peer is only ever asked when its catalog says it can do everything the request needs |
| `provider.data_collection: "allow"`, `provider.zdr: false`, `provider.enforce_distillable_text: false` | Taken; they ask for nothing |
| `models` | Models (names or ids) to try in order after `model`, or from the first when there is no `model`. The next one is tried only when the one before finds nobody to answer before any of its reply has arrived: nobody serves it, no peer that does can do what the request needs or is one the request allows, or every peer asked refused or failed. A reply that has begun is never continued with another model, however it ends. The response's `model` and `sidecar.model_id` name the model that answered; when every model fails, the failure of the last one is the answer. At most 8 |
| `provider.max_price` | OpenRouter's `{ "prompt", "completion" }`, either part optional: the most this request pays per million tokens read and written, on top of the node's own limits (`max_price`, `price_cap_per_million` in [settings](17-settings.md)). It is taken so that OpenRouter clients work unchanged: each 1 is read as 1,000,000 base units of credit, the payment token's peg (one for each base unit of a six-decimal token), so `{ "prompt": 0.1, "completion": 0.4 }` is 100,000 and 400,000 base units per million (10 and 40 credits) |
| `provider.quantizations` | OpenRouter's quantization levels a provider's copy may be in: `int4`, `int8`, `fp4` (which takes `mxfp4` and `nvfp4` too), `mxfp4`, `nvfp4`, `fp6`, `fp8` (which takes `mxfp8` too), `mxfp8`, `fp16`, `bf16`, `fp32`, and `unknown` for a copy whose quantization its catalog does not state. A copy is in the level its claimed `quantization` spells, by its number format and width (below); one whose quantization is known but in no level, such as `Q5_K_M`, `Q6_K` or an `IQ` type, is taken by no list, and an empty list takes nothing |
| `sidecar.min_bits_per_weight` | The fewest bits per weight a provider's copy may have, by what its catalog claims; a copy that states none is left out |

Refused with 400, because the node cannot honor them and a client must not be answered by a provider it ruled out: `provider.max_price.image` and `.request` (an image is billed as prompt tokens, and nothing is priced per request), a `max_price` part that is not above 0 or is finer than a base unit (more than 6 decimals), a `provider.quantizations` value that is not one of OpenRouter's levels as written above, `provider.preferred_min_throughput` and `provider.preferred_max_latency` (use `sort`), `provider.data_collection: "deny"` and `provider.zdr: true` (no node can tell what a peer keeps), `provider.enforce_distillable_text: true`, `provider.sort.partition: "none"`, and any other `provider` or `sidecar` field. OpenRouter's `:nitro` and `:floor` model suffixes are not read: they are part of the name, which no model has. Limits: 64 peer ids per list, 8 fallback models.

A request whose own `only`, `ignore`, `allow_fallbacks`, `provider.max_price`, `provider.quantizations` or `sidecar.min_bits_per_weight` leaves no peer that serves the model is answered with 404, as finding no provider, and nobody is asked.

A copy's `quantization` (in the state's models, listings and offers, and in every catalog) is `{ label, bits, scheme }`, or `null` when nothing states it: `label` is what people know it by, `bits` the width most of its weights are stored at (`null` where a config names a method and no width), and `scheme` the number format, `int`, `fp`, `bf`, `mxfp`, `nvfp`, or `null` for codes into a table (llama.cpp's `IQ` and `TQ` types, bitsandbytes' NF4). It is read from the weights, never from a name: a GGUF file's `general.file_type`, named as `llama-quantize` names it (`Q4_K_M`, `Q8_0`, `IQ4_XS`, `BF16`...), or, where the header states none, the file type llama.cpp itself takes the file for by its commonest tensor type; what Ollama reports of the same header; an MLX config's `quantization` block (`4-bit (g64)`, `MXFP4`...); a transformers config's `quantization_config` (`AWQ 4-bit`, `GPTQ 8-bit`, `FP8`, `NVFP4`, `bnb NF4`...); or, for weights kept as they are, the safetensors dtype most of their bytes have (`BF16`, `F16`, `F32`). The owner of weights nothing here can read may state it (`model_quantizations` in [settings](17-settings.md)). A provider's is its claim, which nothing checks; a network model shows what most of its providers claim. A level is the scheme and the width together: `Q4_K_M` is `int4`, `Q8_0` and `GPTQ 8-bit` are `int8`, `MXFP4_MOE` is `mxfp4`, `BF16` is `bf16`.

A request that fails before any of its reply is answered with an ordinary error status: 400 when the request is malformed or no peer serving the model can do what it needs, 404 when nobody serves the model or none is one the request allows, 503 when every peer was busy, 422 when every peer declined the request after its content check, 502 for any other failure of an engine or of the peers. When every peer refused for lack of credit, the 502's error, OpenAI's or Anthropic's, also carries `"code": "insufficient_credit"` and `retry_max_tokens`, the longest `max_tokens` whose worst case fits the credit those peers said they extend to you, or `null` when not even one token does. One that fails after part of the reply has been sent ends where it stopped: `finish_reason` `"length"` (`stop_reason` `"max_tokens"`), `sidecar.truncated` `true`, and no usage, because no engine reported one. Closing the connection cancels the request, streamed or not, and the engine stops generating, on your device or on the peer's.

## Errors

The inference routes (`/v1/*`) answer errors in their API's own shape: OpenAI's `{ "error": { "message", "type" } }`, or Anthropic's `{ "type": "error", "error": { "type", "message" } }` on `/v1/messages` and for any request with an `anthropic-version` header. Nothing else is added to them.

The node's own routes (`/api/*`, `/healthz`, `/readyz` and the page) answer [RFC 9457](https://www.rfc-editor.org/rfc/rfc9457) Problem Details, as `application/problem+json`:

```json
{
  "type": "https://uswarm.dev/problems/invalid_settings",
  "title": "Invalid settings",
  "status": 400,
  "detail": "Invalid settings: nickname: Must be 24 characters or less",
  "code": "invalid_settings",
  "instance": "/api/settings",
  "errors": { "nickname": "Must be 24 characters or less" },
  "error": { "message": "Invalid settings: nickname: Must be 24 characters or less", "type": "invalid_request_error", "errors": { "nickname": "Must be 24 characters or less" } }
}
```

Every answer, error or not, on every route and on the keyed listener, carries an `x-request-id` header: the client's own when it sends one of 1 to 128 letters, digits and `-_.:@/+=`, otherwise a new UUID. A Problem Details body names it as `request_id`, and every line the node logs while answering the request carries it, so an error a client reports can be found in the log.

`code` is the one to act on: a stable word that never changes once given out, from the list in the spec's `ErrorCode` (`src/server/core/error-codes.ts` holds the same list). `type` is the code as a URI, `https://uswarm.dev/problems/<code>`: an identifier, not a page to fetch. `title` names the kind of problem, `detail` says what went wrong this time, `instance` is the path asked. An error's own details sit beside them: `errors` for a refused settings change, `reason` for a refused payment. The `error` object is the OpenAI-style one these routes answered with before, with the same message and fields, so a client that reads `error.message` or `error.errors` keeps working. A failure inside the node is `internal_error`, 500, with nothing of what went wrong; the log has the rest.

## Typed client

`src/shared/protocol/api-client.ts` is one typed client for every route in the spec, generated from [openapi.yaml](openapi.yaml) by `scripts/generate-api-client.ts` (`npm run api:client`) and committed beside it, so the two cannot drift (`tests/packaging/api-client.test.ts`). The command line and the page both call the node through it. Each operation is a method named by its `operationId`, typed with the spec's request body, query and answer; `getState()` and every route that answers with the state resolve to `NodeState` (`src/shared/protocol/node-state.ts`), the same type the node builds the state as. It is plain TypeScript with no dependency, so Node 22.18+ runs it as it is:

```ts
import { ApiClient, ApiError } from './src/shared/protocol/api-client.ts';

const api = new ApiClient({ baseUrl: 'http://localhost:8000' }); // headers: { Authorization: 'Bearer <control token>' } from another machine
const state = await api.getState();
console.log(state.peer_id, state.engines.length);
try {
  await api.updateSettings({ nickname: 'x'.repeat(40) });
} catch (e) {
  if (e instanceof ApiError) console.log(e.status, e.code, e.message, e.errors); // 400 invalid_settings ... { nickname: '...' }
}
const reply = await api.send('createChatCompletion', { body: { model: 'qwen2.5:0.5b', messages: [{ role: 'user', content: 'Hi' }], stream: true } });
```

A refusal throws `ApiError`, whose message is the node's own (`detail`, which `error.message` repeats), with `status`, `code` and, for a refused settings change, `errors`. A route that streams or answers with a file (`/api/events`, `/metrics`, the CSV exports, a streamed chat) resolves to the `Response`, as `send(operationId, { query, body })` does for any route; `url(operationId, query)` gives a route's URL for a link.

## Authentication

The server listens on loopback only, and a request from this machine needs no authentication, only to be addressed to `localhost`. When it listens beyond loopback (`--host 0.0.0.0`, as the container image does), a request from any other machine must carry the node's **control token**, which is made at the first such start, kept in `control-token` in the data directory, and printed to the log. Send it as `Authorization: Bearer <token>` or `x-api-key: <token>` (an SDK's API key), or open `http://<host>:<port>/?token=<token>` once in a browser, which sets an `HttpOnly`, `SameSite=Strict` cookie and goes to the page. Without it the answer is 401. The command line's `status`, `models` and `chat` send it from `USWARM_CONTROL_TOKEN` ([The command line](05-cli.md)). The token opens everything, the wallet included: keep it as you would the wallet's key, and use [API keys](#api-keys) to share inference.

## API keys

To let someone else use your node, give them a key. A node can open a second listener, on the address `api_listen` names (`--api-listen 127.0.0.1:8090`, or Settings, API keys), that serves only `POST /v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/messages` and `GET /v1/models`, each exactly as above, and only to a request that carries one of your keys: as `Authorization: Bearer <key>` (OpenAI's SDKs) or `x-api-key: <key>` (Anthropic's). Everything else, the page, `/api/*`, the wallet and the payment routes included, is not there: 404 with a key, 401 without one. It answers whatever host a request names, so a proxy or a tunnel can reach it. It does not encrypt, and the key crosses the network in every request: from beyond this machine, reach it only through TLS in front of it ([Run on a server](13-server.md#letting-others-use-your-node)). There is no default address; `0.0.0.0` (every interface) is taken only when you write it.

```bash
curl http://localhost:8000/api/keys -H "Content-Type: application/json" \
  -d '{"name":"alice","limits":{"requests_per_minute":20,"tokens_per_day":200000,"max_price_per_million":2000000,"models":["qwen2.5:0.5b"]}}'
# {"id":"…","key":"sk-uswarm-…"}   the key is shown this once
curl http://localhost:8000/api/keys/revoke -H "Content-Type: application/json" -d '{"id":"…"}'
```

Keys are made and revoked on the local API (`POST /api/keys` with a `name` of up to 64 characters and optional `limits`; `POST /api/keys/revoke` with its `id`), never on the keyed listener. A key is 256 random bits, shown once; the node keeps only its SHA-256, in `api-keys.json` in the data directory, readable by its owner only, and compares every key it holds in constant time. At most 64 keys are kept; a new one past that replaces the oldest revoked one. Each limit is optional:

| Limit | Meaning |
|---|---|
| `requests_per_minute` | Requests let in over any 60 seconds; past it, 429 with `Retry-After` in seconds. Counted when let in, whatever then happens to the request |
| `tokens_per_day` | Tokens read and written in a UTC day, counted as a peer request is billed (`billedRequest`). A request is let in while the day has tokens left, and its reply is cut to what is left; once none are, 429 with `Retry-After` until midnight UTC |
| `max_price_per_million` | The most a peer may ask, in base units of credit per million tokens read and in those written, each by itself, on top of the node's own limits and any `provider.max_price` in the request. A request it leaves no peer for is 404, as for `provider.max_price` |
| `models` | The model names, ids or listings a request may name, as `model` and in `models`, written exactly; a request that names none is refused. `GET /v1/models` lists only these. 403 otherwise |

A request through a key is routed as yours would be, your engines first, then peers on your credit, with these differences: its text goes through the content check as a peer's does (422 when declined; nothing of it is logged or kept), a request with images is refused with 400 unless `peer_images` is on, and it never buys credit: with `pay_automatically` on, a provider that wants payment is passed over, and when none would answer for credit the answer is the 502 `insufficient_credit` above. Limits are checked before the body is read, so a request over one reaches no engine. Spot checks that follow a request are yours, billed to you and not to the key.

The state (`GET /api/state`) carries `api_keys`: `listener` (`url` where the keyed API answers, or `null`, and `error`, why it does not listen where `api_listen` says) and `keys`, newest first, each with `id`, `name`, `prefix` (the first characters of the key, to tell keys apart), `created_at`, `revoked`, `limits`, and what it used `today` and over the `last_30_days`: `requests`, `prompt_tokens`, `completion_tokens` and `credits` (base units of credit spent at peers on its behalf). Usage is kept by UTC day for 90 days.

## P2P model downloads, swarm lookup and Hugging Face pull

A node can transfer verified model files directly between peers over secondary encrypted iroh QUIC streams (`.gguf`, split `.gguf`, `.rad`, `.safetensors`, MLX/vLLM snapshots, and LoRA adapter folders), seed models straight from `models_dir` with no inference engine running (`seed_models_dir`, `share_model_files`), discover seeders across the swarm via Mainline DHT and Nostr, and pull directly from Hugging Face over HTTPS when no peer seeds a repository yet (verifying official LFS SHA-256 digests and auto-seeding into the µSwarm swarm once complete). All bundle transfers enforce a strict static-file allowlist (never `.py`, `.sh`, `.bin`, `.pt`, or `.pkl`).

| Route | Purpose |
|---|---|
| `POST /api/models/download` | `{ "model_id": "<64-hex>", "allow_hf_fallback": false }`. Starts a verified multi-peer download over iroh QUIC (dialing swarm seeders / querying Mainline DHT if none are connected yet). With `allow_hf_fallback: true` and no peer seeding the file, falls back to pulling the model's Hugging Face repository over HTTPS into `models_dir`. |
| `POST /api/models/download/cancel` | `{ "model_id": "..." }`. Cancels an active download and cleans up partial files. |
| `POST /api/models/download/dismiss` | `{ "model_id": "..." }`. Removes a completed, canceled, or failed download from `state.downloads`. |
| `POST /api/models/find` | `{ "query": "<model_id or org/repo>" }`. Queries the Mainline DHT and dials known Nostr swarm seeders for matching models. |
| `GET /api/models/discover?q=&source=all&format=all&sort=downloads` | Browses & searches available models across the live µSwarm P2P swarm, Hugging Face and the BitTorrent index (`source`: `all`, `swarm`, `hf`, `pirateface` (or `bt_index`); `format`: `all`, `gguf`, `mlx`, `safetensors`, `lora`; `sort`: `downloads`, `likes`, `lastModified`, `seeders`, `leechers`; `dir`: `desc` or `asc`; `limit` up to 200, 50 by default and 100 for `pirateface`; `offset`), automatically probing Mainline DHT / Nostr seeders in the background and returning live P2P seeder availability beside each model. |
| `GET /api/models/hf-files?repo=<org/name>&revision=main` | Lists safe downloadable static files, sizes, and official LFS SHA-256 digests in a Hugging Face repository. |
| `POST /api/models/pull-hf` | `{ "repo": "<org/name>", "revision": "main", "file": "<optional filename>" }`. Swarm-first pull: downloads over iroh QUIC if a µSwarm peer already seeds the repository, otherwise pulls verified files over HTTPS from Hugging Face into `models_dir` and automatically seeds them to the P2P swarm. Multi-quant GGUF repositories require `file` (otherwise returns 409). |

The state (`GET /api/state`, `/api/events`) also includes `downloads` (active and recent P2P and Hugging Face transfers, each with `source`: `"p2p"` or `"huggingface"`), `models_dir`, `seeded_models` (models scanned directly from `models_dir` without an inference engine), and `swarm_models` (seeders discovered across the Nostr/DHT swarm before connecting).

## Desktop auto-updates

In the packaged desktop app, `state.shell.updates` reports `{ status, version }` (plus `progress` `0–100` while `status` is `"downloading"`), where `status` is `"disabled"`, `"idle"`, `"checking"`, `"downloading"`, `"ready"`, or `"failed"`. On macOS, updates verify the `latest-mac.yml` SHA-512 digest against GitHub Releases and atomically swap the `.app` bundle on restart without requiring Apple Developer ID signing. That digest comes from the same release as the bundle, so it catches a damaged download, not a tampered release: set `USWARM_RELEASE_PUBLIC_KEY_PEM` to an Ed25519 public key (PEM) and the app also requires `latest-mac.yml.sig`, a base64 Ed25519 signature of `latest-mac.yml`, and refuses an update without a valid one. Releases do not publish that signature yet; on Windows and Linux, `electron-updater` downloads in the background and installs on restart.

| Route | Purpose |
|---|---|
| `POST /api/updates/check` | Triggers an immediate check against GitHub Releases and downloads any newer release in the background. Returns `409` outside a packaged desktop app. |
| `POST /api/updates/install` | Closes the node cleanly, swaps/applies the downloaded update, and relaunches the app. Returns `409` if no update is `"ready"`. |

## Managed `llama-server` engine & Relay-only privacy mode

| Route / Setting | Purpose |
|---|---|
| `POST /api/managed-engine/install` | Detects an existing `llama-server` or downloads & SHA-256-verifies the official `ggml-org/llama.cpp` release binary for this OS/architecture into `dataDir/engines/llama-cpp/` (refuses if no published SHA-256 digest is present). |
| `POST /api/managed-engine/cancel` | Cancels an in-progress `llama-server` download and cleans up partial files. |
| `POST /api/managed-engine/uninstall` | Stops and removes a µSwarm-managed `llama-server` copy (refuses with `409` for system/Homebrew binaries). |
| `POST /api/managed-engine/start` | `{ "model_path": "<optional .gguf inside models_dir>" }`. Starts managed `llama-server` on loopback (`127.0.0.1`), waits for `/health`, and attaches it automatically to µSwarm's engines. |
| `POST /api/managed-engine/stop` | Stops the managed `llama-server` cleanly. |
| `settings.privacy_relay_only` | When `true`, strips direct IP addresses from peer announcements and outbound dials (routing traffic through configured iroh relays), disables Mainline DHT IP announcements, and hides your nickname from peers. Requires at least one `iroh_relays` URL. |

## Every route

These tables list every operation the node answers, grouped as the [OpenAPI spec](openapi.yaml) groups them; the spec gives each one's request and response fields (`npm run docs:api` builds a browsable copy). The keyed listener serves only the OpenAI, Anthropic and Models routes ([API keys](#api-keys)); the rest are on the local listener alone. Each answer is JSON unless the row says otherwise, and every `POST` and `PUT` takes a JSON object sent as `application/json`, even where the route reads nothing from it (415 otherwise). Errors are as [Errors](#errors) says: Problem Details on the node's own routes, the API's own shape on `/v1/*`. Besides these, `GET /` and the files it loads serve the page.

### OpenAI

| Route | What it does |
|---|---|
| `POST /v1/chat/completions` | Answers a chat in OpenAI's Chat Completions shape, from an engine on this device or a peer, streamed with `stream: true`. |
| `POST /v1/completions` | Completes one `prompt` in OpenAI's legacy Completions shape. |
| `POST /v1/embeddings` | Embeds a text or a list of up to 256 texts. Never streamed. |

### Anthropic

| Route | What it does |
|---|---|
| `POST /v1/messages` | Answers in Anthropic's Messages shape, routed, billed and checked like an OpenAI request. Errors come in Anthropic's shape. |

### Models

| Route | What it does |
|---|---|
| `GET /v1/models` | Lists the models on this device and on the network: OpenAI's list, or Anthropic's when the request has an `anthropic-version` header. Through a key, only the models the key allows. |

### Health

| Route | What it does |
|---|---|
| `GET /healthz` | Answers 200 `{ "status": "ok" }` whenever the process answers. No control token needed. |
| `GET /readyz` | Answers 200 with each check when the node has joined the swarm and an engine it lists answers (or it lists none), else 503 with a `not_ready` problem and its `checks`. No control token needed. |

### Metrics

| Route | What it does |
|---|---|
| `GET /metrics` | The node's metrics in Prometheus text format: `http_server_request_duration_seconds` (OpenTelemetry's `http.server.request.duration`), request, token and credit counters by role (`local`, `asked`, `served`), peers, shared models, engines, readiness, and the ledger's credit in base units. Guarded like `/api/*`. |

### State

| Route | What it does |
|---|---|
| `GET /api/state` | Returns everything the page draws, as one object. |
| `GET /api/events` | Streams the state as server-sent events: the whole state first, then again after every change, with bursts merged; beside them, named events for what happened (`peer.connected`, `peer.disconnected`, `engine.up`, `engine.down`, `download.progress`, `download.finished`, `request.served`). 503 when 32 streams are already open. |

### Settings

| Route | What it does |
|---|---|
| `PUT /api/settings` | Changes the settings named in the body and returns the state. An unknown setting or a bad value is refused with 400 (`invalid_settings`), nothing saved, and `errors` (and `error.errors`, as before) maps each setting at fault to what is wrong with it ([Settings](17-settings.md)). |
| `GET /api/engines` | Looks for inference servers running at their default addresses on this machine, and the models each serves. |
| `POST /api/refresh` | Asks every engine again which models it serves, then returns the state. |
| `POST /api/sharing/toggle` | Pauses serving peers, or resumes it, and returns the state. |

### Downloads

| Route | What it does |
|---|---|
| `POST /api/models/download` | Starts a verified download of one model (`model_id`, 64 hexadecimal digits) from peers, with `allow_hf_fallback: true` to pull it from Hugging Face when no peer has it. 404 when no peer advertises it; 409 while it is already downloading. |
| `POST /api/models/download/cancel` | Cancels a download (`model_id`) and removes its partial files. |
| `POST /api/models/download/dismiss` | Removes a finished, canceled or failed download from `state.downloads`. 409 for one still running. |
| `POST /api/models/find` | Looks up seeders of a model id or a Hugging Face repository (`query`) on the Mainline DHT and Nostr. |
| `GET /api/models/discover` | Searches models on the swarm, on Hugging Face and in the BitTorrent index, with seeders beside each. |
| `GET /api/models/hf-files` | Lists the files of a Hugging Face repository (`repo`, `revision`) that can be downloaded, with sizes and SHA-256 digests. |
| `POST /api/models/pull-hf` | Pulls a Hugging Face repository, from peers when one seeds it, else over HTTPS, into `models_dir`. 409 for a repository of several GGUF files when `file` names none. |
| `POST /api/models/delete` | Deletes a model's files from `models_dir`, named by `model_id` or `path`. 403 for a path outside it, 404 when nothing is there. |
| `GET /api/local-models` | Lists the model files in `models_dir`, whether or not an engine serves them. |

### BitTorrent

| Route | What it does |
|---|---|
| `POST /api/bt-index/sync` | Syncs the magnet index; `force: false` keeps a recent copy. 409 when the BitTorrent engine is off. |
| `POST /api/bt-index/download` | Downloads a model by `repo` or `magnet` (and optional `filename`) over BitTorrent, with Hugging Face as a web seed, into `models_dir`. 409 when the BitTorrent engine is off. |
| `POST /api/pirateface/sync` | The same as `POST /api/bt-index/sync`, under its older name. |
| `POST /api/pirateface/download` | The same as `POST /api/bt-index/download`, under its older name. |

### Starter

| Route | What it does |
|---|---|
| `GET /api/starter` | Says whether Ollama is installed and running, and which starter models are offered. |
| `POST /api/starter/start` | Starts `ollama serve`, which the node stops when it closes. 409 when Ollama already runs or is not installed. |
| `POST /api/starter/cancel` | Cancels the starter model's download. 409 when none is downloading. |
| `POST /api/starter/pull` | Downloads a starter `model` through Ollama and streams its progress as server-sent events, ending with `{ "outcome" }` or `{ "error" }`. `share: true` offers it to peers once it is there. |

### Managed engine

Each of these answers 409 on a node started without the managed engine.

| Route | What it does |
|---|---|
| `POST /api/managed-engine/install` | Uses an installed `llama-server`, or downloads the official release and checks its published SHA-256 digest. |
| `POST /api/managed-engine/start` | Starts the managed `llama-server` on a `.gguf` in `models_dir` (`model_path`, or the first one found there), installing it first if needed, and adds it to the engines. 400 for a path outside `models_dir`. |
| `POST /api/managed-engine/stop` | Stops the managed `llama-server`. |
| `POST /api/managed-engine/cancel` | Cancels the `llama-server` download and removes partial files. |
| `POST /api/managed-engine/uninstall` | Removes a `llama-server` µSwarm downloaded. 409 for one it did not. |

### Clusters

| Route | What it does |
|---|---|
| `POST /api/cluster/pairing` | Shows a pairing code, valid for 5 minutes, to type on another of your machines. |
| `POST /api/cluster/pair` | Pairs with a connected machine (`peer_id`) by the `code` it shows. 403 when the code is wrong. |
| `POST /api/cluster/start` | Starts the llama.cpp RPC cluster: `llama-server` here, with your other machines' memory. 409 until it has a model, helpers and your word that the network is trusted. |
| `POST /api/cluster/stop` | Stops the llama.cpp RPC cluster. |
| `POST /api/pipeline/start` | Starts a GPU pipeline that splits a model's layers across helpers. 409 on a node without the pipeline cluster, as for the three below. |
| `POST /api/pipeline/stop` | Stops the GPU pipeline. |
| `POST /api/pipeline/env/install` | Installs the Python environment the pipeline's workers run in. |
| `POST /api/pipeline/env/uninstall` | Removes that Python environment. |

### Groups

A request the group rules refuse is answered with 400 and says why.

| Route | What it does |
|---|---|
| `POST /api/groups` | Creates a private group (`name`). |
| `POST /api/groups/invite` | Adds a peer to a group you own and returns an invite only that peer can use. It holds the group's secret. |
| `POST /api/groups/remove` | Removes a peer from a group you own. |
| `POST /api/groups/join` | Joins a group with an `invite`. |
| `POST /api/groups/leave` | Leaves a group (`group_id`). |
| `PUT /api/groups/models` | Replaces the list of models shared with one group (`shared_models`). |

### API keys

| Route | What it does |
|---|---|
| `POST /api/keys` | Creates a key for the keyed listener and returns it, the one time it is shown. 409 when 64 keys are kept and none is revoked. |
| `POST /api/keys/revoke` | Revokes a key (`id`) and returns the state. |

### Payments

| Route | What it does |
|---|---|
| `GET /api/wallet` | Returns the wallet's address, balance and totals. |
| `GET /api/payments` | Returns the payment journal. |
| `GET /api/wallet/binding-statement` | Returns the text a wallet at `address` signs to be paid in place of the node's own wallet. 400 for an address that is not `0x` and 40 hexadecimal digits. |
| `POST /api/payments/disclosure` | Accepts the payment disclosure at its `version`. 409 for a version that is not in force. |
| `POST /api/wallet/recovery-key` | Returns the wallet's private key, only with `confirm: true`; `null` when there is no wallet. |
| `POST /api/wallet/withdraw` | Sends `amount` (USDC base units) from the node's wallet `to` an address, only with `confirm: true`. 409 with no wallet, no RPC server, or when the send fails. |

### Activity

| Route | What it does |
|---|---|
| `GET /api/activity/export` | Downloads the activity of the last `days` (7, 30 or 90) as CSV, by UTC day, peer and model. |
| `GET /api/payments/export` | Downloads every payment as CSV. |

### Desktop

| Route | What it does |
|---|---|
| `POST /api/updates/check` | Checks for an update now and downloads it in the background. 409 outside the packaged desktop app. |
| `POST /api/updates/install` | Closes the node, applies the downloaded update and relaunches. 409 when no update is ready. |
| `POST /api/dialog/pick` | Opens a native picker for a `directory` or a `file` and returns `{ path, canceled }`. |
| `POST /api/external-link` | Holds a `magnet:` or `uswarm://model/` link for the page, as the desktop app does when the system opens one. 400 for any other link. |
| `DELETE /api/external-link` | Drops the held link (`?id=`, or whichever is held) and returns the state. |

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [The command line](05-cli.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [Build on µSwarm](07-build-on-uswarm.md) →
