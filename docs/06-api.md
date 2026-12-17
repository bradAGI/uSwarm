# Local API (OpenAI and Anthropic)

A node answers OpenAI-style and Anthropic-style clients on `http://localhost:8000` (the desktop app:
`http://localhost:47600`). An engine on this device answers when it has the model, else a peer that
serves it. Billing and receipts are the same whichever API the client speaks. Requests from peers
and API keys also go through the content check; the owner's own requests never do.

The [OpenAPI 3.2 spec](openapi.yaml) gives every route's fields and statuses. `npm run docs:api`
builds a browsable copy (`docs/api-reference.html`), published from `main` at
[bradagi.github.io/uswarm](https://bradagi.github.io/uswarm/), and `npm run docs:api:lint` validates
it. [Build on µSwarm](07-build-on-uswarm.md) shows how to use the API from an app or a script.

A node has two listeners:

| Listener | Address | Who gets in | Serves |
|---|---|---|---|
| Control listener | `--port`, loopback by default | This machine; from another machine, only with the [control token](#authentication) | Everything on this page, and the page itself |
| Keyed listener | `api_listen`, off by default | Holders of an [API key](#api-keys) | The inference routes and `GET /v1/models` |

## Inference routes

| Route | Format | Supported |
|---|---|---|
| `POST /v1/chat/completions` | OpenAI | `messages` with text or a list of parts (`text`, `image_url` as a `data:` URL), roles `system`, `developer`, `user`, `assistant` (with `tool_calls`) and `tool` (with `tool_call_id`); `tools`, `tool_choice`, `parallel_tool_calls`; `temperature` (0 to 2), `top_p`, `seed`, `stop`, `frequency_penalty`, `presence_penalty`; `max_tokens` or `max_completion_tokens` (default 512); `response_format` (`json_object`, `json_schema`); `reasoning_effort: "none"` to turn a thinking model's thinking off; `stream` and `stream_options.include_usage`. Replies carry `tool_calls` with `finish_reason: "tool_calls"`, and a thinking model's reasoning as `reasoning_content`. `n` must be 1; `logprobs` is refused |
| `POST /v1/completions` | OpenAI | `prompt` (one text), `max_tokens` (default 16), the sampling fields above, `stream`. `echo`, `suffix`, `best_of` and `n` above 1 are refused |
| `POST /v1/embeddings` | OpenAI | `input` as a text or a list of up to 256 texts, `encoding_format` `float` or `base64`. Token arrays, `dimensions` and `stream: true` are refused. 502 when the answer stopped before every input was embedded |
| `POST /v1/messages` | Anthropic | `system`, `messages` with `text`, `image` (base64 source), `tool_use` and `tool_result` blocks, `tools` (custom tools only; a server tool is refused), `tool_choice` (`auto`, `any`, `tool`, `none`, `disable_parallel_tool_use`), `max_tokens` (required), `temperature` (0 to 2), `top_p`, `stop_sequences`, `thinking: {"type": "disabled"}`, `stream` with Anthropic's event sequence. `top_k` and `metadata` are ignored. `stop_reason` is `end_turn`, `max_tokens` or `tool_use`; a matched stop sequence reads as `end_turn`, because OpenAI-compatible engines do not say which stop ended a reply. `x-api-key` and `anthropic-version` are accepted and ignored on the control listener |
| `GET /v1/models` | both | OpenAI's list, with `uswarm.capabilities` per model (`chat`, `completions`, `embeddings`, `tools`, `images`, `thinking`, found by asking the engine once, `thinking` also from its chat template or Ollama; `null` for a model of yours not asked yet, which happens once you share it). A request with an `anthropic-version` header gets Anthropic's list |

Unknown fields are ignored and never passed on. Images travel inside the request as `data:` URLs; a
node fetches no URLs. What an engine can do depends on how it was started: llama-server needs
`--jinja` for tools (the default in recent builds), `--mmproj` for images and `--embedding` to embed,
and `--reasoning-format deepseek` separates reasoning from the answer; vLLM needs
`--enable-auto-tool-choice`. Thinking is turned off through the chat template's `enable_thinking`
(llama-server, mlx_lm.server, vLLM) and `reasoning_effort` (Ollama); an engine that knows neither
just thinks.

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

No key is checked on the control listener, but SDKs insist on one, so give any:

- OpenAI SDKs: `new OpenAI({ baseURL: "http://localhost:8000/v1", apiKey: "unused" })` (Python:
  `OpenAI(base_url="http://localhost:8000/v1", api_key="unused")`), or set `OPENAI_BASE_URL`.
- Anthropic SDKs: `new Anthropic({ baseURL: "http://localhost:8000", apiKey: "unused" })` (Python:
  `Anthropic(base_url="http://localhost:8000", api_key="unused")`), or set `ANTHROPIC_BASE_URL`. The
  SDK adds `/v1` itself.
- Open WebUI: Admin Settings → Connections → OpenAI API, URL `http://localhost:8000/v1` and any key.
  The node answers only requests addressed to `localhost`, so a container must share the host's
  network (`--network host`); `host.docker.internal` is refused. A node started with
  `--host 0.0.0.0` takes the control token as the key.

### `model` and `mode`

`model` is a model name or id from `GET /v1/models`, or a [listing](#listings). An id names one exact
model. A name can be shared by several: it then means the model on this device, else the one the most
peers serve under that name. Without `model`, the first model on this device answers; with none
there, the answer is 400.

`mode` is `"auto"` (the default: this device if it has the model, else a peer), `"local"` or `"p2p"`.
Through an API key, `"p2p"` reads as `"auto"`. A peer is asked only if its catalog says its model can
do what the request needs (tools, images, embeddings).

### The `uswarm` object

Every answer adds a `uswarm` object that says who answered and what it cost. A stream carries it in
its closing chunk (OpenAI) or its `message_delta` event (Anthropic).

| Field | Meaning |
|---|---|
| `mode` | `local` or `p2p` |
| `peer`, `nickname` | The peer that answered; absent for this device |
| `price` | `{ input, output }`, base units of credit per million tokens read and written; `null` for this device |
| `cost` | What the request cost, prompt and reply, in base units |
| `model_id` | The exact model that answered |
| `first_token_ms` | Milliseconds from the request to the first piece of the reply; `null` when none came |
| `tokens_per_second` | Tokens written per second from that first piece to the end; `null` when nothing was measured |
| `truncated` | `true` when the reply stopped before it was finished |

Amounts of credit in the API are whole base units, 10,000 to a credit ([Economy](10-economy.md)).

### Limits

A request past a limit is refused with 400 and says which. The limits are in
`src/shared/protocol/inference-request.ts`.

| Limit | Value |
|---|---|
| Images | 8, of 2 MiB each |
| Tools | 128 |
| Messages | 256 |
| Stop sequences | 16 |
| JSON schemas (and an Anthropic `tool_use` input) | 64 KiB, nested at most 32 deep |
| Inputs to embed | 256 |
| Peer ids per routing list | 64 |
| Fallback models (`models`) | 8 |
| The whole request | 6 MiB, counted as UTF-8 as it crosses to a peer, where a quote or a backslash takes four bytes |

A body over 8 MiB is refused before it is read, with 413.

## Listings

`model` may name a listing: `hf:` and the Hugging Face repository the copies declare they were
converted from, in any case (`hf:Qwen/Qwen3-0.6B` and `hf:qwen/qwen3-0.6b` are the same listing).
[What counts as the same model](01-how-it-works.md#what-counts-as-the-same-model) explains how copies
are grouped. The request goes to whichever copy the route picks, this device's first. Each reply is
billed and receipted as the exact file that gave it, named by `uswarm.model_id` and the response's
`model`. `provider.quantizations` and `uswarm.min_bits_per_weight` narrow the copies.

The state lists listings as `network_listings` and `local_listings`, beside the per-file
`network_models`. The `State` schema in the spec and `src/shared/protocol/node-state.ts` give every
field.

## Routing

Every inference route takes OpenRouter's routing fields where they mean something on this network.
They choose among peers only: an engine on this device still answers first in `"auto"` mode, and none
of this is sent to a peer. How peers are ranked is in
[Choosing a peer](09-choosing-peers.md#choosing-a-peer).

| Field | Meaning here |
|---|---|
| `provider.sort` | `"price"` (the most the request could cost with each peer), `"throughput"` (measured tokens per second), `"latency"` (measured time to first token), or `{ "by": ... }`. Left out, the order is balanced. `partition` may only be `"model"`. `route_sorts` in the state lists the values |
| `provider.order` | Peer ids asked first, in this order; the rest follow by the sort |
| `provider.only`, `provider.ignore` | Peer ids: the only peers asked, and peers never asked. Peers are named by peer id (32 hexadecimal digits, `peer_id` in the state), because nicknames are not unique |
| `provider.allow_fallbacks` | `false` asks only the peers in `order`, or the one ranked first when `order` names none |
| `provider.require_parameters` | Taken, either value: a peer is only asked when its catalog says it can do everything the request needs |
| `provider.data_collection: "allow"`, `provider.zdr: false`, `provider.enforce_distillable_text: false` | Taken; they ask for nothing |
| `models` | Models to try in order after `model`. The next is tried only when the one before found nobody to answer before any reply arrived. A reply that has begun is never continued with another model. When every model fails, the last failure is the answer |
| `provider.max_price` | `{ "prompt", "completion" }`, either part optional: the most this request pays per million tokens read and written, on top of `max_price` and `price_cap_per_million` ([Settings](16-settings.md)). Each 1 is read as 1,000,000 base units (100 credits), so `{ "prompt": 0.1, "completion": 0.4 }` is 10 and 40 credits per million |
| `provider.quantizations` | OpenRouter's levels a copy may be in: `int4`, `int8`, `fp4` (also takes `mxfp4` and `nvfp4`), `mxfp4`, `nvfp4`, `fp6`, `fp8` (also takes `mxfp8`), `mxfp8`, `fp16`, `bf16`, `fp32`, and `unknown` for a copy that states none. A copy's level is the scheme and width of its claimed `quantization` (`Q4_K_M` is `int4`, `Q8_0` is `int8`); one in no level, such as `Q5_K_M`, matches no list |
| `uswarm.min_bits_per_weight` | The fewest bits per weight a copy may have, by its catalog's claim; a copy that states none is left out |
| `uswarm.trust_scope` | Maximum trust tier allowed to answer the request (`"local"`: on-device loopback engines only; `"own"`: paired devices and configured LAN engines; `"groups"`: paired devices and private group members; `"public"`: any peer). Enforced across local pools, whole-model peers and failover; refused with 404 rather than widened |

Refused with 400, because no node can honor them: `provider.max_price.image` and `.request`, a
`max_price` part not above 0 or finer than a base unit (more than 6 decimals), an unknown
quantization level, `provider.preferred_min_throughput` and `provider.preferred_max_latency` (use
`sort`), `provider.data_collection: "deny"`, `provider.zdr: true`,
`provider.enforce_distillable_text: true`, `provider.sort.partition: "none"`, and any other
`provider` or `uswarm` field (for one release, the same object under its deprecated earlier name is still read where `uswarm` is not given; see the CHANGELOG). OpenRouter's `:nitro` and `:floor` suffixes are not read; they are part
of the name.

A request whose own routing leaves no peer that serves the model is answered with 404, and nobody is
asked.

A copy's `quantization` is `{ label, bits, scheme }`, or `null` when nothing states it. How it is read
from the weights is in [How it works](01-how-it-works.md).

## Errors

The inference routes answer errors in their API's own shape: OpenAI's
`{ "error": { "message", "type" } }`, or Anthropic's `{ "type": "error", "error": { "type", "message" } }`
on `/v1/messages` and for any request with an `anthropic-version` header.

A request that fails before any of its reply is answered with:

| Status | When |
|---|---|
| 400 | The request is malformed, a limit is passed, or no peer serving the model can do what it needs |
| 401 | No control token, from another machine; no API key, on the keyed listener |
| 403 | A `Host` other than `localhost`, a foreign `Origin`, or a model the API key does not allow |
| 404 | Nobody serves the model, or the request's routing leaves nobody |
| 413 | The body is over 8 MiB |
| 415 | The body is not `application/json` |
| 422 | Every peer declined the request after its content check |
| 429 | An API key's limit is reached; `Retry-After` says when to try again |
| 502 | Any other failure of an engine or of the peers |
| 503 | Every peer was busy |

When every peer refused for lack of credit, the 502 also carries `"code": "insufficient_credit"` and
`retry_max_tokens`: the longest `max_tokens` whose worst case fits the credit those peers extend to
you, or `null` when not even one token does.

A request that fails after part of the reply was sent ends where it stopped: `finish_reason`
`"length"` (`stop_reason` `"max_tokens"`), `uswarm.truncated` `true`, and no usage. Closing the
connection cancels the request, streamed or not, and the engine stops, on your device or the peer's.

The node's own routes (`/api/*`, `/healthz`, `/readyz`, `/metrics`) answer
[RFC 9457](https://www.rfc-editor.org/rfc/rfc9457) Problem Details, as `application/problem+json`:

```json
{
  "type": "urn:uswarm:problem:invalid_settings",
  "title": "Invalid settings",
  "status": 400,
  "detail": "Invalid settings: nickname: Must be 24 characters or less",
  "code": "invalid_settings",
  "instance": "/api/settings",
  "errors": { "nickname": "Must be 24 characters or less" },
  "error": { "message": "Invalid settings: nickname: Must be 24 characters or less", "type": "invalid_request_error", "errors": { "nickname": "Must be 24 characters or less" } }
}
```

`code` is the one to act on: a stable word from the spec's `ErrorCode`
(`src/server/core/error-codes.ts`). `type` is the code as a URI, an identifier rather than a page.
`detail` says what went wrong this time. `errors` (a refused settings change) carries details. `error` repeats the message in OpenAI's shape. A failure inside the node is
`internal_error`, 500, with nothing of what went wrong; the log has the rest.

Every answer, on both listeners, carries an `x-request-id` header: the client's own when it sends one
of 1 to 128 letters, digits and `-_.:@/+=`, else a new UUID. A Problem Details body names it as
`request_id`, and every log line about the request carries it.

## Authentication

The control listener listens on loopback by default. A request from this machine needs no
authentication, only to be addressed to `localhost`, `127.0.0.1` or `[::1]`. When the node listens
beyond loopback (`--host 0.0.0.0`, as the container image does), a request from another machine must
carry the node's **control token**. The token is made at the first such start, kept in
`control-token` in the data directory, and printed to the log. Send it as
`Authorization: Bearer <token>` or `x-api-key: <token>`, or open `http://<host>:<port>/?token=<token>`
once in a browser, which sets an `HttpOnly`, `SameSite=Strict` cookie. Without it the answer is 401,
on every route but `/healthz` and `/readyz`. The command line's `status`, `models`, `config`, `keys`,
`chat` and `doctor` send it from `USWARM_CONTROL_TOKEN` ([The command line](05-cli.md)).

The token opens everything on the node: keep it secret, and use
[API keys](#api-keys) to share inference.

## API keys

To let someone else use your node, give them a key. The keyed listener, on the address `api_listen`
names (`--api-listen 127.0.0.1:8090`, or Settings → API), serves only the inference routes and
`GET /v1/models`, and only to a request that carries a key, as `Authorization: Bearer <key>` or
`x-api-key: <key>`. Everything else is 404 with a key, 401 without one. It answers whatever host a
request names, so a proxy or a tunnel can reach it. It does not encrypt: from beyond this machine,
put TLS in front of it ([Run on a server](12-server.md#letting-others-use-your-node)). There is no
default address; `0.0.0.0` is taken only when you write it.

```bash
curl http://localhost:8000/api/keys -H "Content-Type: application/json" \
  -d '{"name":"alice","limits":{"requests_per_minute":20,"tokens_per_day":200000,"max_price_per_million":2000000,"models":["qwen2.5:0.5b"]}}'
# {"id":"…","key":"sk-uswarm-…"}   the key is shown this once
curl http://localhost:8000/api/keys/revoke -H "Content-Type: application/json" -d '{"id":"…"}'
```

`uswarm keys create <name>` does the same from the command line. Keys are made and revoked only on the
control listener. A key is 256 random bits, shown once; the node keeps only its SHA-256, in
`api-keys.json`, readable by its owner only, and compares keys in constant time. A `name` is at most 64
characters. At most 64 keys are kept; a new one past that replaces the oldest revoked one, and 409
when none is revoked. Each limit is optional:

| Limit | Meaning |
|---|---|
| `requests_per_minute` | Requests let in over any 60 seconds; past it, 429 with `Retry-After`. Counted when let in, whatever then happens |
| `tokens_per_day` | Tokens read and written in a UTC day, counted as a peer request is billed. Requests in flight hold their tokens against the day. A reply is cut to what is left; 429 with `Retry-After` until midnight UTC when the prompt alone does not fit |
| `max_price_per_million` | The most a peer may ask, in base units per million tokens read and per million written, each by itself, on top of the node's own limits and any `provider.max_price`. A request it leaves no peer for is 404 |
| `models` | 1 to 64 model names, ids or listings, each at most 256 characters, that a request may name in `model` and `models`, written exactly. `GET /v1/models` lists only these. 403 otherwise, and for a request that names no model |

A request through a key is routed as yours would be, your engines first, then peers on your credit,
except that:

- its text goes through the content check as a peer's does (422 when declined; nothing of it is
  logged or kept);
- a request with images is refused with 400 unless `peer_images` is on;
- limits are checked before the body is read, so a request over one reaches no engine;
- spot checks that follow it are billed to you, not to the key.

The state's `api_keys` holds the listener's `url` (or `error`) and each key's `id`, `name`, `prefix`,
`created_at`, `revoked`, `limits` and its use `today` and over the `last_30_days`. Use is kept by UTC
day for 90 days.

## Typed client

`src/shared/protocol/api-client.ts` is a typed client for every route in the spec, generated from
[openapi.yaml](openapi.yaml) by `npm run api:client` and committed beside it
(`tests/packaging/api-client.test.ts` keeps them in step). The command line and the page call the
node through it. Each operation is a method named by its `operationId`. `getState()` and every route
that answers with the state resolve to `NodeState` (`src/shared/protocol/node-state.ts`). It is plain
TypeScript with no dependency:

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

A refusal throws `ApiError`, with the node's `detail` as its message, `status`, `code` and, for a
refused settings change, `errors`. A route that streams or answers with a file (`/api/events`,
`/metrics`, the CSV exports, a streamed chat) resolves to the `Response`, as
`send(operationId, { query, body })` does for any route; `url(operationId, query)` gives a route's URL.

## Every route

Every operation the node answers, grouped as the spec groups them. Answers are JSON unless the row
says otherwise. Every `POST` and `PUT` takes a JSON object, even where the route reads nothing from
it. `GET /` and the files it loads serve the page.

### OpenAI

| Route | What it does |
|---|---|
| `POST /v1/chat/completions` | Chat, in OpenAI's shape ([Inference routes](#inference-routes)). |
| `POST /v1/completions` | Completes one `prompt`, in OpenAI's legacy shape. |
| `POST /v1/embeddings` | Embeds a text or up to 256 texts. Never streamed. |

### Anthropic

| Route | What it does |
|---|---|
| `POST /v1/messages` | Anthropic's Messages, routed, billed and checked like an OpenAI request. |

### Models

| Route | What it does |
|---|---|
| `GET /v1/models` | The models on this device and the network. Through a key, only those it allows. |

### Health

| Route | What it does |
|---|---|
| `GET /healthz` | 200 `{ "status": "ok" }` whenever the process answers. No control token needed. |
| `GET /readyz` | 200 with each check when the node has joined the network and at least one engine it lists answers (or it lists none); else 503 with a `not_ready` problem and its `checks`. No control token needed. |

### Metrics

| Route | What it does |
|---|---|
| `GET /metrics` | Prometheus text: `http_server_request_duration_seconds`, request, token and credit counters by role (`local`, `asked`, `served`), peers, shared models, engines, readiness, and the ledger's credit in base units. Guarded like `/api/*`. |

### State

| Route | What it does |
|---|---|
| `GET /api/state` | Everything the page draws, as one object. |
| `GET /api/events` | The state as server-sent events: whole first, then after every change, merged over 50 ms; beside it, named events (`peer.connected`, `peer.disconnected`, `engine.up`, `engine.down`, `download.progress`, `download.finished`, `request.served`). A client more than 2 MiB behind is dropped. 503 when 32 streams are open. |

### Settings

| Route | What it does |
|---|---|
| `PUT /api/settings` | Changes the settings named and returns the state. An unknown setting or a bad value is 400 (`invalid_settings`), nothing saved, with `errors` naming each setting at fault ([Settings](16-settings.md)). |
| `GET /api/settings/defaults` | Every setting's default, as a new node starts with it, never `engine_keys`; changes nothing. |
| `GET /api/engines` | Looks for inference servers at their default addresses on this machine, and their models. |
| `POST /api/refresh` | Asks every engine again which models it serves, and returns the state. |
| `POST /api/sharing/toggle` | Pauses serving peers, or resumes it, and returns the state. |

### Downloads

Model files move between peers over iroh QUIC streams and are checked against their fingerprint.
A node can seed files from `models_dir` with no engine running (`seed_models_dir`,
`share_model_files`). Only weight, config, tokenizer and card files are written: an allowlist that
takes no code or pickle files. The state carries `downloads`, `models_dir`, `seeded_models` and
`swarm_models`.

| Route | What it does |
|---|---|
| `POST /api/models/download` | Starts a verified download of one model (`model_id`, 64 hex digits) from peers; `allow_hf_fallback: true` pulls it from Hugging Face when no peer has it. 400 for a malformed id or a format that cannot be verified; 404 when no peer advertises it; 409 while it downloads, when no connected peer shares it, or when downloads are off. |
| `POST /api/models/download/cancel` | Cancels a running or paused download (`model_id`) and removes its partial files. |
| `POST /api/models/download/pause` | Stops a download that is fetching (`model_id`) and keeps its partial files; its status becomes `paused`. 404 when none is fetching. |
| `POST /api/models/download/resume` | Starts a paused download again from what it holds: a Hugging Face file by an HTTP Range request, a peer download from its saved pieces, each still checked by SHA-256 at the end. 404 when none is paused; 409 when no peer shares a peer download now. |
| `POST /api/models/download/dismiss` | Removes a finished, canceled or failed download from `downloads`. 409 for one still running. |
| `POST /api/models/reveal` | Shows a model's own file or folder in `models_dir` (`model_id`) in the file manager. Desktop app only (`shell.can_reveal_path`; 409 elsewhere); 404 when the model has no files there. Never takes a path. |
| `GET /api/models/card` | The model card (`README.md`) kept in a model's own folder (`model_id`), as `{ model_id, source, text, truncated }`, cut at 256 KiB. 404 when there is none. |
| `POST /api/models/find` | Looks up seeders of a model id or a Hugging Face repository (`query`) on the DHT and Nostr. |
| `GET /api/models/discover` | Searches peers and Hugging Face (`source`: `all`, `swarm` or `hf`; `format`; `sort`; `dir`; `limit` up to 200; `offset`), with peer counts beside each. |
| `GET /api/models/hf-files` | The files of a Hugging Face repository (`repo`, `revision`) that may be downloaded, with sizes and SHA-256 digests. A gated repository is listed with `hf_token`, sent to huggingface.co only. |
| `POST /api/models/pull-hf` | Pulls a Hugging Face repository into `models_dir`: from a peer that seeds it over iroh QUIC, else over HTTPS from Hugging Face. `auto_start` runs a GGUF when it lands; `auto_share` shares it. 409 for a repository of several GGUF files when `file` names none. |
| `POST /api/models/delete` | Deletes a model's files from `models_dir`, by `model_id` or `path`. 403 for a path outside it, 404 when nothing is there. |
| `GET /api/local-models` | The model files in `models_dir`, served or not. |

### Starter

| Route | What it does |
|---|---|
| `GET /api/starter` | Whether Ollama is installed and running, and which starter models are offered. |
| `POST /api/starter/start` | Starts `ollama serve`, which the node stops when it closes. 409 when Ollama already runs or is not installed. |
| `POST /api/starter/cancel` | Cancels the starter model's download. 409 when none is downloading. |
| `POST /api/starter/pull` | Downloads a starter `model` through Ollama, streaming progress as server-sent events that end with `{ "outcome" }` or `{ "error" }`. `share: true` offers it to peers. |

### Managed engine

A `llama-server` the node owns, bound to `127.0.0.1`. Each route answers 409 on a node started
without the managed engine.

| Route | What it does |
|---|---|
| `POST /api/managed-engine/install` | Uses an installed `llama-server`, or downloads the official release and checks its published SHA-256. |
| `POST /api/managed-engine/start` | Starts it on a `.gguf` in `models_dir` (`model_path`, or the first found), installing first if needed, and adds it to the engines. `ctx_size` and `gpu_layers` override `managed_ctx_size` and `managed_gpu_layers` for this run. 400 for a file that is not `.gguf` or is outside `models_dir`, or a value out of range; 409 when no GGUF is downloaded. |
| `POST /api/managed-engine/stop` | Stops it. |
| `POST /api/managed-engine/cancel` | Cancels the download and removes partial files. |
| `POST /api/managed-engine/uninstall` | Removes a `llama-server` µSwarm downloaded. 409 for one it did not. |

### Clusters

| Route | What it does |
|---|---|
| `POST /api/cluster/pairing` | Shows a pairing code, valid for 5 minutes, to type on another of your machines. |
| `POST /api/cluster/pair` | Pairs with a connected machine (`peer_id`) by the `code` it shows. 403 when the code is wrong. |
| `POST /api/cluster/start` | Starts the [cluster](14-cluster.md): `llama-server` here, with your other machines' memory. 409 until it has a model, helpers and your word that the network is trusted. |
| `POST /api/cluster/stop` | Stops the cluster. |
| `POST /api/pipeline/start` | Starts a [GPU Pool](15-pipeline-cluster.md). 409 on a node without GPU Pools, as for the other pipeline routes below. |
| `POST /api/pipeline/stop` | Stops the GPU Pool. |
| `POST /api/pipeline/env/install` | Installs the Python runtime the GPU Pool's workers run in. |
| `POST /api/pipeline/env/uninstall` | Removes that runtime. |
| `GET /api/pipeline/log` | Downloads the GPU Pool's log (the latest 1,000 events) as a text file. |
| `POST /api/pipeline/shards/clear` | Deletes the layer shards cached in the models folder, except those a running, starting or helped pool uses; returns what was removed, kept and freed. |

### Groups

A request the group rules refuse is 400 and says why. A node is in at most 16 groups; a name is 1 to 48
characters; a group lists at most 256 members.

| Route | What it does |
|---|---|
| `POST /api/groups` | Creates a private group (`name`). |
| `POST /api/groups/invite` | Adds a peer to a group you own and returns an invite only that peer can use. It holds the group's secret. |
| `POST /api/groups/remove` | Removes a peer from a group you own. |
| `POST /api/groups/join` | Joins a group with an `invite`. |
| `POST /api/groups/leave` | Leaves a group (`group_id`). |
| `PUT /api/groups/models` | Replaces the models shared with one group (`shared_models`). |

### Peers

| Route | What it does |
|---|---|
| `POST /api/peers/add` | Dials a peer at the `address` its owner handed on (its `state.swarm_address`) and waits up to 15 seconds: `{ connected, peer_id }`. 400 (`peer_address_refused`) for something that is no address, or this node's own. |

### API keys

| Route | What it does |
|---|---|
| `POST /api/keys` | Creates a key and returns it, the one time it is shown. 409 when 64 keys are kept and none is revoked. |
| `POST /api/keys/revoke` | Revokes a key (`id`) and returns the state. |

### Activity

| Route | What it does |
|---|---|
| `GET /api/activity/requests` | This node's own requests of the last `days` (7, 30 or 90), one per receipt, newest first, at most `limit` (500): peer, model, direction, tokens read and written, price and points in base units, with `total` and `truncated`. |
| `GET /api/activity/export` | The activity of the last `days` (7, 30 or 90) as CSV, by UTC day, peer and model; `served_credits` and `used_credits` in credits, `prompt_tokens` and `reply_tokens` both ways together. |
| `GET /api/logs` | The newest lines the node logged (kept in memory, at most 1,000), oldest first, at `level` (`error`, `warn`, `info`, `debug`) or more severe, at most `limit`. |

### Desktop

In the packaged desktop app, `state.shell.updates` is `{ status, version }`, with `progress` (0–100)
while `status` is `downloading`; `status` is `disabled`, `idle`, `checking`, `downloading`, `ready` or
`failed`.

| Route | What it does |
|---|---|
| `POST /api/updates/check` | Checks for an update now and downloads it in the background. 409 outside the packaged desktop app, or when updates are disabled. |
| `POST /api/updates/install` | Closes the node, applies the downloaded update and relaunches. 409 when no update is ready. |
| `POST /api/dialog/pick` | Opens a native picker for a `directory` or a `file` (`kind`, `title`, `default_path`, `extensions`) and returns `{ path, canceled }`. |
| `POST /api/external-link` | Holds a `uswarm://model/` link for the page, as the desktop app does when the system opens one. 400 for any other link. |
| `DELETE /api/external-link` | Drops the held link (`?id=`, or whichever is held) and returns the state. |

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [The command line](05-cli.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [Build on µSwarm](07-build-on-uswarm.md) →
