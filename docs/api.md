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

`model` is a model name or id from `GET /v1/models`; without one, the first model on this device answers. An id names one exact model. A name can be shared by several: it then means the model on this device, else the one the most peers serve under that name. `"mode"` is `"auto"` (default: this device if it has the model, else a peer), `"local"`, or `"p2p"`. A peer is asked only if its catalog says its model can do what the request needs (tools, images, embeddings); a peer that cannot, or that does not take images from peers, refuses with a reason the asking node matches, and the next one is asked. The response adds a `sidecar` object saying who answered: `mode` (`local` or `p2p`), for a peer its `peer` id and `nickname`, its `price` (`{ "input", "output" }`, in credits per million tokens read and written; `null` for this device) and the `credits` the request cost, prompt and reply, and `truncated`, which is `true` when the reply stopped before it was finished. A stream carries it in its closing chunk (OpenAI) or its `message_delta` event (Anthropic).

A request that fails before any of its reply is answered with an ordinary error status: 400 when the request is malformed or no peer serving the model can do what it needs, 404 when nobody serves the model, 503 when every peer was busy, 422 when every peer declined the request after its content check, 502 for any other failure of an engine or of the peers. When every peer refused for lack of credit, the 502's OpenAI error also carries `"code": "insufficient_credit"` and `retry_max_tokens`, the longest `max_tokens` whose worst case fits the credit those peers said they extend to you, or `null` when not even one token does. One that fails after part of the reply has been sent ends where it stopped: `finish_reason` `"length"` (`stop_reason` `"max_tokens"`), `sidecar.truncated` `true`, and no usage, because no engine reported one. Closing the connection cancels the request, streamed or not, and the engine stops generating, on your device or on the peer's.

The server listens on loopback only and has no authentication. `--host 0.0.0.0` changes the interface, but requests must still be addressed to `localhost`.
