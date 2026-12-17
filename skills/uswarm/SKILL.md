---
name: uswarm
description: Run local, peer-to-peer, and multi-GPU pooled LLM inference (OpenAI and Anthropic compatible) through a running µSwarm (uSwarm) node. Use whenever an agent wants local or peer-served chat completions, embeddings, tool calls or vision, or to start and manage a µSwarm GPU Pool.
---

# µSwarm: local and peer-to-peer LLM inference

**µSwarm** exposes both **OpenAI-compatible** (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/models`) and **Anthropic-compatible** (`/v1/messages`) endpoints on localhost. A request is answered by an engine on this machine when it has the model (in the default `"auto"` mode), otherwise by the best peer that serves it: a member of your private groups, or, unless the node is out of the public network, any peer.

## 1. Detect a running node

Desktop app defaults to `http://127.0.0.1:47600`; CLI node (`npm start`) defaults to `http://127.0.0.1:8000`. Probe `/api/state`, which only a µSwarm node answers with its `peer_id`: other servers (vLLM also defaults to port 8000) answer `/v1/models` too.

```bash
USWARM_URL=""
for port in 47600 8000; do
  if curl -sf "http://127.0.0.1:${port}/api/state" 2>/dev/null | grep -q '"peer_id"'; then
    USWARM_URL="http://127.0.0.1:${port}"
    break
  fi
done
echo "µSwarm: ${USWARM_URL:-not running}"
```

### From the command line

`uswarm status`, `uswarm models`, `uswarm chat "question"` and `uswarm doctor` do the same from a shell (`npm start -- <command>` in a copy of the repository); add `--url` for another port and `--json` for scripts ([The command line](https://github.com/bradAGI/uswarm/blob/main/docs/05-cli.md)). [Build on µSwarm](https://github.com/bradAGI/uswarm/blob/main/docs/07-build-on-uswarm.md) has a sample for each way to build on a node, including the typed client `ApiClient`.

## 2. Discover models

```bash
# Standard OpenAI model list
curl -s "${USWARM_URL}/v1/models" | jq '.data[] | {id, capabilities: .uswarm.capabilities}'

# Full node state (local engines, active GPU pool, connected peers, network listings)
curl -s "${USWARM_URL}/api/state" | jq '{
  peers: (.peers | length),
  local_models: [.engines[].models[] | {name, id: .model_id, shared}],
  network_listings: [.network_listings[] | {listing_id, name, providers, best_tps: .best_tokens_per_second}],
  gpu_pool: {status: .pipeline.status, model: .pipeline.model, stages: (.pipeline.stages | length), tps: .pipeline.metrics.tokens_per_second}
}'
```

**Model naming rules:**
- Omit `model` to use a model on this machine; with none there, the request is refused.
- Pass a model's name (`id` in `/v1/models`) or its exact `model_id` (`uswarm.model_id` there) to target one exact set of weights.
- Pass a listing ID (`hf:org/repo`, e.g. `hf:Qwen/Qwen3-32B`) to route across any peer serving that model.

## 3. Run inference

### OpenAI chat completions

```bash
curl -s "${USWARM_URL}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "hf:Qwen/Qwen3-32B",
    "messages": [{"role": "user", "content": "Explain pipelined LLM inference in 3 bullets."}],
    "max_tokens": 512,
    "provider": { "sort": "throughput" }
  }'
```

```python
from openai import OpenAI

client = OpenAI(base_url=f"{USWARM_URL}/v1", api_key="uswarm")
resp = client.chat.completions.create(
    model="hf:Qwen/Qwen3-32B",
    messages=[{"role": "user", "content": "Write a fast Python merge sort."}],
    max_tokens=512,
)
print(resp.choices[0].message.content)
```

### Anthropic messages

```bash
# Point Claude Code at µSwarm. It asks for Claude models by name, which no node serves, so name
# one the node does serve for both its main and its small model:
ANTHROPIC_BASE_URL="${USWARM_URL}" ANTHROPIC_API_KEY="uswarm" \
  ANTHROPIC_MODEL="hf:Qwen/Qwen3-32B" ANTHROPIC_DEFAULT_HAIKU_MODEL="hf:Qwen/Qwen3-32B" claude

# Or call /v1/messages directly:
curl -s "${USWARM_URL}/v1/messages" \
  -H "Content-Type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "hf:Qwen/Qwen3-32B",
    "max_tokens": 512,
    "messages": [{"role": "user", "content": "Hello from Anthropic API!"}]
  }'
```

### Embeddings

```bash
curl -s "${USWARM_URL}/v1/embeddings" \
  -H "Content-Type: application/json" \
  -d '{"model": "nomic-embed-text", "input": ["first chunk", "second chunk"]}'
```

## 4. Routing, precision and thinking

| Field | Values / Behavior |
|---|---|
| `mode` | `"auto"` (default: local first, else peers), `"local"`, or `"p2p"` |
| `provider.sort` | `"throughput"` (fastest tok/s), `"latency"` (lowest TTFT), `"price"` (lowest cost), or omitted (balanced) |
| `provider.order`, `provider.only`, `provider.ignore` | Peers by peer id: ask these first, only these, or never these |
| `provider.allow_fallbacks` | `false`: only the peers in `order`, or only the best-ranked one when it names none |
| `provider.max_price` | `{ "prompt", "completion" }` per million tokens: the most this request pays a peer |
| `provider.quantizations` | Filter copies by precision: `["int4", "fp4", "fp8", "bf16", "fp16", ...]` |
| `uswarm.min_bits_per_weight` | Minimum effective weight precision (e.g. `4` or `8`) |
| `models` | Ordered fallback list of up to 8 model/listing IDs |
| `reasoning_effort` | `"none"` disables thinking on reasoning models (Anthropic: `"thinking": {"type": "disabled"}`); `uswarm.capabilities` in `/v1/models` includes `thinking` for a model known to reason |
| `temperature`, `top_p`, `frequency_penalty`, `presence_penalty`, `seed`, `stop` | Passed to the engine; which ones a model's engine honors is `sampling` on its entry in `/api/state` (a GPU Pool model reads `temperature`, `top_p` and `seed`) |

## 5. Control a GPU Pool

A GPU Pool splits one model too large for one device by layers across Apple Silicon (MLX) and
NVIDIA or AMD (`pipeline_backend` `torch`) machines; each downloads only its own layers. Shielded
privacy, on by default, keeps the first and last layers on this machine, so helpers never get the
prompt or reply as text, except with `pipeline_all_cloud`, which runs every layer elsewhere and
turns shielding off.

```bash
# Model (Hugging Face repo id or local snapshot folder), where helpers come from, and an optional memory cap in GB (0 = auto)
curl -s -X PUT "${USWARM_URL}/api/settings" \
  -H "Content-Type: application/json" \
  -d '{
    "pipeline_model_dir": "Qwen/Qwen3-32B",
    "pipeline_swarm": "auto",
    "pipeline_max_vram_gb": 24
  }'

# Start it: at once if it fits, else once enough helpers join
curl -s -X POST "${USWARM_URL}/api/pipeline/start" -H "Content-Type: application/json" -d '{}'

# Stop it
curl -s -X POST "${USWARM_URL}/api/pipeline/stop" -H "Content-Type: application/json" -d '{}'
```

## 6. Read the answer and handle errors

Every answer carries a `uswarm` object (its fields cross the wire and keep their names): `mode` (`local` or
`p2p`), `peer` and `nickname` of who answered, `model_id`, `price`, `cost` in base units of credit
(10,000 to a credit), `first_token_ms`, `tokens_per_second` and `truncated`. A stream carries it in
its last chunk (OpenAI) or its `message_delta` event (Anthropic).

| Status | Meaning | What to do |
|---|---|---|
| 400 | Malformed, over a limit, or no peer serving the model can do what it needs (tools, images) | Fix the request, or pick another model |
| 404 | Nobody serves the model, or the route left nobody | Pick a model from `/v1/models`, or loosen `provider` |
| 422 | Every peer declined the request after its content check | Rephrase, or use a local model |
| 502 with `code: insufficient_credit` | Every peer refused for lack of credit; `retry_max_tokens` is the longest reply that fits | Retry with `max_tokens` at most `retry_max_tokens`, or use a local model |
| 502 | Any other engine or peer failure | Retry later |
| 503 | Every peer was busy | Retry later |

When something fails, `GET /api/logs?level=warn` returns the node's recent log lines (kept in memory, at most 1,000).

A reply cut short after it began has `finish_reason` `"length"` and `uswarm.truncated` `true`.
Details: [Errors](https://github.com/bradAGI/uswarm/blob/main/docs/06-api.md#errors).

## 7. A node on another machine

Ask its owner for an API key, and send it as `Authorization: Bearer sk-uswarm-…` to the address of
its keyed listener (`api_listen`), which serves the inference routes and `/v1/models` only
([API keys](https://github.com/bradAGI/uswarm/blob/main/docs/06-api.md#api-keys)).
