---
name: uswarm
description: Run local, peer-to-peer, and multi-GPU pooled LLM inference (OpenAI and Anthropic compatible) through a running µSwarm (uSwarm) node. Use whenever an agent wants free/local/swarm chat completions, embeddings, tool calls, vision, or to start/manage a multi-GPU µSwarm pool.
---

# µSwarm — Local & P2P Swarm LLM Inference

**µSwarm** exposes both **OpenAI-compatible** (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/models`) and **Anthropic-compatible** (`/v1/messages`) endpoints on localhost. A request is answered by an engine on this machine when it has the model (in the default `"auto"` mode), otherwise by the best peer that serves it: a member of your private groups, or, unless the node is out of the public network, any peer.

## 1. Detect a Running µSwarm Node

Desktop app defaults to `http://127.0.0.1:47600`; CLI node (`npm start`) defaults to `http://127.0.0.1:8000`. Probe `/api/state`, which only a µSwarm node answers with its `peer_id`: other servers (vLLM also defaults to port 8000) answer `/v1/models` too.

```bash
USWARM_URL=""
for port in 47600 8000; do
  if curl -sf "http://127.0.0.1:${port}/api/state" 2>/dev/null | grep -q '"peer_id"'; then
    USWARM_URL="http://127.0.0.1:${port}"
    break
  fi
done
echo "uSwarm: ${USWARM_URL:-not running}"
```

### From the command line

A copy of µSwarm has the same checks as commands (`npm start -- <command>` in the repository, `uswarm <command>` once linked or where the installer put it): `status` for engines, peers and credit, `models` for the names a request can use, and `chat "question"` for one answer streamed with who served it; `doctor` checks a node and says what to fix, and `config`, `keys` and `models share|unshare|pull|delete` change it. Add `--url` for a node on another port and `--json` for machine-readable output ([docs/05-cli.md](https://github.com/bradAGI/uswarm/blob/main/docs/05-cli.md)).

From TypeScript in a copy of the repository, `ApiClient` in `src/shared/protocol/api-client.ts` (generated from the OpenAPI spec) calls every route typed, with the state as `NodeState` ([Typed client](https://github.com/bradAGI/uswarm/blob/main/docs/06-api.md#typed-client)).

[Build on µSwarm](https://github.com/bradAGI/uswarm/blob/main/docs/07-build-on-uswarm.md) has a checked sample for each way to build on a node: the OpenAI and Anthropic SDKs, `ApiClient`, `startApp`, the CLI's `--json`, and `/healthz`, `/readyz`, `/metrics` and `/api/events`.

## 2. Discover Available Models (Local, Pooled & Network)

```bash
# Standard OpenAI model list
curl -s "${USWARM_URL}/v1/models" | jq '.data[] | {id, capabilities: .sidecar.capabilities}'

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
- Pass a model's name (`id` in `/v1/models`) or its exact `model_id` (`sidecar.model_id` there) to target one exact set of weights.
- Pass a listing ID (`hf:org/repo`, e.g. `hf:Qwen/Qwen3-32B`) to route across any peer serving that model.

## 3. Run Inference

### OpenAI Chat Completions (`curl` / Python / Node)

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

### Anthropic Messages API (works with Claude Code & Anthropic SDKs)

```bash
# Point Claude Code at µSwarm. It asks for Claude models by name, which no node serves, so name
# one the node does serve for every request:
ANTHROPIC_BASE_URL="${USWARM_URL}" ANTHROPIC_API_KEY="uswarm" \
  ANTHROPIC_MODEL="hf:Qwen/Qwen3-32B" ANTHROPIC_SMALL_FAST_MODEL="hf:Qwen/Qwen3-32B" claude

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

## 4. Routing, Precision & Thinking Controls

| Field | Values / Behavior |
|---|---|
| `mode` | `"auto"` (default: local first, else peers), `"local"`, or `"p2p"` |
| `provider.sort` | `"throughput"` (fastest tok/s), `"latency"` (lowest TTFT), `"price"` (lowest cost), or omitted (balanced) |
| `provider.quantizations` | Filter copies by precision: `["int4", "fp4", "fp8", "bf16", "fp16", ...]` |
| `sidecar.min_bits_per_weight` | Minimum effective weight precision (e.g. `4` or `8`) |
| `models` | Ordered fallback list of up to 8 model/listing IDs |
| `reasoning_effort` | `"none"` disables thinking on reasoning models (Anthropic: `"thinking": {"type": "disabled"}`) |

## 5. Control Multi-GPU Swarms (Huge Models)

To pool GPUs across Apple Silicon (MLX) and NVIDIA/AMD (CUDA/ROCm) for a model larger than one device — with **Shielded Head-and-Tail Privacy** (prompts never leave Head), **minimum-hop packing**, and **shard-only downloads**:

```bash
# Configure model (Hugging Face repo ID or local snapshot folder), swarm scope, and optional unified-memory cap (GB)
curl -s -X PUT "${USWARM_URL}/api/settings" \
  -H "Content-Type: application/json" \
  -d '{
    "pipeline_model_dir": "Qwen/Qwen3-32B",
    "pipeline_swarm": "auto",
    "pipeline_max_vram_gb": 24
  }'

# Start the GPU swarm (starts immediately if it fits, or opens a waiting swarm that auto-launches as helpers join)
curl -s -X POST "${USWARM_URL}/api/pipeline/start" -H "Content-Type: application/json" -d '{}'

# Stop the GPU swarm
curl -s -X POST "${USWARM_URL}/api/pipeline/stop" -H "Content-Type: application/json" -d '{}'
```
