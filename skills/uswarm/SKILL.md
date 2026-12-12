---
name: uswarm
description: Run local, peer-to-peer, and multi-GPU pooled LLM inference (OpenAI and Anthropic compatible) through a running µSwarm (uSwarm) node. Use whenever an agent wants free/local/swarm chat completions, embeddings, tool calls, vision, or to start/manage a multi-GPU µSwarm pool.
---

# µSwarm — Local & P2P Swarm LLM Inference

**µSwarm** exposes both **OpenAI-compatible** (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/models`) and **Anthropic-compatible** (`/v1/messages`) endpoints on localhost. Requests route to models on this machine first, then to Private Swarms / paired devices, then to peers on the Public Swarm.

## 1. Detect a Running µSwarm Node

Desktop app defaults to `http://127.0.0.1:47600`; CLI node (`npm start`) defaults to `http://127.0.0.1:8000`.

```bash
USWARM_URL=""
for port in 47600 8000; do
  if curl -sf "http://127.0.0.1:${port}/v1/models" >/dev/null 2>&1; then
    USWARM_URL="http://127.0.0.1:${port}"
    break
  fi
done
echo "uSwarm: ${USWARM_URL:-not running}"
```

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
- Omit `model` to use the first local model automatically.
- Pass an exact `model_id` (from `/v1/models`) to target one exact weights file.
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
# Point Claude Code at µSwarm directly:
ANTHROPIC_BASE_URL="${USWARM_URL}" ANTHROPIC_API_KEY="uswarm" claude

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
