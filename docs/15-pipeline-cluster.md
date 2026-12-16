# GPU Pool

A GPU Pool runs one Hugging Face safetensors model across several machines by pipeline parallelism: each machine holds a contiguous range of layers, and only activations cross the network between them. Machines can mix Apple Silicon (MLX), NVIDIA (CUDA), AMD (ROCm) and CPU. Each downloads only the shards its layers need.

## GPU Pool or cluster

| | GPU Pool | [Cluster (llama.cpp RPC)](14-cluster.md) |
|---|---|---|
| Model format | Hugging Face safetensors | GGUF |
| Runs on | MLX, PyTorch (CUDA, ROCm, MPS, CPU) | llama.cpp |
| Helpers | your machines, group members, or public peers | your paired machines only |
| Between machines | iroh QUIC, or a direct TLS lane | an authenticated tunnel, not encrypted |
| Prompt and reply | stay on your machine when shielded (default) | cross your network |

## Start a pool

1. Open the **GPU Pool** view, click **Add model**, choose a snapshot folder or a repository id (`org/model`) and the network it may use, then **Add**.
2. Select it and click **Start**.

With no helper online, a model that fits this machine starts here alone; one that does not waits until helpers join. Nothing starts a pool for you. Once it runs, the pooled model is a local engine you chat with like any other. **Stop** ends it.

## Helpers

A machine lends its GPU with **Lend GPU** in the GPU Pool view, or on the command line with `uswarm start --lend-gpu friends` / `--lend-gpu public` (or `USWARM_LEND_GPU` in `uswarm.env`): **Friends** (`pipeline_helper`) serves your paired machines and members of your groups; **Public** (`pipeline_public_helper`) also serves any public peer, one session at a time.

The pool's owner picks helpers from the network chosen when the model was added (`pipeline_swarm`: `auto`, `public`, `private` or a group). To pin them instead, list your paired machines in `pipeline_helpers` ([Pair your machines](14-cluster.md#pair-your-machines)); `pipeline_use_public_swarm` then adds public helpers beside them.

When the node picks from more than four helpers, four run layers and the rest wait as standbys. If a helper drops, a standby takes its layers and the session continues. Contributors may chat with the pooled model through their own node while `pipeline_symmetric_access` is on (the default).

## Privacy

With shielding on (`pipeline_shielded`, the default), your machine keeps the embeddings, the first layers, the last layers and sampling:

```text
You [0..a)  ──►  Helper 1 [a..b)  ──►  Helper 2 [b..c)  ──►  You [c..N) + lm_head + sampling
```

Helpers never see the prompt, the reply or their tokens. They do see activations, which can in principle be inverted to recover text. `pipeline_privacy_shield` makes that harder:

| Level | What changes |
|---|---|
| `standard` | Embeddings, opening and closing layers and `lm_head` stay local |
| `enhanced` | At least 4 head and 2 tail layers stay local, prompt lengths are rounded up to 32 tokens, and slight noise is added to activations |
| `maximum` | At least 6 head and 3 tail layers stay local, stronger noise, and traffic goes through relays only |

Shielding is always on when a public or group helper runs layers, with one exception: **all-cloud mode** (`pipeline_all_cloud`) runs every layer on helpers and none here, and turns shielding off. Helpers then see your tokens. Without shielding, with only your own machines, the last helper also holds `lm_head` and sees the sampled tokens.

Between machines, traffic goes over iroh QUIC, or over a direct TCP lane between the stage workers when both ends can reach each other. The direct lane uses TLS 1.2 or newer. The client pins the server's certificate by its SHA-256 and proves itself with a token sent over the signed peer link; it presents no certificate of its own. The lane listens on every interface, on a random port. Relay-only mode and the `maximum` shield turn it off.

## The worker runtime

The desktop app bundles no PyTorch or MLX. The first time it needs them, or when you click **Install runtime now** in **GPU Pool → Tuning**, the node fetches `uv` from its GitHub release (checked against the published SHA-256) and makes a Python 3.12 environment in `pipeline-venv` in the data directory. It first reuses an existing Python with PyTorch or MLX (`VIRTUAL_ENV`, `CONDA_PREFIX`, or the system's), or the one `pipeline_python` names.

| Machine | Installed |
|---|---|
| Apple Silicon | `mlx-lm`, `torch` (for MPS), `transformers`, `safetensors`, `numpy`, `tiktoken`, `sentencepiece`, `protobuf` |
| NVIDIA | `torch`, `transformers`, `safetensors`, `numpy`, `tiktoken`, `sentencepiece`, `protobuf`; optionally `triton-windows`, `torchao`, `flash-linear-attention` (Windows) or `torchao`, `flash-linear-attention`, `causal-conv1d`, `mlx[cuda12]` or `mlx[cuda13]`, `mlx-lm` (Linux) |
| AMD (Linux) | the same as NVIDIA, without the optional packages |
| CPU only | `torch` (CPU build), `transformers`, `safetensors`, `numpy` |

**Uninstall** in the same place removes it.

## Settings

Every setting is described in [Settings](16-settings.md#gpu-pool). The ones that shape speed: `pipeline_wire_dtype` compresses activations on the wire (`int8`, `int4`, `mxfp8`), `pipeline_draft_dir` names a draft model for speculative decoding, `pipeline_ram_offload` caches hot MoE experts in GPU VRAM (LRU) and streams cold experts from host RAM over PCIe when huge MoE models overflow VRAM (zero overhead when a model fits in VRAM), and `pipeline_max_shard_cache_gb` caps the disk used by downloaded shards (50 GB by default, oldest dropped first).

## Measured benchmarks

The maintainers measured these on one setup: an Apple M5 Max (MLX, 4-bit) and an NVIDIA L40S 48 GB (PyTorch, FP8) over a 43.1 ms internet link, with `Qwen/Qwen3-0.6B`, chosen to show protocol overhead rather than compute. No script in the repository reproduces them.

| Scenario | Speed |
|---|---|
| Two Apple MLX stages on a LAN, 8 requests at once | 1,480.5 tok/s |
| Internet, one request, BF16 | 10.3 tok/s |
| Internet, one request, shielded (Mac `[0..5)` → L40S `[5..23)` → Mac `[23..28)`) | 12.0 tok/s |
| Internet, one request, speculative decoding (`k=8`) | 43.4 tok/s |
| Internet, 16 requests at once | 212.0 tok/s |

### Measure a local three-node pool

On Apple Silicon, set `USWARM_PIPELINE_MLX_PYTHON` and `USWARM_PIPELINE_TORCH_PYTHON` to the Python executables for the MLX and PyTorch workers. Set `USWARM_PIPELINE_MODEL` to a local model directory both workers support. From the repository root after `npm ci`, run

```sh
node --test --test-name-pattern='LIVE 3-node Direct TLS' tests/server/pipeline/pipeline.test.ts
```

The test pairs three local nodes, verifies direct TLS and runs four concurrent prompts with a 32-token output limit and temperature zero. The diagnostic reports total completion tokens divided by elapsed seconds and lists each stage's layer range. A skipped test gives no measurement. Record the commit, hardware, model revision, quantization and worker versions alongside each run. This measures local batching. The internet measurements above include network latency and different hardware.

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [Cluster (llama.cpp RPC)](14-cluster.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [Settings](16-settings.md) →
