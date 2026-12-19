# GPU Pool

A GPU Pool runs one Hugging Face safetensors model across several machines by pipeline parallelism: each machine holds a contiguous range of layers, and only activations cross the network between them. Machines can mix Apple Silicon (MLX), NVIDIA (CUDA), AMD (ROCm) and CPU. Each downloads only the shards its layers need, from Hugging Face, and uses a shard only once it matches the SHA-256 Hugging Face lists for it (other files: their git blob id); when the hub does not list the repository's files, nothing is downloaded.

## GPU Pool or cluster

| | GPU Pool | [Cluster (llama.cpp RPC)](14-cluster.md) |
|---|---|---|
| Model format | Hugging Face safetensors | GGUF |
| Runs on | MLX, PyTorch (CUDA, ROCm, MPS, CPU) | llama.cpp |
| Helpers | your machines, group members, or public peers | your paired machines only |
| Between machines | iroh QUIC, or a direct TLS lane | an authenticated tunnel, not encrypted |
| Prompt and reply | opening/closing layers stay local in split mode (helpers still see activations and can reconstruct text); All-Cloud sends text directly | cross your network |

## Start a pool

1. Open the **GPU Pool** view, click **Add model**, choose a snapshot folder or a repository id (`org/model`) and the network it may use, then **Add**.
2. Select it and click **Start**.

With no helper online, a model that fits this machine starts here alone; one that does not waits until helpers join. Nothing starts a pool for you. Once it runs, the pooled model is a local engine you chat with like any other. **Stop** ends it.

## Helpers

A machine lends its GPU with **Lend GPU** in the GPU Pool view, or on the command line with `uswarm start --lend-gpu own` / `--lend-gpu friends` / `--lend-gpu public` (or `USWARM_LEND_GPU` in `uswarm.env`): **My Devices** (`pipeline_own_helper`) serves only your paired machines; **Friends** (`pipeline_helper`) serves your paired machines and members of your groups; **Public** (`pipeline_public_helper`) also serves any public peer, one session at a time. To stop friends or public peers from swapping models or triggering shard downloads on your GPU, turn on `pipeline_helper_cached_only` (serve cached models only) or list allowed repos in `pipeline_helper_models`. A helper asked to open the next helper of a ring does so only within the asker's scope: a public peer's session reaches only other public lenders, and a friend's never reaches your own machines.

The pool's owner picks helpers from the network chosen when the model was added (`pipeline_swarm`: `auto`, `public`, `private` or a group). To pin them instead, list your paired machines in `pipeline_helpers` ([Pair your machines](14-cluster.md#pair-your-machines)); `pipeline_use_public_swarm` then adds public helpers beside them.

When the node picks from more than four helpers, four run layers and the rest wait as standbys. If a helper drops, a standby takes its layers and the session continues. Contributors may chat with the pooled model through their own node while `pipeline_symmetric_access` is on (the default).

## Privacy

With Head-and-Tail split processing on (`pipeline_shielded`, the default), your machine keeps the embeddings, the opening layer(s), the closing layer(s) and sampling:

```text
You [0..a)  ──►  Helper 1 [a..b)  ──►  Helper 2 [b..c)  ──►  You [c..N) + lm_head + sampling
```

Helpers do not receive your prompt or reply as plaintext directly, **but intermediate activations are still highly invertible**: a motivated helper with the public model weights can reconstruct most or all of the prompt and reply from activations alone. Treat remote GPU Pool helpers as able to read the conversation, and run the full model on this device (or on devices you trust, enforced with a per-chat trust lock) when prompts must stay confidential.

Split processing is on by default when a public or group helper runs layers, with one exception: **all-cloud mode** (`pipeline_all_cloud`) runs every layer on helpers and none here, so remote helpers receive prompts and replies directly. Without split processing, with only your own machines, the last helper also holds `lm_head` and sees the sampled tokens. Split planning fails closed if the requested Head-and-Tail split cannot be satisfied (for example, too few model layers, an incompatible manual `split_layer`, or a per-layer token-embedding layer landing on a remote helper).

Between machines, traffic goes over iroh QUIC, or over a direct TCP lane between the stage workers when both ends can reach each other. The direct lane uses TLS 1.2 or newer. The client pins the server's certificate by its SHA-256 and proves itself with a token sent over the signed peer link; it presents no certificate of its own. The lane listens on every interface, on a random port, and carries forward passes only: opening a model, helper commands and closing a session go through the node, which checks them. Relay-only mode (`privacy_relay_only`) hides your IP address from peers (not message content) and turns the direct lane off.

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

## Watching a pool

While a pool runs, its **General** tab shows how the work is split for payout (each machine's share by
the layers it runs and how fast), how many replicas serve the model, how many helpers were replaced
since it started (failovers), and what the tuner measured: the link speed, the share of draft tokens
accepted, the draft length and the micro-batch depth.

The **Logger** keeps the pool's latest 1,000 events; the page shows the newest 50, and **Export (.txt)**
saves them all (`GET /api/pipeline/log`). **GPUs & layers › Clear shard cache now** deletes the layer
shards cached in your models folder (`POST /api/pipeline/shards/clear`), except those of a model a
pool runs, starts or that this machine helps with. Only folders a pool's shard download made are
deleted, by it or by the disk cap (`pipeline_max_shard_cache_gb`): such a folder carries a
`.uswarm-pool-shards` file. A Hugging Face cache's own folders are never deleted, even when your
models folder is that cache, and neither are model files or Library downloads.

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
