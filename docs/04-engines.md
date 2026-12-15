# Engines & Model Formats

![Engines found on this device, under Settings → Engines](screenshots/engines-and-cluster.png)

µSwarm speaks to any OpenAI-compatible inference server and automatically inspects local model files for exact fingerprinting, quantization, trained context length, and license metadata.

Under **Settings → Engines**, you can install/manage `llama-server` in one click, enable auto-detected local engines, or add any remote/custom engine by URL (`--engine` on the CLI, repeatable). Newly detected models start **private** until you share them in the **Models** view.

---

## Supported Engines

| Engine | Formats | Platforms | Typical Command | Default URL |
|---|---|---|---|---|
| **[llama-server](https://github.com/ggml-org/llama.cpp)** *(1-click managed or system)* | GGUF (single & split) | macOS, Windows, Linux | `llama-server -m model.gguf --port 8080` | `http://localhost:8080/v1` |
| **[MLX (`mlx_lm.server`)](https://github.com/ml-explore/mlx-lm)** | MLX / HF Safetensors | macOS (Apple Silicon) | `mlx_lm.server --model <repo>` | `http://localhost:8080/v1` |
| **[vLLM](https://docs.vllm.ai)** | Safetensors, FP8, AWQ, GPTQ | Linux (CUDA / ROCm) | `vllm serve <model> --port 8001` | `http://localhost:8001/v1` (its own default, 8000, is the CLI node's port) |
| **[Ollama](https://ollama.com)** | GGUF (its own library) | macOS, Windows, Linux | `ollama serve` (or the Ollama app) | `http://localhost:11434/v1` |
| **[LM Studio](https://lmstudio.ai)** | GGUF, MLX | macOS, Windows, Linux | Start local server in app | `http://localhost:1234/v1` |
| **radiance** | `.rad` containers | Linux (AMD ROCm) | `radiance --model <file>.rad` | Configured port |
| **Any OpenAI-compatible server** | Engine-defined | Any | Any `/v1` OpenAI server | Custom URL |

> [!TIP]
> **Port note:** CLI µSwarm (`npm start`) and `vLLM` both default to port `8000`. Run one on another port (e.g. `npm start -- --port 8001`). The desktop app listens on port `47600`.
> For `llama-server`, pass `--jinja` for tool calling, `--mmproj` for vision, `--embedding` for embeddings, and `--reasoning-format deepseek` to separate reasoning traces from final answers.

---

## Authenticated Engines (API Keys)

If an engine requires a bearer token (for example, behind an HTTPS proxy or private server):

- **Desktop / Web UI:** Enter the key next to the URL in **Settings → Engines**. Keys are stored in `settings.json` (owner-readable only), sent exclusively to that engine, never displayed again, and deleted when the engine is removed.
- **CLI:** Pass keys via environment variable rather than command-line flags (which are visible to other OS users):

```bash
SIDECAR_ENGINE_KEYS="https://engine.example/v1=sk-your-key" npm start
```

---

## Engines in a container

µSwarm reads weight headers locally to compute fingerprints, active parameter bytes, quantization, trained context length, and license info (see [How It Works](01-how-it-works.md#what-counts-as-the-same-model)).

When an engine runs inside Docker (`llama-server`, `vLLM`, `radiance`), its `/v1/models` or `/props` response reports container-internal paths such as `/models/model.rad`. Map container directories to host directories in **Settings → Engines** or `settings.json`:

```json
{
  "engine_paths": {
    "http://127.0.0.1:8000/v1": {
      "/models": "/data/models"
    }
  }
}
```

- Paths are validated after resolving symlinks; anything escaping the mapped directory is refused and logged.
- Path mappings also enable file inspection for engines reached on non-loopback addresses.
- **`.rad` containers (`radiance`):** µSwarm reads architecture, `rad-convert` source repository, MoE expert counts, trained context, and per-weight encoding widths directly from the container header (labeling mixed widths such as `Mixed 4+8-bit`), and reads the adjacent `README.md` card for license metadata.

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [Getting Started](03-install.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [The command line](05-cli.md) →
