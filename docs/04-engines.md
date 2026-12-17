# Engines and model formats

![Engines found on this device, under Settings → Engines](screenshots/engines-and-cluster.png)

A node answers with OpenAI-compatible inference servers, its engines. Add them under
**Settings → Engines** or with `--engine <url>` (repeatable); every model they list starts private.
What the node reads from each model's files is in [How it works](01-how-it-works.md#what-counts-as-the-same-model).

## Supported engines

| Engine | Formats | Suggested URL | Found by |
|---|---|---|---|
| [llama-server](https://github.com/ggml-org/llama.cpp) (yours or managed) | GGUF, single or split | `http://127.0.0.1:8080/v1` | Ports 8080, 9931, 8081, 8082; process scan |
| [Ollama](https://ollama.com) | GGUF, from its library | `http://localhost:11434/v1` | Port 11434; process scan |
| [LM Studio](https://lmstudio.ai) | GGUF, MLX | `http://127.0.0.1:1234/v1` | Port 1234; process scan |
| [vLLM](https://docs.vllm.ai) | Safetensors, FP8, AWQ, GPTQ | `http://127.0.0.1:8001/v1` (start it with `--port 8001`) | Port 8000; process scan |
| [MLX](https://github.com/ml-explore/mlx-lm) (`mlx_lm.server`) | MLX, Hugging Face safetensors | `http://127.0.0.1:8080/v1` | Process scan |
| [radiance](https://codeberg.org/StillDeadcode/radiance) | `.rad` containers (AMD RDNA 3/4, Strix Halo) | `http://127.0.0.1:8001/v1` | Port 8001; process scan |
| Jan, KoboldCpp, text-generation-webui or TabbyAPI, GPT4All | Engine-defined | Ports 1337, 5001, 5000, 4891 | Those ports; KoboldCpp also by process scan |
| Any OpenAI-compatible server | Engine-defined | Its `/v1` URL | Added by hand |

Detection asks each known port for `/v1/models`, then scans for listening ports held by a
llama-server, Ollama, LM Studio, vLLM, `mlx_lm`, KoboldCpp or radiance process. It lists what it
finds for you to add; it adds nothing itself. Another µSwarm node is never taken for an engine.

vLLM's own default port, 8000, is also the CLI node's; run one of them on another port
([Ports](18-reference.md#ports)).

**llama-server flags:** `--jinja` for tool calls, `--mmproj <file>` for images, `--embedding` for
embeddings, and `--reasoning-format deepseek` to separate a thinking model's reasoning from its
answer.

**Loaded or not.** The Models list's Status column says whether a model is in its engine's memory.
llama-server (router mode, or its one model), vLLM, Ollama (`/api/ps`) and LM Studio say; MLX,
radiance and others do not, and show a dash.

## Managed llama-server

Settings → Engines can install, start and stop a llama-server the node owns. It uses a
`llama-server` already on the machine, or downloads ggml-org's release build for this machine into
`<data folder>/engines/llama-cpp/`, checked against the SHA-256 GitHub publishes. It listens on
`127.0.0.1` only and stops with the node. **Context window** (`managed_ctx_size`, `-c`) and **GPU
layers** (`managed_gpu_layers`, `-ngl`) under it set how it starts; left empty, llama-server
chooses as before. Library's **Load in built-in engine** starts it on a model of the models folder,
with those settings or with its own for that load.

A device with no model at all is offered a first one through Ollama instead
([Install](03-install.md#first-engine-and-model)).

## Keys

An engine behind a proxy or on a private server may need a bearer key.

- **In the page:** enter it beside the engine's URL in Settings → Engines. It is sent only to that
  engine, never shown again, and deleted when the engine is removed. `settings.json` is readable by
  its owner only, and the desktop app encrypts the keys in it with the operating system's key store.
- **On the command line:** never as an argument, which other users can read. Give
  `USWARM_ENGINE_KEYS`, entries `<engine url>=<key>` separated by spaces, each URL one of the
  node's engines ([Environment variables](18-reference.md#environment-variables)):

```bash
USWARM_ENGINE_KEYS="https://engine.example/v1=sk-your-key" npm start -- --engine https://engine.example/v1
```

## Engines in a container

An engine in Docker (llama-server, vLLM, radiance) names its files by paths inside the container,
such as `/models/model.rad`. Map each container folder to this machine's in Settings → Engines, or
in `engine_paths`:

```json
{
  "engine_paths": {
    "http://127.0.0.1:8001/v1": {
      "/models": "/data/models"
    }
  }
}
```

- A path is read only inside its mapped folder, after links are followed; anything else is refused
  and logged.
- A mapping is also what lets the node read the files of an engine on a non-loopback address.
- For a `.rad` container the node reads its header and the `README.md` card beside it.

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [Install](03-install.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [The command line](05-cli.md) →
