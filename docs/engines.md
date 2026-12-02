# Engines and model formats

![Engines found on this device, under Settings, Engines](screenshots/engines-and-cluster.png)

Sidecar finds engines running on this device at their usual addresses and lists them under **Settings → Engines**: tick the ones to use. An engine elsewhere, or on another port, is added by its address there or with `--engine` (repeat it for more than one). Sidecar lists whatever models each engine serves. A model from a newly added engine is private: share it with the box in its row of the **Models** list, or share everything an engine lists with **Share all** under **Engines** there.

| Engine | Model formats | Platforms | Start it | Address |
|---|---|---|---|---|
| [vLLM](https://docs.vllm.ai) | Safetensors (Hugging Face), AWQ, GPTQ | Linux | `vllm serve <model>` | `http://localhost:8000/v1` |
| [Ollama](https://ollama.com) | GGUF | macOS, Windows, Linux | `ollama serve` | `http://localhost:11434/v1` |
| [llama-server](https://github.com/ggml-org/llama.cpp) | GGUF | macOS, Windows, Linux | `llama-server -m model.gguf --port 8080` | `http://localhost:8080/v1` |
| [LM Studio](https://lmstudio.ai) | GGUF, MLX | macOS, Windows, Linux | Start its local server | `http://localhost:1234/v1` |
| [MLX](https://github.com/ml-explore/mlx-lm) | MLX | macOS on Apple Silicon | `mlx_lm.server --model <model>` | `http://localhost:8080/v1` |
| radiance | `.rad` containers | Linux (AMD ROCm) | `radiance --model <file>.rad` | the port it is given |

Anything else that speaks the OpenAI API works the same way. vLLM listens on port 8000 by default, which is also Sidecar's; give one of them another port (`npm start -- --port 8001`).

An engine that needs a bearer key, such as one behind an authenticating HTTPS tunnel, takes it in Settings, Engines, beside its address. Each key is sent to its own engine only, stored in `settings.json` (readable by its owner only), never shown in the page again, and forgotten when the engine is taken off the list. A node run from the command line can take keys from the environment instead: `SIDECAR_ENGINE_KEYS="https://engine.example/v1=<key> ..."`, never from an option, since a command line is visible to every user of the machine.

## Engines in a container

Sidecar reads a model's own file wherever it can (its size, quantization, the context it was trained for, its license and its fingerprint; see [How it works](how-it-works.md#what-counts-as-the-same-model)). llama-server says which file it loaded, and radiance and vLLM list each model with the file it is served from (`root` in `/v1/models`). An engine in a Docker container names those files by paths inside the container, such as `/models/flashnext.rad`, which mean nothing on the machine itself. Under **Settings → Engines**, map the folder the engine names to the same folder on this machine (the one the container mounts), and Sidecar reads the files there:

```json
{ "engine_paths": { "http://127.0.0.1:8000/v1": { "/models": "/data/models/rad" } } }
```

A file is read only when it really lies inside the mapped folder once links are followed; a path that climbs out of it, or a link inside it that leads elsewhere, is not read and is logged. A mapping also lets the node read the files of an engine reached through another address than `localhost`, which it otherwise takes to be on another machine. radiance names a model's file only once the model is loaded and the request carries the engine's key, so give the engine its key here too.

A radiance `.rad` container states its own architecture, the checkpoint `rad-convert` converted it from, its expert counts and its trained context, and how each of its weights is stored. A container whose weights are stored at several widths, such as 4-bit experts and an 8-bit trunk, is labeled `Mixed 4+8-bit` and is in none of OpenRouter's quantization levels. A container states no license: the `README.md` card beside it, in the same folder, is read for one, as a card on Hugging Face would be.
