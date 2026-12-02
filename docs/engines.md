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

Anything else that speaks the OpenAI API works the same way. vLLM listens on port 8000 by default, which is also Sidecar's; give one of them another port (`npm start -- --port 8001`).

An engine that needs a bearer key, such as one behind an authenticating HTTPS tunnel, takes it in Settings, Engines, beside its address. Each key is sent to its own engine only, stored in `settings.json` (readable by its owner only), never shown in the page again, and forgotten when the engine is taken off the list. A node run from the command line can take keys from the environment instead: `SIDECAR_ENGINE_KEYS="https://engine.example/v1=<key> ..."`, never from an option, since a command line is visible to every user of the machine.
