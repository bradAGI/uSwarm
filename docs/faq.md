# Frequently asked questions

**Does Sidecar run models?**
No. It talks to inference servers you run (vLLM, Ollama, llama-server, LM Studio, MLX, or anything else that speaks the OpenAI API) and connects them to peers. See [Engines and model formats](engines.md).

**Can my programs use it like the OpenAI or Anthropic API?**
Yes. A node answers `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/messages` and `/v1/models` on localhost: port 8000 for a terminal node, 47600 for the desktop app. Point an SDK's base URL there and give any key. See the [Local API](api.md).

**Does llama.cpp work with it?**
Yes, `llama-server` is the engine the test suite runs on. Start it with `--jinja` for tools, `--mmproj` for images, `--embedding` for embeddings and `--reasoning-format deepseek` to keep a thinking model's reasoning apart from its answer. Spreading one model across your own machines needs a llama.cpp built with RPC; see [the cluster page](cluster.md).

**Is it cheaper than a hosted API?**
It costs no money unless you turn payments on: you earn credit by letting peers use your models and spend it on theirs. A credit is a unit for counting work, 10,000 base units to a credit (the API, `settings.json` and receipts count those), at prices set near what hosted APIs ask for the same models. It is a tab between peers, not money: it has no cash value and is never cashed out. What you pay instead is your machine's time. The network serves the open models people run at home, usually small ones, on home connections, so it does not replace a frontier model, and hosted APIs for small open models are already inexpensive. See [Credit, prices and demand](economy.md).

**Who can read my prompts?**
A prompt answered on your device stays there. One answered by a peer is read by that peer's machine. Receipts that travel across the network say who served whom, how much and on which model, never the prompt or the reply.

**Why is my model not shared?**
Every model is private until you share it, or until an engine lists it for the first time while **Share new models automatically** is on and its license is known to allow sharing. A shared model reaches the public network only when its license is known to allow sharing; one whose license is unknown or unclear reaches only your private groups, unless you tick **Offer it on the public network anyway** in its details, which makes you responsible for having that right. A shared model is also left out when its license forbids sharing or when it cannot chat, complete or embed, which the node finds out by asking the model once; its row then says why. **Needs attention** in the sidebar lists such models. See [The Models list](how-it-works.md#the-models-list).

**Why was my chat refused for lack of credit?**
Every peer serving the model would have had to extend you more credit than it does for a reply that long. The chat offers to retry with the longest reply your credit holds. You earn credit by answering peers: share a model and leave your node running. See [Credit, prices and demand](economy.md).

**Why did a thinking model give no answer?**
It spent every token of **Max tokens** thinking. The chat says so and offers to retry with twice the tokens or with thinking off. See [the chat](how-it-works.md#the-chat).
