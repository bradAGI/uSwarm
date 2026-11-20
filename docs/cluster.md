# Run a big model across your own machines

![The cluster settings under Settings, Engines](screenshots/engines-and-cluster.png)

Sidecar never splits one model across strangers' machines: over the internet it is slow, fragile and less private. Across your own machines on a fast local network it lets you run a model that fits on none of them alone. llama.cpp does the splitting: `rpc-server` on each helper machine lends its memory, and `llama-server --rpc` on the main machine spreads the model's layers across them. Sidecar sets this up and lists the result as an ordinary local engine.

You need llama.cpp built with RPC (`-DGGML_RPC=ON`) on every machine: `rpc-server` (newer builds call it `ggml-rpc-server`) on the helpers and `llama-server` on the main machine. Many packaged builds leave RPC out; `llama-server --rpc 127.0.0.1:1 --version` prints "RPC not supported in this build" if yours does.

In **Settings → Engines → Cluster**, on every machine:

1. Tick **My machines share a network I trust** once you have checked that it is true (see below).
2. Pair the machines: press **Show a code** on one, then on the other choose it under **Pair a machine** and type that code. Each now lists the other under **Your machines**. A code works once and for five minutes.
3. On each helper, choose the interface your other machines reach it on under **Listen on**, then tick **Lend this machine's memory**.
4. On the main machine, tick the helpers, enter the full path of the GGUF file under **Model file**, and press **Start**.

The model then appears in **Models** like any other local model, by its exact file, and its details name the machines it runs on. **Stop** ends `llama-server` and tells each helper to stop its `rpc-server`. Closing either node stops what it started.

**Security.** `rpc-server` has no authentication: llama.cpp's own documentation says never to run it on an open network. Sidecar never exposes it. On a helper it listens on loopback only, runs only while a paired main machine has asked for it, and is reached solely through a tunnel that Sidecar puts on the interface you chose. Every connection to that tunnel must first answer a fresh challenge with a key the main machine sent over the signed, encrypted Sidecar link, so a device on your network that is not your main machine cannot use it, and strangers on the Sidecar network cannot start it at all. What the tunnel does not do is encrypt: the model's weights and activations, from which a prompt could be recovered, cross your network in the clear, and a device that can intercept and rewrite your traffic could take over a connection. Without a firewall rule, which needs administrator rights, Sidecar cannot do more. Use a cluster only on a network you trust, such as your home or office LAN, never on public or shared Wi-Fi.
