# Cluster (llama.cpp RPC)

A cluster runs one GGUF model across your own machines on a trusted local network. Each helper runs llama.cpp's `rpc-server` to lend its memory; the main machine runs `llama-server --rpc`, which spreads the layers across them, and lists the result as a local engine. For safetensors models, other GPU vendors or helpers beyond your LAN, see [GPU Pool](16-pipeline-cluster.md), which compares the two.

![The cluster controls](screenshots/cluster.png)

## Requirements

Every machine needs a llama.cpp build with RPC (`-DGGML_RPC=ON`): `rpc-server` (or `ggml-rpc-server`) on helpers, `llama-server` on the main machine. µSwarm looks for them on `PATH`, then in `/opt/homebrew/bin` and `/usr/local/bin` on macOS, or `/usr/local/bin` and `/usr/bin` on Linux. Check a build with:

```bash
llama-server --rpc 127.0.0.1:1 --version
```

If it prints `RPC not supported in this build`, rebuild llama.cpp with `-DGGML_RPC=ON`.

## Pair your machines

Pairing adds a machine to `own_machines`. Only paired machines can help each other. Pairing also gives that machine free service from this one with no credit limit, and lets it be a GPU Pool helper.

In **Friends & Devices → Connect or join → Pair my device**, show a code on one machine, then pick that machine on the other and enter the code. A code is eight characters (`XXXX-XXXX`) and lasts five minutes. Five wrong attempts, or two from one peer, close it.

## Lend and run

The controls are in **GPU Pool → Tuning → Legacy LAN llama.cpp RPC cluster**.

1. On every machine, tick **My machines share a network I trust** (`cluster_network_trusted`) once you have read the boundary below.
2. On each helper, choose the interface under **Listen on** (`cluster_interface`), then tick **Lend this machine's memory** (`cluster_helper`). The interface must be one address, never `0.0.0.0` or `::`.
3. On the main machine, pick the helpers, choose the file under **GGUF model file**, and click **Start**.

The model appears in the Library under its file's fingerprint. **Stop**, or closing either node, stops `llama-server` and every helper's `rpc-server`.

## Security boundary

`rpc-server` has no authentication. µSwarm binds it to `127.0.0.1`, starts it only when a paired main machine asks, and lets traffic in only through a tunnel on `cluster_interface` that admits a connection after it answers a challenge keyed over the signed peer link. The tunnel does not encrypt: weights and activations cross your network in the clear. Use a cluster only on a home or office network you trust, never on public or shared Wi-Fi.

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [Running a µSwarm node](14-operators.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [GPU Pool](16-pipeline-cluster.md) →
