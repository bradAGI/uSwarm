# LAN RPC Clusters (`llama.cpp`)

> [!TIP]
> Looking to pool **Apple MLX + NVIDIA CUDA + AMD ROCm** machines over encrypted TLS 1.3 or the internet with Shielded privacy? Use [Encrypted Cross-Vendor Pipeline Clusters](16-pipeline-cluster.md) instead.

For **GGUF** models across your own machines on a fast, trusted local network, µSwarm also supports `llama.cpp` RPC clusters: `rpc-server` on each helper lends its memory, and `llama-server --rpc` on the main machine spreads layers across them and registers the result as a standard local engine.

![Cluster settings under Settings → Cluster](screenshots/cluster.png)

---

## Prerequisites

Install a `llama.cpp` build compiled with RPC support (`-DGGML_RPC=ON`) on every participating machine (`rpc-server` / `ggml-rpc-server` on helpers, `llama-server` on the main machine).

Check whether your build includes RPC:

```bash
llama-server --rpc 127.0.0.1:1 --version
```

If it prints `"RPC not supported in this build"`, rebuild `llama.cpp` with `-DGGML_RPC=ON`.

---

## Setup

In **Settings → Cluster** on each machine:

1. Check **My machines share a network I trust** after reviewing the security boundary below.
2. **Pair machines:** Click **Show a code** on one node, then select it under **Pair a machine** on the other and enter the one-time code (valid for 5 minutes).
3. **Helpers:** Pick the LAN interface under **Listen on**, then enable **Lend this machine's memory**.
4. **Main machine:** Select the helpers, enter the full path to the GGUF file under **Model file**, and click **Start**.

The pooled model appears under **Models** by its exact file fingerprint. Clicking **Stop** or exiting either node shuts down `llama-server` and every helper's `rpc-server`.

---

## Security Boundary

- `rpc-server` itself has no authentication. µSwarm binds it strictly to `127.0.0.1`, launches it only on demand from a paired main machine, and proxies traffic through a challenge-response authenticated tunnel keyed over the signed µSwarm link.
- **Plaintext transport:** The `rpc-server` tunnel authenticates connections but **does not encrypt** weights or activations on the LAN. Use `llama.cpp` RPC clusters **only on a trusted home or office LAN**, never on public or shared Wi-Fi. For encrypted multi-machine splitting, use [Pipeline Clusters](16-pipeline-cluster.md).

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [Running a µSwarm node](14-operators.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [Encrypted Cross-Vendor Pipeline Clusters](16-pipeline-cluster.md) →
