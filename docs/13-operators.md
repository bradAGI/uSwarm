# Running a µSwarm node

Read this before serving others. It is not legal advice, and laws differ by country.

## Who sees what

- **The peer that answers a request** reads the prompt and reply in plain text.
- **Every peer you connect to** sees your IP address, and your announcements carry it and your nickname, unless relay-only mode (`privacy_relay_only`) is on.
- **The whole network** can learn who served whom, how much, on which model and when, never the text: receipts both peers sign are passed on. Yours are in `receipts.jsonl`.

## What you share

Every model is private until you share it (Library, or `--share <name>`). The public network gets only models whose license is known to allow sharing; others reach only your groups unless you override that per model, at your own risk.

Sharing a model for inference does **not** share its weight files by default: peer-to-peer file seeding (`share_model_files` and `seed_models_dir`) is off by default. If you opt in, peers can download verified weights of models you share (or models in your models folder) over encrypted iroh QUIC. Redistributing weights is not the same as serving inference; check the license allows both before opting in.

## Credit and its limits

Each node honors work done for it or for a peer that served it, plus a small allowance for strangers. Known limits:

- Credit reaches two hops, no further.
- All the identities behind one real peer together draw no more from you than that peer's service carries, but each new identity also gets `newcomer_credit`, within `newcomer_credit_budget`.
- The same work can briefly be spent with several nodes; `receipt_credit_cap` bounds what each honors.
- An asker can refuse to sign a receipt; after three in a row your node stops serving it.

Some peers are served past their credit:

- **Idle seeding, on by default.** While your node serves nothing, any public peer is served up to a capped idle allowance; peers with verified contribution (having served you or holding backed receipts reaching you) can draw on it while you are busy too. `max_concurrent` and the content check still apply. Turn it off with `idle_seeding`.
- **Your groups and paired machines** have no credit limit.

## Serving strangers and content moderation

When you share a model on the public network, strangers' prompts run on your hardware and your model generates the replies. You are responsible for what your node serves. AI-generated outputs may not carry Section 230 intermediary immunity, and laws on generated content differ by jurisdiction. If you do not want to serve strangers, keep models private or share only inside private groups (`Friends & Devices`).

Your node checks incoming prompt text in a request from a peer or an API key's holder before an engine reads it; your own requests are not checked, and model outputs are not filtered by the built-in check. It uses a built-in word filter against sexual content involving minors, your `blocked-terms.txt`, and optionally a safety model named in `moderation_model`; if that model is missing or unclear, peer requests are refused. Refusals are not billed and are counted, never stored or logged.

**Images are not inspected.** Peer and key requests with images are refused unless `peer_images` is on; turn it on only if your safety model reads images.

The built-in check is text-only, lowers risk, and guarantees nothing: the word filter is English only, misses rewording, and refuses some harmless requests; a safety model also errs.

## If you believe you have encountered illegal content

- Do not copy, save, or forward any CSAM or illegal material.
- In the United States, report suspected CSAM to NCMEC's CyberTipline: https://report.cybertip.org/ or 1-800-843-5678. (Note: if you operate a service covered by 18 U.S.C. § 2258A, federal law imposes reporting and preservation rules — consult counsel if you run a public service rather than a personal node.)
- INHOPE lists other countries' hotlines: https://www.inhope.org/
- Whether an individual peer-to-peer operator has a statutory duty to report is fact-dependent; consult a lawyer if unsure.

## Peers you add or block

**Block** a peer (Peers, or `blocked_peers`) and your node lets it go at once, never serves, asks or dials it, and refuses it each time it returns. **Add peer** dials an address another owner sends you (`POST /api/peers/add`); the peer is kept only once it authenticates. **My address** holds your network addresses: send it only to people you would show your IP address.

## Logs, tokens and the built-in engine

The local control API and UI on `127.0.0.1` have no authentication for direct loopback connections (set `USWARM_REQUIRE_CONTROL_TOKEN=1` on shared/multi-user hosts, and never put an unauthenticated reverse proxy in front of `127.0.0.1` — proxied loopback requests carrying `X-Forwarded-For`, `Forwarded`, or `Via` are rejected without the control token).

The node keeps its last 1,000 log lines in memory (`GET /api/logs`, Settings → General → **View log**), behind the same guards as the rest of the API; they are what it wrote to stderr, never a key or what the content check read. `hf_token` reaches huggingface.co only, is sealed like engine keys, and is never shown back or exported with the settings. `managed_ctx_size` and `managed_gpu_layers` set the built-in llama-server's context and GPU layers; a longer context needs more memory.

## API keys

A key lets someone use your engines, then peers on your credit, within its limits. The keyed listener does not encrypt; put TLS in front of it ([Run on a server](12-server.md#letting-others-use-your-node)). Revoke a key that leaks.

## Clusters and GPU Pools

A cluster's tunnel to llama.cpp's `rpc-server` is authenticated but not encrypted: use it only on a network you trust. Pairing gives a machine unlimited free service from yours, so forget one you no longer own.

With `pipeline_public_helper` on, any public peer may run GPU Pool layers on your GPU, one session at a time. Shielded modes run opening and closing layers on the requester's device so helpers receive intermediate hidden-state activations rather than raw text — a best-effort defense, not cryptographic encryption, because activations can in principle be inverted. All-cloud mode (`pipeline_all_cloud`) turns shielding off, so helpers process full prompts and tokens. The direct tensor lane listens on every interface, behind TLS with a pinned server certificate and a token ([GPU Pool](15-pipeline-cluster.md#privacy)).

## Private groups

A group serves its models only to peers on the roster you sign. A removed member keeps the group's secret and can still learn members' addresses; a member offline at the removal serves them until it hears; lose your identity key and nobody can change the roster again.

## Spot checks

Your node sometimes compares a provider's answer with another copy and stops asking one that answers like other weights. Each probe is billed. A peer that relays probes to a real copy passes.

## Model licenses

µSwarm reads the license a model declares, never its name. The verdict can be wrong, and you remain responsible; `licenses.json` states your own terms ([Model licenses](11-safety-and-licenses.md#model-licenses)).

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [Run on a server](12-server.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [Cluster (llama.cpp RPC)](14-cluster.md) →
