# Changelog

All notable changes to µSwarm are recorded here.

The format follows [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Wire-protocol versions (`uswarm_v1`) and receipt versions change on their own schedule and are noted where they change.

## [Unreleased]

## [0.1.4] - 2026-12-18

### Added
- **Generic DFlash / DFlash2 parallel speculative decoding (`eagle3.py`, `stage_torch.py`):** auto-discovers and runs any verified `.safetensors` `DFlashDraftModel` / `DFlash2DraftModel` checkpoint on Hugging Face (e.g. `RadixArk/Qwen4-35B-A3B-Dflash2`, `incoai/Qwen3.8-27B-DFlash2`, `incoai/Qwen3.6-35B-A3B-DFlash2`), including grouped dynamic convolutions, low-rank candidate transition lattice selection, and multi-stage target layer taps across both local and All-Cloud pools.
- **Right-click model → Delete from disk (`row-menu.ts`, `pool-controls.ts`, `POST /api/pipeline/shards/clear`):** right-clicking any cached split model in **Models** now offers **Delete from disk…** (with confirmation and bytes-freed reporting) to permanently delete that single model's cached shards from the active device's models folder (`pipeline-shards/` and `models--*`, leaving external Hugging Face caches and symlink targets untouched).
- **Right-click model → Disconnect all my GPUs (`row-menu.ts`, `pool-controls.ts`):** one-click menu action on split models to stop active splits/helping and turn GPU lending off on this device and every connected paired device (`My Devices`).
- **Visible cached models per machine (`gpu-pool-models.ts`, `model-table.ts`, `pool-table.ts`, `pipeline-shards.ts`):** **Models** now automatically surfaces models already cached on this device or any connected paired device (including symlinked snapshots and partial `.safetensors.part` downloads, without auto-evicting owner-symlinked directories), and **GPU Pool** lists each idle machine's cached models right in its **Current activity** column with one-click navigation into Models.
- **Owner-controlled GPU lending guardrails (`pipeline_own_helper`, `pipeline_helper_cached_only`, `pipeline_helper_models`, `helper-host.ts`):** added a dedicated **My Devices** (`own`) lending scope (both machine-wide / `--lend-gpu own` and per-GPU in `pipeline_gpu_configs`) so paired devices can use your GPUs without exposing them to Friends or Public Swarm; added **Only serve models already on disk** (`pipeline_helper_cached_only`) and an **Allowed models for others** allowlist (`pipeline_helper_models`) to block friends/public peers from swapping models or triggering remote downloads; and enforced a hard busy guard rejecting non-owner helper requests whenever a local split is running on an overlapping GPU.

### Fixed
- **Foolproof local & single-host All-Cloud GPU launches (`head-coordinator.ts`, `pool-controls.ts`):** a machine whose own GPUs fit a model locally now skips non-lending paired peers instead of failing with `502`, helper probe errors clearly identify which helper refused, and starting a split in **All Cloud** mode when a single paired `own_machines` server can run 100% of the model automatically delegates the launch directly to that server for full local Tensor Parallel (TP=2+) speed and 0 ms decode-loop RTT.

## [0.1.3] - 2026-12-18

### Fixed
- **Shared CUDA/HIP Graph memory pool (`stage_torch.py`):** share a single `torch.cuda.graph_pool_handle()` and capture stream per GPU across all `_CUDAGraphBlockWrapper` and `CUDAGraphAccelerator` captures (and stop wrapping tiny hyper-connection residual blocks), cutting private CUDA Graph VRAM usage from **4–9 GiB** down to **<100 MiB**, preventing mid-generation OOMs under 24 GB VRAM caps, and eliminating multi-second per-shape capture stalls.
- **macOS auto-update relaunch (`mac-updater.ts`):** strip `ELECTRON_RUN_AS_NODE` and wait for `/usr/bin/open -n` before exiting the swap helper so the updated `.app` relaunches cleanly instead of quitting immediately.

## [0.1.2] - 2026-12-18

### Added
- **True per-GPU individual control (`pipeline_gpu_configs`):** each detected GPU on a multi-GPU rig (`RTX 3090 + RTX 5090`, `2× R9700`) now has its own **Use** checkbox, **Lend** policy (`Off`, `Friends`, or `Public`), and individual **VRAM cap (GB)** under **GPU Pool › Memory & cache**, with a live advertised-VRAM summary line; unchecking a GPU turns its lending off automatically unless explicitly re-enabled.
- **Weight precision setting (`pipeline_quantize_bits`):** choose `Auto`, `INT4 (½ VRAM)`, or `INT8` directly under **Models › Split & privacy** and **GPU Pool › Tuning** so tight-VRAM pools can halve GPU memory usage in one click.

### Fixed
- **Qwen4 MoE RoPE compatibility (`stage_torch.py`):** only pass full `[0..end_pos)` RoPE tables when the loaded `transformers` attention class (`qwen4_exp`) slices `[:, -seq_len:, :]` internally, preventing `apply_rotary_pos_emb` shape mismatch crashes on newer `transformers` (`modeling_qwen4_moe.py`).
- **Warm shard cache reuse (`model-dir.ts`, `resolve-start-options.ts`):** `resolveHelperModelDir` and `loadPoolModel` now scan `models--*/snapshots/*` and prefer the snapshot with the most cached `.safetensors`/`.part` bytes over an empty metadata-only `pipeline-shards/.../main` folder.
- **Chat error & Models alert clarity:** replies cut short by an upstream error (`truncated`) no longer falsely claim the model used all `max_tokens` thinking; starting a new split clears stale `"Multi-GPU split stopped"` banners; and unused peers during a split show **Standby · not needed** instead of **Auto-assigned**.

### Changed
- **Simpler Classic µTorrent layout (Classic mode only; Studio unchanged):** tightened the Classic sidebar from 11 items to 6 (`Chat`, `Models`, `Get Models`, `GPU Pool`, `Network`, `Settings`) with the paired-device switcher pinned under the `µSwarm` mark; moved the Classic theme toggle to a compact status-bar icon (shrinking the status bar to 3 cells and decluttering the top toolbar); added a matching `Friends & Devices | Peers | Activity` sub-strip inside `Network`; grouped Classic Settings from 7 tabs into 3 (`General`, `Sharing & Privacy`, `Advanced`); hid redundant machine-wide Memory cap when per-GPU individual caps are shown; and scaled GPU Pool memory cap presets dynamically to the selected GPUs' available VRAM.

## [0.1.1] - 2026-12-17

### Added
- **Control your paired devices from one UI (`RC01` remote control tunnel, `allow_own_control`):** paired machines in **My Devices** (`own_machines`) can now be managed directly inside the µSwarm desktop or web UI over their existing mutually authenticated, encrypted iroh QUIC link — no SSH, port forwarding, or manual tokens needed. Pick any connected paired device from the toolbar device switcher (or click **Manage** in **GPU Pool** or **Friends & Devices**) to view live state, toggle GPUs, start/stop models & splits, read logs, or edit settings; an accent banner stays visible with a one-click **Back to this device** button. Strictly restricted to mutually paired `own_machines` (never friends or public peers), blocks chaining and desktop-only host actions, and can be disabled per machine via **Settings › Privacy → Allow my paired devices to control this node** (`allow_own_control`).
- **Per-GPU selection for multi-GPU rigs (`pipeline_gpu_devices`):** machines with multiple NVIDIA CUDA or AMD ROCm GPUs (e.g. `RTX 3090 + RTX 5090`) now show per-GPU checkboxes under **GPU Pool › Memory & cache → GPUs to use & lend**. Unchecked GPUs are hidden from GPU Pool workers via `CUDA_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES` / `ROCR_VISIBLE_DEVICES`, excluded from advertised VRAM and GPU labels, and immediately released if a helper session was active.
- **One-click Stop helping in GPU Pool:** `This device` and the active split card in **GPU Pool** now show a **Stop helping** button whenever your machine is helping a peer's split (and display the model name and layer range immediately while shards download). Clicking **Stop helping** or setting **Lend GPU → Off** immediately aborts any in-flight helper shard download, closes the stream, and stops the helper worker.

### Fixed
- **Mixed multi-GPU detection & layer sharding (`pipeline-env.ts`, `stage_torch.py`):** heterogeneous rigs (e.g. `RTX 3090 + RTX 5090`) now format every distinct GPU model in the label instead of repeating GPU 0's name as `2× RTX 3090`, compute VRAM-weighted aggregate bandwidth across all cards, and shard local stage layers proportionally to each GPU's VRAM instead of 50/50.
- **GPU Pool busy reporting while serving a local split:** nodes running or starting their own local pipeline now report `busy: true` in their GPU Pool catalog so remote split planners don't waste a probe on already-occupied GPUs.

## [0.1.0] - 2026-12-17

First public open-source release of µSwarm (entries below `0.1.0` document earlier private pre-release development versions).

### Security & Hardening
- **Idle seeding (H1):** require verified contribution (ledger `used > 0` or backed standing) rather than self-claimed catalogs to unchoke while busy, enforce a bounded per-peer idle unchoke cap with real ledger reservations, and exclude idle-unchoke debt from `owedOnTrust`.
- **Hugging Face P2P bundle verification (H2):** resolve exact commits and file digests from Hugging Face (`listHfFileDigests`) before downloading a full HF bundle from peers, rejecting mismatched manifests before fetching pieces and checking LFS SHA-256 and git-blob SHA-1 digests before promotion.
- **Keychain preservation (M1):** preserve unreadable sealed `engine_keys` and `hf_token` ciphertexts on disk across saves instead of wiping them, and reject Electron's unencrypted Linux `basic_text` fallback.
- **macOS updater (M2):** read `USWARM_RELEASE_PUBLIC_KEY_PEM` through `envOf`, stop stripping `com.apple.quarantine` on bundles without an offline Ed25519 manifest signature, and align comments with actual guarantees.
- **Control API & HTTP hardening (M3):** treat proxied loopback requests (`X-Forwarded-For`, `Forwarded`, `Via`) as remote requiring the control token, add `USWARM_REQUIRE_CONTROL_TOKEN=1`, accept `https://<Host>` `Origin` behind TLS proxies, set `Secure` on HTTPS control cookies, add `maxConnections` and per-key concurrency caps, and document loopback access in `docs/13-operators.md`.
- **Network & economy hardening (M4–M8, M12):** rotate private group Nostr discovery tags hourly and keep private groups off the public Mainline DHT; preserve relay-only peers by stripping their direct addresses from introductions/remembered peers; add per-IP connection caps, trusted-peer slot reservation, and protected `peers.json` eviction; age abandoned newcomer trust debt out of `owedOnTrust` after 30 days; diversify spot-check probes and count empty/punctuation-only replies as refusal strikes; cache standing lines across in-flight reservations.
- **GPU Pool hardening (M9, M10):** enforce `isSafeBundleFileName`, verify `ensureModelMetadata` downloads, pin `main` revisions to exact HF commits, check free disk space with `statfs` before shard downloads, pin `coop_head_peer` to the authenticated peer and prevent re-sharing co-op bridges, add Host/Origin guards to the co-op loopback bridge, require pool head / report peer on `pipeline_cancel`, and guard `resolveHelperModelDir` against `..` traversal.
- **CI & robustness (M11 + Low/Info):** pin GitHub Actions in `release.yml` and `docs.yml` to full commit SHAs; catch background `ModelFacts` cache save failures; deduplicate concurrent manifest hashing; isolate `WantedList` demand by circle; verify `git_oid` and size bounds on small HF downloads; reject Windows reserved device names; neutralize Activity CSV formulas; replace bare `console` calls in `wire-session.ts`; escape `pool-logger.ts` progress counts; harden `docker-compose.gpu.yml` and `scripts/install.sh`.

### Added
- **Mistral `params.json` + MXFP4 checkpoint & Mistral 5 license support:** `ModelFacts`, local model discovery, Hugging Face downloads, and P2P safetensors transfers now recognize Mistral's native `params.json` alongside `config.json`, detect MXFP4 quantization and unpack MXFP4 `U8` expert weights when counting parameters, and recognize `mistral-5-ecosystem-open-weight-license` (`paid_serving: 'forbidden'`, `sharing: 'unknown'` — allowed in private groups, never auto-shared publicly).
- **GPU Pool support for Mistral 5 (`NemoChonk-Nano` & `NemoChonk-Flash`):** added portable PyTorch pipeline stage backend ([mistral5_stage.py](workers/pipeline/mistral5_stage.py)) with wide-residual wire handoff, Gated Delta Product linear attention (with speculative rollback checkpoints), Sparse MQA + DSA indexer, packed 4-bit MXFP4 routed MoE experts (with automatic pinned CPU RAM offload for running Flash 422B across mixed AMD/NVIDIA/Apple peers), Tekken tokenizer adapter, and HTTP Range safetensors slicing in `pipeline-shards.ts` so helpers only download their own layer tensors instead of 200 GB of lexicographically scattered shards.
- **GPU Pool open-split discovery (`gpu_pool.seeking`) & Mistral 5 presets:** peers waiting for more GPUs to launch a split now broadcast `gpu_pool.seeking` (`{ model, needed_gb, have_gb }`) in their catalog (scoped to the chosen group or Public Swarm) so connected peers immediately see waiting splits in GPU Pool, and `mistralai/NemoChonk-Flash-422B-A24B-Preview` / `mistralai/NemoChonk-Nano-95B-A7B-Preview` are listed in the GPU Pool presets.
- **Mistral 5 GPU Pool Triton kernels, CUDA/HIP Graphs & multi-GPU Tensor Parallelism (`TP=N`):** added portable AMD ROCm / NVIDIA CUDA Triton kernels for active-expert MXFP4 GEMV (register-only FP4 E2M1 decode), Gated Delta Product conv+SiLU and recurrence (with rollback checkpoints), KV write and Flash-style Sparse MQA attention, RMSNorm, gated RMSNorm, and wide-residual read/write; native `Mistral5MTPHead` multi-token speculative drafting (`depth=3`, plus 1-shot fused 3-step CUDA/HIP Graph capture) on the last stage (`mtp_*` routed to `isLast` in `pipeline-shards.ts`); full per-step CUDA/HIP Graph capture (`T ∈ {1..4}`); and automatic local Tensor Parallelism (`TP=pow2(gpu_count)`) with VocabParallel `embed_tokens` & `lm_head` across multi-GPU hosts (`head-coordinator.ts`, `stage_torch.py`), accelerating `NemoChonk-Nano` on 2× R9700 from `2.3 tok/s` to `68–94 tok/s` (`~145 ms` local TTFT; `~83 tok/s` over the Public Swarm).
- **GPU Pool Mistral 5, Qwen & MLX inference optimizations:**
  - **Mistral 5 (`mistral5_stage.py`):** fused `_gdp_recurrent_fused_kernel` (gate + L2-norm + `repeat_interleave` + BF16 store, eliminating ~448 kernel launches/step) + 1-GEMM `wqkv_gate_db` (-32 GEMMs/step), packed single `dist.all_reduce` per MoE block (-35 RCCL collectives/step), RDNA4-tuned MXFP4 W1/W2 & INT8 MTP draft `lm_head` (`2×` faster draft projection), GPU-resident VocabParallel sampling at `t > 0` (BF16 top-1024 gather for `top_p<1` + Triton Gumbel-max for `top_p=1`), single-collective packed `_vocab_parallel_argmax`, Triton DSA sparse attention + HIP Graphs extended up to 8,192 ctx, grouped MXFP4 `tl.dot` prefill GEMM (`3.5×` faster), and early Flash shortcut routing with async H2D offload prefetch — reaching **`84–116 tok/s` greedy**, **`80 tok/s` sampled (`t=0.7`)**, and **`90 tok/s` at `>2.8k` ctx** on 2× R9700.
  - **Qwen PyTorch/Triton (`stage_torch.py`, `fused_quant.py`, `eagle3.py`, `wire.py`):** GPU-resident sampling & speculative chain/tree verification (`20.5×` faster on 248k vocab), final-token-only `lm_head` on prefill, fused GatedDeltaNet gate math + zero-clone verify snapshots + multi-token prefix-cache resume, adaptive `split_k` MoE GEMVs, zero-sync Qwen MTP drafting, hybrid full-stage CUDA/HIP Graph capture with `linear_attn` TP sharding and quantized `in_proj` fusion, grouped FP8/INT4 MoE prefill GEMMs (`13.8×` faster), and chunk-parallel GDN prefill on non-Triton devices.
  - **Apple Silicon MLX (`stage_mlx.py`):** GPU-resident top-1024 + exact fallback sampling (`36×` faster on 248k vocab), final-token-only `lm_head` on prefill, single-eval MTP confidence + seeded drafting, truthful `mx.compile` on pure projections, and `mx.async_eval` pipelining.
  - **Wire & IPC (`pipeline-wire.ts`, `stage_server.py`):** O(N) chunked frame reassembly (removing quadratic `Buffer.concat`), true multi-in-flight FIFO socket pipelining + bounded GPU worker queue (with zero-overhead inline single-stage fast-path), 1 KB binary `_TpCommandChannel` broadcasts under `TP > 1`, 30-day NCCL process-group timeout (preventing 30-min idle watchdog kills on 24/7 Public Swarm nodes), and Linux `PR_SET_PDEATHSIG` for clean rank teardown.
- **Theme button in the welcome screen:** the Preferences & privacy step has an Appearance row with the same theme button as the toolbar (System, Light, Dark in turn), which changes the theme at once and stays in step with the toolbar's.
- **Chat: branches, sampling, images, search, pins, presets and Markdown export:** Edit any of your messages to start a new branch and switch between versions with a ‹ 1/2 › switcher; per-conversation Temperature, Top P, penalties, Seed and Stop sequences in Options, shown only where the model honors them (a GPU Pool model reads temperature, Top P and seed); attach images (PNG, JPEG, GIF, WebP, up to 8, scaled down to fit storage) for models that take them; search conversations by title and text; pin conversations to the top; save system prompts as named presets in this browser; and save the open conversation as Markdown: **Export** under Conversations is now one button whose menu offers **JSON** (every conversation) and **Markdown** (the open one).
- **Library: load and unload from the row:** a GGUF in the models folder can be loaded into the built-in llama-server (and unloaded) from its row menu or its General tab, with a context window and GPU layers for that load; engines the node does not manage are never offered it.
- **Built-in engine context window and GPU layers:** `managed_ctx_size` (`-c`) and `managed_gpu_layers` (`-ngl`) in Settings › Engines, defaulting to llama-server's own choice as before; `POST /api/managed-engine/start` also takes `ctx_size` and `gpu_layers` for one run.
- **Library: disk usage:** the line under the list says what the models on this device take and how much the models folder's disk has free (`state.models_disk`, read with `statfs`).
- **Library: Open containing folder (desktop app):** shows a model's own file or folder in the file manager through `NodeShell.revealPath` and `POST /api/models/reveal`, which takes a model id and never a path (`state.shell.can_reveal_path`).
- **Library: Card tab:** the model card (`README.md`) kept in a model's folder, drawn as escaped Markdown (`GET /api/models/card`).
- **Library: several models at once:** a box per row, Shift and Ctrl clicks, and a bar that shares the chosen models (Off, Swarms, Public; Public skips models whose license is unclear or that are kept to groups), sets one price on them, or deletes their files after one question naming the count, saying what it could not do.
- **Get Models: fits in memory, quantization, task and date:** each file says whether it fits this device's memory, is tight or too large (the file plus a fifth, against the larger of GPU and system memory), GGUF files show the quantization their name states (marked as a guess), and the details name the repository's task and when it was updated.
- **Downloads: speed, time left, pause and resume:** download rows and Get Models show speed and time left; `POST /api/models/download/pause` and `/resume` keep a download's partial files and go on from them (Hugging Face by HTTP Range from the `.part` size, peers from saved pieces), each still checked whole by SHA-256. A node that closes pauses its downloads instead of deleting what arrived.
- **Hugging Face token for gated repositories:** `hf_token` (Settings › General, or `USWARM_HF_TOKEN`) lists and downloads gated repositories, goes to the hub at huggingface.co only (never to a CDN redirect, never to the license lookup), is sealed like engine keys, and is never shown back (`state.has_hf_token`).
- **Per-chat server-enforced trust lock (`uswarm.trust_scope`):** lock any conversation or API request to `local` (this device only), `own` (paired devices and configured LAN engines), `groups` (paired devices and private groups), or `public` (any peer). Enforced by the node across local engines, GPU Pools, whole-model peers, and failover — refused with 404 rather than widened.
- **Local secret & PII redaction in Chat:** scans outgoing messages locally before sending off-device for API keys, tokens, private keys, database URLs, passwords, emails, phone numbers, SSNs, and Luhn-valid card numbers, with one-click reversible placeholder redaction restored locally in the reply.
- **Block a peer (`blocked_peers`):** Block in a peer's details (or Peers › Seen before) lets it go at once; it is refused each time it comes back, never served, asked, dialed or told of to other peers. Unblock in Seen before or Settings › Privacy.
- **Add a peer by its address (`POST /api/peers/add`, `state.swarm_address`):** Peers › Add peer… shows your own iroh address (with a QR code) and dials an address another owner sends you; the peer is kept only once it authenticates and is admitted, and is remembered like any other (**Found by: You added it**).
- **Peers › Seen before:** peers you met before and are not connected to now, from the peers your node remembers (with when it last met them and the nickname they last announced, now kept in `peers.json`) and from your leaderboard (`state.seen_peers`). Peers also notes how many connections were turned away since the node started, and why (`refused_peers`).
- **QR codes:** a group invite shows a QR code beside its copy field, and your peer ID one wherever it is copied (Friends & Devices, Settings › General). A small encoder (`src/shared/ui/qr-code.ts`: byte mode, level M, versions 1 to 40), checked against a reference encoder; no new dependency.
- **Friends & Devices › group members:** an Online column.
- **GPU Pool:** General shows the payout split, replicas, failovers and what the tuner measured while a pool runs; the Logger keeps the latest 1,000 events (the state carries the newest 50, with `events_total`) and **Export (.txt)** saves them all (`GET /api/pipeline/log`); GPUs & layers has **Clear shard cache now** (`POST /api/pipeline/shards/clear`), which keeps the shards a running, starting or helped pool uses.
- **AMD ROCm Radiance stack & GPU Pool speedups:** added `radiance` (`stilldeadcode/radiance:2.9.0`) to `docker-compose.gpu.yml` and auto-detection on `http://127.0.0.1:8001/v1`, defaulted ROCm stage workers to `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE` and `HSA_ENABLE_IPC_MODE_LEGACY=0`, and accelerated `Qwen4Exp` short-context QSA indexing and ROCm MoE/linear-attention execution.
- **Activity requests log and tokens:** `GET /api/activity/requests?days=&limit=` lists this node's own requests (one per receipt, newest first, at most 500) with peer, model, direction, tokens read and written, price and Swarm Points; activity rows, the State's `activity.rows` and the CSV export (`prompt_tokens`, `reply_tokens` columns) now carry tokens too.
- **Activity cross-filters, balance line, open-in and Requests tab:** Activity narrows its chart, totals and tables to one peer and/or one model; the chart adds a dashed running balance (shared less used since the period began) with a legend in both designs; a peer or model in a row opens it in Peers or the Library; by-model, by-peer and by-day rows show tokens read and written; a new Requests tab lists each request (time, peer, model, direction, tokens, points), sortable and capped at the newest 500.
- **API keys show when they were made and last used:** each key card in Settings › API shows its creation date and when a request last came through it; `api-keys.json` records `last_used_at` (older files load as never used) and the state's `api_keys.keys[]` carries it.
- **Settings › Privacy: serve peers' image requests (`peer_images`):** a switch for the existing setting, off by default, saying plainly that the built-in content check reads text only.
- **Settings search:** a box at the top of Settings hides every setting, card, section and section-list entry whose label and help do not hold all the words typed, shows the matching sections together, and says when nothing matches; in both designs.
- **Export, import and reset settings:** Settings › General › Settings file exports the settings as JSON without `engine_keys` or `own_machines`, imports such a file, and resets to the defaults (new `GET /api/settings/defaults`); import and reset first list every setting they would change and ask, then save through `PUT /api/settings`. Identity, ledger, groups, paired devices and API keys are never touched.
- **Server log viewer (`GET /api/logs`):** the node keeps its last 1,000 log lines in memory (the same text it writes to stderr) and serves them, behind the usual control guards, with `level` and `limit`; Settings › General › Help › View log shows them with a level filter, copy and download.
- **Keyboard shortcuts:** `?` (or Settings › General › Help, or the desktop app's Help menu) lists every shortcut the page answers to, and Ctrl/Cmd+1 to 8 switch to the sidebar's views. The page also follows its address fragment (`#settings`, `#settings/keys`, `#chat`, `#shortcuts`, `#logs`...), which the desktop app uses to open a view.
- **Richer tray menu:** the tray and the Node menu add Open Chat, Open Settings and Copy my peer ID, and their status line shows requests being served and downloads under way beside the peer count; Help adds Keyboard shortcuts. The app opens a view by loading its window's address with a fragment the page follows, with no IPC or preload script.
- **Desktop notifications (`desktop_notifications`, off by default):** Settings › General › Desktop app turns on notifications for a peer's first connection this session, a finished download, serving stopped by the content check, and a group joined; events close together are told as one, and each kind at most once a minute.

### Changed
- **Unified Library & GPU Pool hardware monitor:** consolidated all models — local, network, and multi-GPU splits — into **Library** with a new `Split across GPUs` filter and zero duplicate rows (running splits merge onto their live Library row, and peer warm-cache entries no longer duplicate already-live models). Added `Split model`, `Start`, `Stop`, `Remove`, and split inspector tabs (`GPUs & layers`, `Split & privacy`) directly in Library, and enforced double-click = Chat only (never auto-starts or re-downloads stopped splits). Converted **GPU Pool** into a pure GPU & cluster hardware monitor showing an active split card, the Available GPUs table (runtime, VRAM, lending mode, live serving job with one-click `Chat`), `Memory & cache` (with `Clear shard cache now`), `Tuning`, and `Logger`.
- **Chat: Options shows only what the model honors:** the **Thinking** switch shows only for a model known to reason (llama-server's chat template, Ollama's `thinking` capability, or a probe whose first words were reasoning), and only then is `reasoning_effort: "none"` sent; each sampling field shows only when the engine's kind is known to read it (llama-server, vLLM, Ollama, LM Studio, MLX and radiance all six, the GPU Pool temperature, Top P and seed; any other none), and the Sampling group hides when nothing is left. Local models in the state carry `thinking` and `sampling`, network models `sampling` (what every provider honors), the `thinking` capability joins `capabilities` and a catalog entry gains `sampling`; older nodes drop both and are read as saying nothing. Capabilities remembered from before are asked again once, to learn `thinking`.
- **Unified Library & Get Models → GPU Pool escalation (Option B) + Start-time live guard:** removed the unscalable top banner and duplicate quick-add chips from GPU Pool so GPU Pool stays a clean active-splits & lending workspace (`Find a model in Library` / `Browse Get Models` when empty); added **Split across GPUs** escalation in Library (General details, row menu, and empty search results) and Get Models (with one-click **Open in Chat** when already live on a peer); guarded all GPU Pool start entry points (toolbar, row menu, Chat quick-start, and external links) with a provenance-aware live-model check before downloading shards; refreshed discrete-GPU free VRAM periodically while idle; and stacked forms inside Studio's right-hand inspector cleanly so memory cap presets never overflow at `1024×768`.
- **Legal & privacy hardening (lean Option A):**
  - Removed WebTorrent, the PirateFace/BitTorrent magnet index, `/api/bt-index/*` and `/api/pirateface/*` routes, `torrent_limits`, and `magnet:` protocol handling (also dropping the MPL-2.0 `node-datachannel` native addon). Verified model downloads use Hugging Face HTTPS and encrypted iroh QUIC P2P only.
  - Made P2P model file seeding strictly opt-in (`share_model_files: false`, `seed_models_dir: false`), aborted in-flight file upload streams when sharing pauses or file seeding turns off, and started brand-new desktop profiles local-first (`public_network: false`, `license_lookup: false`) until the user opts in.
  - Preserved `USE_POLICY*` and `ACCEPTABLE_USE*` notice files in downloaded model bundles (`file-safety.ts`), never fabricated `gated: false` on missing metadata, stopped logging raw `/?token=<controlToken>` URLs, and switched Problem Details `type` URIs from `https://uswarm.dev/problems/` to `urn:uswarm:problem:`.
  - Separated pure MIT `LICENSE` from `TERMS.md`, generated and bundled `THIRD_PARTY_NOTICES.txt` (`scripts/generate-notices.ts`), updated `PRIVACY.md`, `SECURITY.md`, `README.md`, and operator docs, and refined UI copy (SHA-512 update verification wording, subtle Chat AI accuracy note, honest Split processing disclosures).
- **Settings → Engines clarity:** surfaces live GPU Pool status at the top of Settings → Engines, adds `+ Radiance (:8001)` to the external engine quick-add chips, switches stopped `llama-server` from a green installed dot to a muted `Stopped · Installed` chip, and collapses it to a quiet optional row when GPU Pool or another engine is already active.
- **Honest GPU Pool split processing:** removed the `Enhanced` and `Maximum` activation-noise / depth tiers (`pipeline_privacy_shield`) after empirical activation-inversion testing showed 94–100% prompt recovery alongside 9–14% model accuracy loss. Simplified GPU Pool to Split (Head + Tail) vs All Cloud with honest privacy disclosures across UI and docs, made Head-and-Tail split planning fail closed, and redacted `token_ids` from slow-forward helper logs.

### Fixed
- **macOS DMG license encoding:** added a BOM-free `build/installer/license-mac.txt` copy for macOS `dmg` and `pkg` targets so `dmgbuild`'s `mac_roman` encoder succeeds while Windows NSIS keeps UTF-8 BOM in `build/installer/license.txt`.
- **Concurrent Mistral 5 Public Swarm batching (`mistral5_stage.py`):** `Mistral5StageBackend.forward_batch` now supports `StageForwarder`'s `session_ids`/`token_ids` contract alongside `items` and advertises `supports_batch: True`, fixing empty stream termination when 2+ users decode concurrently.
- **Apple Silicon MLX Gated DeltaNet rollback (`stage_mlx.py`):** snapshot and restore immutable `ArraysCache` state references on `truncate` and `compact_tree` so rejected speculative drafts never corrupt hybrid Qwen state.
- **Nostr discovery reliability (`discovery.ts`):** replaced dead default relays (`nos.lol`, `nostr.mom`) with `relay.damus.io`, added per-relay exponential backoff (up to 30 min) and staggered/coalesced multi-channel publishes to prevent per-IP burst rate limits, kept healthy relay subscriptions open across refresh ticks, and lowered `RelaySocket` connect-abort warnings to debug.
- **Head + Tail HTTP Range shard slicing (`pipeline-shards.ts`):** enabled HTTP Range slicing for `Split (Head + Tail)` (`extraRanges`) and 1–2 shard stages so Mistral 5 Head + Tail pulls only its needed layer tensors (`stage-0-1.safetensors` + `stage-51-52.safetensors`) instead of 38 GB+ of full shards.
- **Solo GPU Pool stability when unrelated peers disconnect (`head-coordinator.ts`):** return only actually-assigned helper peers (`orderedRemotes`) in `activeHelpers` instead of all probed candidates, so a 100%-local pool is never torn down when an unused peer disconnects.
- **Clean process-group teardown for `TP>1` GPU Pool workers:** `stage-worker.ts` now launches `torchrun` / `mlx.launch` workers in their own POSIX process group and signals/reaps the full tree on `cleanup()`, preventing orphaned rank processes from holding GPU VRAM across stop/start cycles.
- **Mistral 5 stage session cleanup & speculative acceptance floor:** fixed `Mistral5StageBackend.close(sid, save_prefix_id)` signature so back-to-back requests release `_graph_sid` cleanly, and lowered the MoE speculative fallback threshold in `speculative-decoding.ts` (`0.45 → 0.25`) so brief acceptance dips do not throttle MTP=3 down to `k=2`.
- **Single-stage `ngram_and_forward` / `draft_and_forward` verification:** `stage_server.py` now forwards `draft_ids`, `tree_tokens`, and sampling options when Stage 0 is also the last stage, preventing single-stage speculative passes from skipping verification and sampling past rejected drafts.
- **Thinking-off compatibility with Mistral vLLM tokenizers:** `Engine.infer` now steps down cleanly (caching the accepted form per model) when an engine returns HTTP 400 rejecting `chat_template_kwargs` or `reasoning_effort: "none"` instead of ignoring them.
- **Peers: a peer unblocked within five seconds of being blocked stayed away for up to two minutes:** its old connection, kept open for the notice that removed it, stood in the way of dialing it again and was closed anyway. It is now closed at once and the peer dialed anew.
- **GPU Pool: clearing the shard cache, and its disk cap, could delete a Hugging Face cache's own models:** both deleted every `models--*` folder in the models folder, so a models folder that is (or holds) a Hugging Face cache could lose models other tools downloaded, the cap doing so without being asked. Now only folders a pool's shard download made, marked with a `.uswarm-pool-shards` file, are deleted. Shard folders downloaded before this release are no longer cleared automatically; delete them by hand if you want the space.
- **Sizes and parameter counts just under a unit boundary:** 999,999,999 bytes shows as 1.0 GB rather than 1000.0 MB, and 999,999 parameters as 1M rather than 1000K. A model size typed as "1,5" is no longer read as 15.
- **Chat: redacting a card number kept the words around it apart:** the card pattern no longer takes the space after the number, so "card 4111 … 1111 exp" redacts to "card [CARD_1] exp" rather than "card [CARD_1]exp".
- **GPU Pool shards are checked against Hugging Face before they are used:** each downloaded shard must match the SHA-256 the hub lists for it (config, index and tokenizer files: their git blob id); one that does not is deleted and fetched afresh next time, and when the hub does not list the files nothing is downloaded. Before, a shard was used as it arrived.
- **Settings: Limits & rates, API and the sections after Privacy showed nothing:** a missing end tag in the Privacy section nested every later section inside it; a packaging test now checks that every element of the page closes where it should.
- **GPU Pool shard downloads refuse a repository id with a `..` segment:** the downloader's own check now uses the same repository rule as the rest of the node, so no id can turn the download URL into another path on the hub.
- **Tests:** the seven tests that failed on Windows or under load now pass, the welcome screen is dismissed without a race in every browser test, and new tests cover a hostile peer against the file seeder, the GPU Pool's co-op access, pipeline frame limits, shard downloads and decoy padding.
- **Hugging Face downloads longer than 30 seconds:** the connect timeout no longer cuts off a file that is still arriving.

## [4.0.0] - 2026-12-15

### Upgrading
- **Every remaining `sidecar` name is now `uswarm`, protocol included: upgrade every node you run together.** This is a coordinated protocol version bump ([The peer protocol](docs/17-protocol.md#compatibility)):
  - **The peer protocol is `uswarm_v1`, which cannot talk to `sidecar_v9` nodes.** Nodes of the two versions neither connect nor find each other on Nostr or the DHT (the announcement tag, the DHT topic and the `uswarm_announcement` KRPC query all changed).
  - **Identities derive new network keys and ports.** The peer id stays the same, but every key-derivation label changed (`'uswarm iroh key'`, `'uswarm nostr key'`, `'uswarm iroh port'`, `'uswarm dht port'`), so a node has a new iroh key, Nostr key and UDP ports; open the new ports in a firewall that names them. Remembered peer addresses from `sidecar_v9` are not reached.
  - **Old receipts no longer count.** Receipts are version 4, signed as `uswarm-receipt-v1` (was 3, `sidecar-receipt-v3`); the node drops the old ones from `receipts.jsonl` with one logged line, so standing earned from them starts again. The ledger is kept.
  - **Group invites and rosters signed under the old context are invalid.** A group you own is signed again under `uswarm-group-roster-v1` when the node starts: send its members new invites (`uswarm-invite:`). A group you joined is left, with one logged line: ask its owner for a new invite. Pairing your own machines and the cluster tunnel use new contexts too (`uswarm-pair-v1`, `uswarm-cluster-tunnel-v1`); machines already paired stay paired, but both must run this version.
- Review **Public pending** in Library. Older versions could save a private Swarms selection as a public request for a model with unclear terms. Choose **Swarms** again or **Off** to clear it.
- **Node.js 22.18 or newer** is required (was 22): the code is TypeScript, run by stripping types with no build step. `scripts/install.sh` checks the minor version.
- **The headless installer installs as `uswarm`.** Run the new installer as you ran the old one: it installs the `uswarm` command, `uswarm.service` (or the launchd agent `app.uswarm.node`), `/opt/uswarm` or `~/.local/share/uswarm` and `/etc/uswarm/uswarm.env` or `~/.config/uswarm/uswarm.env`, then stops `sidecar.service` (or `app.sidecar.node`), moves `/etc/sidecar/sidecar.env` or `~/.config/sidecar/sidecar.env` unchanged and removes `/opt/sidecar` or `~/.local/share/sidecar` and the other old files through their manifest. The `sidecar` command is removed, including the one an in-between release left to run `uswarm` ([Moving an install from the earlier name](docs/12-server.md#moving-an-install-from-the-earlier-name)).
- **The data directory is `~/.uswarm`, or `/var/lib/uswarm` for a machine-wide install, and the old one is moved there once.** `uswarm start` without `--data-dir` moves `~/.sidecar` to `~/.uswarm` when `~/.uswarm` does not hold a node yet (one rename, logged once), so identity.json, ledger.json, settings.json, receipts and the rest keep the same peer id and credit. The installer moves `/var/lib/sidecar` or `~/.sidecar` the same way, gives a machine-wide install's data to a new `uswarm` account and removes the `sidecar` account it had made. A node started with `--data-dir` is never moved.
- **Environment variables are `USWARM_*`** (were `SIDECAR_*`): `USWARM_ENGINE_KEYS`, `USWARM_PORT`, `USWARM_IN_BACKGROUND`, the installer's options (`USWARM_ENGINES`, `USWARM_SHARE`, `USWARM_NICKNAME`, `USWARM_PORT`, `USWARM_NOSTR_RELAYS`, `USWARM_IROH_RELAYS`) and the GPU Pool's tuning variables. **Deprecated:** for this release only, the node, the desktop app and the installer's launcher still read a `SIDECAR_<NAME>` where `USWARM_<NAME>` is not set, with one warning per variable; `USWARM_` always wins. Rename them in `uswarm.env` and your scripts before the next release. Test-only variables (`USWARM_TOOL_MODEL`, `USWARM_BUILT_APP`, `USWARM_LIVE_HUB`, ...) are renamed outright.
- **The desktop app moves its `sidecar` data folder into the `uswarm` one** the first time it starts, unless the new folder already holds an identity, so no identity, ledger, setting or chat is lost (it no longer runs from the old folder); a profile given with `--user-data-dir` always wins.
- **The page's `localStorage` keys are `uswarm_*`** (were `sidecar_*`). The page moves each old key to its new name once, when it loads, then deletes the old key, so conversations (and closed-tab copies), the theme, the views, table sorts and column widths and the welcome flag survive; a key already under the new name wins.
- **The Docker Compose service and volume are `uswarm` and `uswarm-data`** (were `sidecar` and `sidecar-data`). Copy the old volume into the new one before the first start, or the node starts with a new identity and an empty ledger ([Docker volume](docs/12-server.md#docker-volume)); with the project named `uswarm` (the folder's name by default; `docker volume ls` shows yours):
  ```bash
  docker volume create uswarm_uswarm-data
  docker run --rm -v uswarm_sidecar-data:/from:ro -v uswarm_uswarm-data:/to alpine cp -a /from/. /to/
  ```
  Remove `uswarm_sidecar-data` once the node has come up with its old peer id.
- **Errors of `/api/*` are Problem Details** (`application/problem+json`, RFC 9457) with a stable `code`. The OpenAI-style `error` object is still in the body, with the same message, so existing clients keep working; `/v1/*` and the keyed listener are unchanged ([Errors](docs/06-api.md#errors)).
- **The API's `sidecar` object is now `uswarm`** on every inference reply (OpenAI and Anthropic, whole and streamed) and on each model of `/v1/models`. Clients that read `sidecar.cost`, `sidecar.peer` and the rest must read `uswarm.*`. The routing request field `sidecar.min_bits_per_weight` is now `uswarm.min_bits_per_weight`; **deprecated:** a request's `sidecar` object is still read, for this release only, where `uswarm` is not given.
- **Breaking: `startApp()` resolves to `{ facade, url, close }`.** The deprecated `StartedApp.sidecar` alias is removed: use `facade`.
- **From source, the entry point is `src/server/cli.ts`** (was `server/node.js`); `npm start` runs it.
- **USDC / x402 payments and the built-in wallet have been removed.** µSwarm launches 100% credit-only: credits (shown in the UI as **Swarm Points**) are non-monetary swarm ratio units with no cash value and cannot be bought, transferred, or cashed out. Existing `settings.json` payment keys are automatically dropped on startup with one warning log line. Any existing `wallet.json` file in your data directory is **never deleted** by µSwarm so you retain full self-custody recovery access to your key if you ever created one.

### Added
- **Studio, a second design for the page**, chosen in Settings → General → Design and applied at once: an icon rail with µSwarm's logo, the theme and Settings, and beside it the view's panel of sections and system card, which folds away from its chevron (open from 1280 px unless you choose; folded, its sections show as chips above the list), a section list holding each view's own filters, sections or conversations, a 58 px header line, roomy 48 px rows with the selected row marked by a blue edge, a right-hand inspector (resizable and collapsible) with the selected model's facts and its Chat action, and a system card in place of the status bar; the Activity view draws its days as a bar chart. From 600 to 1023 px the details go back under the list, and below 600 px it is Classic's phone layout. It uses the Geist fonts, bundled under the SIL Open Font License; nothing is fetched from the web. Classic stays the default and looks as before. The choice is kept per browser or desktop window, never sent to the node ([Settings](docs/16-settings.md)).
- **MoE expert RAM offloading (`pipeline_ram_offload`, default `true`)** in GPU Pool PyTorch stages: keeps hot MoE experts in a GPU VRAM-LRU cache and streams cold experts from host system RAM over PCIe via a shared pinned staging buffer, allowing 185B–350B MoE models to run on 24–64 GB GPUs without OOMing while adding zero overhead when a model fits in VRAM.
- **One-command GPU server helpers:** `--lend-gpu off|friends|public` on `uswarm start` (and `USWARM_LEND_GPU` in `uswarm.env`), plus `docker-compose.gpu.yml` for NVIDIA CUDA (`uswarm-nvidia`) and AMD ROCm (`uswarm-amd`) GPU Pool containers with host networking.
- **`npm test` passes on any machine, and `npm run test:doctor` says what it skips.** A test that needs a piece the machine lacks (llama.cpp's programs, Python with numpy, Playwright's Chromium, symbolic links, a POSIX system) is skipped with the reason instead of failing (`tests/support/requirements.ts`). Tests that only need an engine serving the fixture run against `tests/support/engines/gguf-engine.ts` where `llama-server` is missing, and the tests' Nostr relay keeps its events in memory where `better-sqlite3` has no build. Tests that assumed POSIX paths, `sh`, or the developer's own LM Studio folder now run on Windows too ([Development](docs/20-development.md#optional-pieces-and-skipped-tests)).
- **Desktop installers for every platform**, each showing the MIT license and terms of use first ([Getting Started](docs/03-install.md#desktop-app-recommended)):
  - Windows x64 and arm64: an assisted installer, for you alone or (with an administrator) for everyone, with a choice of folder and µSwarm shortcuts; and a portable `.zip`. Uninstalling keeps your data folder.
  - macOS (Apple Silicon): a `.dmg` and a `.pkg`.
  - Linux x64 and arm64: `.deb`, `.rpm` and `.tar.gz` beside the AppImage, with a menu entry, the `uswarm://` and `magnet:` link handlers and the `uswarm-desktop` command.
  - Builds are signed, and Mac builds notarized, when the repository holds the signing secrets; otherwise Getting Started says how to get past the SmartScreen and Gatekeeper warnings.
- **Commands for the `uswarm` CLI** ([docs/05-cli.md](docs/05-cli.md)): `start`, `status`, `models` (`share`, `unshare`, `pull`, `delete`), `chat`, `config` (`list`, `get`, `set`), `keys` (`list`, `create`, `revoke`), `doctor`, `version` and `help`. They reach a running node over its HTTP API (`--url`, `--json`, `USWARM_CONTROL_TOKEN`); secrets are read from stdin and shown masked. On a terminal `start` prints a banner and where the page and APIs are; for programs its first line is still the JSON `ready` object.
- **`GET /healthz` and `GET /readyz`** for load balancers and containers, which need no control token and name nothing private; the container image's health check calls `/healthz` ([Health checks](docs/12-server.md#health-checks)).
- **`GET /metrics`**, Prometheus text named by OpenTelemetry's conventions (requests, durations, tokens, credit in base units, peers, engines, readiness), and **named events on `/api/events`** (`peer.connected`, `engine.up`, `download.finished`, `request.served` and others) beside the state ([Metrics](docs/06-api.md#metrics)).
- **Logs with levels and JSON lines** (`--log-level`, `--log-format`, `startApp({ logger })`), all to stderr, and an `x-request-id` on every HTTP answer that errors and log lines name ([Logs](docs/12-server.md#logs)).
- **A typed client for the HTTP API**, `src/shared/protocol/api-client.ts`, generated from `docs/openapi.yaml` (`npm run api:client`), and the node's state typed once as `NodeState`; the CLI and the page call the node through it ([Typed client](docs/06-api.md#typed-client)).
- **Documentation:** numbered pages in reading order with a glossary ([docs/02-glossary.md](docs/02-glossary.md)), a reference page listing every environment variable, port and versioning rule ([docs/18-reference.md](docs/18-reference.md)), a [Build on µSwarm](docs/07-build-on-uswarm.md) guide, the [peer protocol](docs/17-protocol.md), a [repository guide](docs/24-repository-guide.md), an OpenAPI spec that describes every operation and field, the API reference published on GitHub Pages, `llms.txt` for AI tools, and `AGENTS.md`, the one guide for coding agents. Tests keep the docs, the spec and the server in step.
- **`npm run test:setup`** downloads the llama.cpp build the tests run, pinned by release and SHA-256, so the tests need no `llama-server` installed; CI uses the same pin ([Running tests](docs/20-development.md#running-tests)).
- The page serves `robots.txt` (disallow all), a web app manifest and its icons.

### Changed
- **Studio's view panel can be resized** by dragging its right edge (or with the arrow keys, Home and End once it has focus; a double click goes back to the default), between 184 and 360 px, and keeps that width in this browser. Dragged well under its narrowest it folds. Everything in it fits at every width: long words wrap or end with "…", and a conversation shows its rename and delete buttons only when hovered, focused or open. Each rail icon's tooltip names its view first, then says what it holds.
- **Switching between light and dark cross-fades**, in Classic and Studio: the old look fades out as the new one fades in, whether you pick a theme or the device switches while the theme is System. Under reduced motion, or in a browser without view transitions, it switches at once.
- **The welcome screen fits every window**, in both designs: each of its four steps is one screen tall and wide from a 360x640 phone to a 2560x1440 desktop, its art shrinking first and giving way on short windows, its type and spacing scaling with the window, five settings in two columns on wide screens. Steps cross-fade with a short slide, the screen fades in and out, and the terms open in place without pushing the call to action away; none of it moves when the system asks for less motion. On the smallest phones the last step scrolls inside, its call to action held in view.
- **User-facing "credits" copy renamed to Swarm Points** across the page, CLI output, installer terms, and docs (with **Swarm ratio** for `shared ÷ used`), while keeping internal API/settings/wire identifiers (`credits`, `newcomer_credit`, `credit_to_spend`, etc.) unchanged for compatibility.
- **Downloads and update checks name the app as `uSwarm/<version>`**, and messages and the managed engine's label ("µSwarm managed") say µSwarm.
- **Clarified GPU Pool privacy labels and operator guidance:** Standard / Enhanced / Maximum modes plainly state that helpers receive intermediate hidden-state activations rather than raw text (best-effort heuristic defense, not cryptographic encryption), while All Cloud sends full prompts to remote GPUs; `docs/13-operators.md` adds a plain-English note on serving strangers and text-only content moderation.
- **Every table in the page sorts by any data column**, uTorrent-style: a press on a header sorts ascending, again descending, a third time back to the table's own order, numbers by value, text naturally and statuses by meaning, with the empty last; each table remembers its sort and column widths, and filters and sorts combine. Friends & Devices, the GPU Pool's tables (the GPUs & layers list is now a table), Activity, Downloads, Files, Providers, Engines, Wanted, members, spot checks and exchanges sort as the Library and Peers lists did. In a phone-sized window, where a list's headers make way for cards, a **Sort by** select and a direction button above it sort by the same columns, sharing the header's sort ([page components](src/page/README.md)).
- **The page's design pass** (a classic desktop client, with a few chat and settings touches):
  - **Settings is a section list with cards.** General, Engines, Sharing & seeding, Privacy, Limits & rates, Discovery and API are listed on the left; each section is cards of rows with the name and a line of description on the left and the switch, field or button on the right. Under 1,024 pixels the sections sit above the cards. On/off settings are switches; number fields share one width with their unit beside them.
  - **Chat:** the model picker is a chip in the message box, beside **Options** and the route; the model list opens upward and works from the keyboard; Escape closes Options. **Clear chat** asks before deleting a conversation's messages. Your own messages are readable in the dark theme, and the conversation column widens on large screens.
  - **Every control has a tooltip** that says what it does, shown when the pointer rests on it or the keyboard reaches it, hidden by Escape, and kept inside the window at any size, in place of the browser's own titles. Labels are in sentence case, and small buttons (message actions, share choices, filters) are at least 24 pixels tall.
  - **The window says when the node is gone**: a strip across the top, and the views and node actions dimmed and out of reach until it is back.
  - **One set of line icons** replaces the emoji and text glyphs on buttons, menus and chips. The view shown in the sidebar is tinted rather than solid, so the list's selected row is the one solid accent.
  - **Every size fits.** Under 768 pixels the sidebar is a drawer behind a menu button; under 1,024 the toolbar shows icons with tooltips and the conversations open from a **Chats** button; on a phone, lists show each row on two lines, the network filters fold behind one **Filters** button and the status bar keeps peers, sharing and your id without scrolling sideways.
  - **Get Models:** the search is in the toolbar, row actions are quiet until pointed at, a model you already have offers **Open in Library** instead of a download, and the sort select shows only where the column headers are hidden.
  - **Lists and panes:** tables lose their zebra stripes for hairlines and no longer show a stray scrollbar; tabs, segments and rows show hover; a model's General tab groups its facts into Model, Where it runs, License and Identity; the peer's model count includes models you hold too; Activity draws Swarm Points shared and used as two lines over a scaled grid.
  - **Words:** Friends & Devices speaks of the public network and private groups, as the glossary does; the welcome screen's last step lists what your node can already do (engine, peers, discovery), and its switches use the words Settings uses.
  - **Accessibility:** visible keyboard focus on every control, switches and tab panels announced as such, labelled engine fields, a heading per view, and reduced motion respected.
  - **Desktop app:** a **Help** menu on Windows and Linux with the documentation and **About µSwarm** (the version), and a window that opens in the theme's own background instead of white.
- **The page requires Trusted Types.** Its Content Security Policy now has `require-trusted-types-for 'script'; trusted-types uswarm` and `style-src 'self'`: HTML reaches the page only through one policy, and sizes computed from data are set through the CSSOM.
  - **Status bar:** the swarm ratio is the compact **Ratio X.XX×** pill, drawn with the bar's other buttons; its tooltip gives Swarm Points shared and used.
- **The page's files are served from new paths**: the shared modules under `/shared/` and images under `/images/`. Nothing on the wire, on disk or in `localStorage` changed.
- **Dependencies:** js-yaml 5, ws 8.23.2, Electron 45.7, Playwright 1.66. Packages that run install scripts are approved by name and version in `allowScripts`.
- **Internal:** the codebase is TypeScript with `npm run typecheck` at zero errors in CI; code is in `src/` in folders by domain, files are named after what they hold, the page is split into layers and its styles into layered stylesheets, the HTTP routes are split by tag, and the test suite has one file per module with real waits instead of sleeps. Nothing a client sees changed beyond what is listed here.

### Deprecated
- `SIDECAR_<NAME>` environment variables and options-file entries, read for this release only where `USWARM_<NAME>` is not set, with a warning. Use `USWARM_<NAME>`.
- A request's `sidecar` routing object (`sidecar.min_bits_per_weight`), read for this release only where `uswarm` is not given. Use `uswarm`.

### Removed
- `StartedApp.sidecar`, the deprecated alias of `facade`, and the `sidecar` command an in-between installer left to run `uswarm`.
- **Optional USDC / x402 payments and built-in EVM wallet** (`src/server/payments/`, `/api/wallet*`, `/api/payments*`, `payment_*` settings/flags, `payment_*` wire messages, and `@x402/*`, `viem`, `hardhat`, `solc` dependencies). Archived on branch `archive/x402-payments`. Existing local `wallet.json` files are left untouched on disk.
- The stale `skills/sidecar/` copy of the agent skill (use `skills/uswarm/`).
- Dead code, including the unused hybrid topology planner.

### Fixed
- Chat asks before sending a local first draft to a replacement peer. Clearing the chat revokes prior consent. Empty replies and errors no longer displace real turns from the prompt.
- Pending edits can recover on reopen. Chat preserves unreadable history and applies trimming only after a successful write. Exports include independent changes from other tabs.
- Bulk sharing and keyboard shortcuts preserve group-only access. Sharing controls wait for pending updates in the same window.
- Library keeps private group choices separate from public requests and reports failed group changes.
- Chat pins local requests to configured engines and asks before sending existing history to a changed off-device route or model. Canceling keeps the draft.
- Chat merges independent edits across tabs, warns when changes cannot be saved and offers JSON export before trimming history.
- **Installing `llama-server` from the app works again.** llama.cpp's "latest" release carries no binaries; the managed engine now takes the newest numbered release with a build for this machine, still checked against GitHub's SHA-256.
- **GPU Pool:** AMD ROCm GPUs are detected without `rocminfo` (from `/dev/kfd` and sysfs), several AMD or NVIDIA GPUs in one machine are counted with their VRAM, FP8 is used only on GPUs that support it (gfx94x, gfx95x, gfx12xx), and helpers no longer stay busy after a model is switched or stopped.
- **Desktop icons:** Windows shows µSwarm's name and icon in the taskbar and notifications (the app id is `io.uswarm.desktop`), the Windows tray icon is sharp at every scale, and Linux gets a high-density tray icon.
- **The desktop app launches on Windows** from a repository path with a trailing backslash.
- **The command line:** every switch can undo a saved choice (`--no-share-new-models`, `--license-lookup`, `--no-peer-images`, `--public-network`); numbers must be plain decimals (`0x10`, `1e3` and empty values are refused); an empty `USWARM_ENGINE_KEYS` no longer stops the node; Ctrl-C during start-up shuts down cleanly, and twice exits at once.
- **Errors:** Anthropic-style errors carry `code` and `retry_max_tokens` when credit runs out, as OpenAI-style ones did; a failure to set up the pipeline environment keeps its status instead of becoming a 500.
- **The container image includes `workers/`**, which the GPU Pool needs.
- **Large downloads no longer leak listeners** when the disk falls behind.
- **The pairing controls name the code's real format** (8 characters, `XXXX-XXXX`), not "6-digit".
- **Docs that disagreed with the code**, including 23 settings missing from the settings page and three wrong defaults, routes missing from the API page, the agent skill's routing order, and the spec's types for the disclosure version and discover sorts.
- **A node whose DHT port Windows keeps for itself starts.** A node's DHT port is derived from its identity, and one that fell in a range Windows reserves (`netsh int ipv4 show excludedportrange protocol=udp`) stopped the node with `bind EACCES`; it now takes another port, as it already did for a port in use.

### Security
- **The control API needs a token from other machines.** With `--host 0.0.0.0`, as in the container image, anyone who reached the port could claim `Host: localhost` and take the wallet's recovery key or withdraw. A request from another machine now needs the control token (`control-token` in the data directory, printed at start), as a bearer token or through `/?token=<token>`; requests from this machine work as before.
- **BitTorrent downloads are verified.** The list of expected digests was never filled, so any torrent was accepted. A download that names a repository is now checked file by file against Hugging Face's digests at the pinned commit (LFS files by SHA-256, others by git blob id), and a file that differs or that the repository does not hold stops it before anything reaches `models_dir`; a repository the hub cannot answer for is not downloaded. A pasted magnet with no repository is checked only by BitTorrent's piece hashes and reported `verified: null`.
- **One loopback check.** Three copies disagreed (one took `127.0.0.1.evil` as loopback); the control listener, the swarm, the release downloads and the desktop updater now share `isLoopbackAddress`.
- **Release downloads** of the managed `llama-server` and the pipeline's `uv` follow redirects only to GitHub's own hosts and keep a file only when it matches the release's SHA-256.
- **The RPC URL no longer leaks** in a failed withdrawal's error; it often holds the provider's key.

## [3.2.0] - 2026-12-14

### Added
- **Newcomer-friendly sharing and swarm ratio.**
- **"Public All-Cloud" pooling:** run a model with no local layers on paired or public swarm GPUs.

### Changed
- GPU and WAN pooling is about 2.2× faster.
- README benchmarks are updated for Qwen4 on 2× L4 and 2× L40S, over LAN and WAN.
- The repository root layout was cleaned up.

### Fixed
- Pooled `reasoning_content` streaming and the speed of one-token pool replies.
- Front-end and back-end QA bugs and undefined calls, with regression tests.

## [3.1.0] - 2026-12-13

### Added
- **BitTorrent model distribution:**
  - A magnet index of about 139k open-weight models.
  - Seeds and leechers scraped over BEP-15 UDP trackers and the BEP-33 Mainline DHT.
  - Hugging Face HTTP web-seeds (BEP-19).
  - Per-model seed toggles and speed caps.
  - Infinite-scroll browsing.
- **Pipeline-parallel GPU swarms** across Apple MLX, NVIDIA CUDA (including native `mlx-cuda`) and AMD ROCm, over iroh QUIC:
  - shard-only downloads
  - Head-and-Tail Shielded privacy
  - a zero-copy TLS 1.3 tensor lane
  - multi-stage KV prefix caching
  - Native MTP and EAGLE-3 speculative decoding, with tree drafting
  - fused Triton INT4/FP8 kernels
  - FP8/INT8 KV cache
  - local NCCL/JACCL tensor parallelism
  - hot failover to standby helpers
  - automatic setup of the GPU worker runtime (uv, Python 3.12, CUDA/MLX/ROCm)
- **Opt-in public swarm GPU pooling**, with automatic discovery and per-model swarm joining.
- **Engines and models:**
  - A managed `llama-server` installed in one click, with SHA-256 verification.
  - Relay-only privacy mode.
  - Native OS file and folder pickers.
  - Safe deletion of local models.
- **Desktop and page:**
  - Desktop auto-updates from GitHub Releases: unsigned-safe on macOS, `electron-updater` on Windows and Linux.
  - A redesigned desktop UI with onboarding, Swarms and GPU Pool views, and a context menu on model rows.
  - The agent skill (`skills/uswarm/SKILL.md`).
- **Model formats:** Kimi K2 block-FP8 and K2.5 INT4 checkpoint loading.

### Changed
- The repository URLs point to `bradAGI/uswarm`.
- The crypto wallet is hidden by default; usage is governed by a free swarm ratio.

### Fixed
- Windows `llama-server` detection on IPv4 and custom ports.
- Electron clipboard permission.
- Pipeline layer splits are capped by each GPU's VRAM.

### Security
- Fixes from a security audit, released with v3.1.0.

## [3.0.0] - 2026-11-19

First tagged release.

### Added
- **A node that runs no model itself.** It connects the inference engines you already run (llama-server, Ollama, MLX, vLLM, LM Studio, radiance) and joins a peer-to-peer network over iroh QUIC.
- **Discovery:** remembered peers, peer exchange, Nostr relays and the BitTorrent Mainline DHT.
- **Models identified by their exact weights** (fingerprints), with listings that gather the copies of one model.
- **OpenAI-compatible and Anthropic-compatible APIs on localhost:** chat, completions, embeddings and messages, with streaming, tools, images and reasoning. Requests are routed to local engines or peers, with OpenRouter-style routing.
- **Credit accounting:**
  - signed, countersigned receipts and receipt gossip
  - standing and a leaderboard
  - demand-based pricing
  - spot checks against impostor providers
- **Private groups.**
- **Sharing:** models are private by default and gated by license; there is a content check for strangers' requests.
- **Access and payments:** API keys for a separate keyed listener, and optional x402 USDC payments on Base.
- **Clusters:** llama.cpp RPC clusters across your own paired machines.
- **Desktop app** (Electron) with a tray.
- **Server installer** (`scripts/install.sh`) and a Docker image.

[Unreleased]: https://github.com/bradAGI/uswarm/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/bradAGI/uswarm/releases/tag/v0.1.0
