# Reference

Where each fact about µSwarm is written down, the environment variables and ports no other page
collects, and how each part of µSwarm is versioned.

## Reference pages

| Subject | Page | Source of truth |
|---|---|---|
| The `uswarm` commands, their options, output and exit codes | [Command line](05-cli.md) | `src/server/cli/` |
| Every setting, its option and its default; the files in the data directory | [Settings](16-settings.md) | `src/server/config/settings-store.ts` |
| Every HTTP route, in prose | [API](06-api.md) | `src/server/http/routes/` (one file per tag) and `src/server/http/health-routes.ts`; guards in `src/server/http/http-server.ts` |
| Every HTTP route, field and status, machine-readable | [`openapi.yaml`](openapi.yaml) (`npm run docs:api` builds a browsable page) | the same; `tests/server/http/api-contract.test.ts` checks the node against it |
| The messages nodes exchange, and their framing | [Peer protocol](17-protocol.md) | `src/shared/protocol/protocol.ts` |
| Running a node on a server, the installer | [Server](12-server.md), [Operators](13-operators.md) | `scripts/install.sh` |
| Logs, request ids, health checks | [Server](12-server.md#logs) | `src/server/core/logger.ts`, `src/server/core/request-id.ts`, `src/server/http/health-routes.ts` |
| How the code is laid out, how to work on it, and the variables only tests read | [Development](20-development.md), [`AGENTS.md`](../AGENTS.md) | the repository |
| The patterns the code follows, the plan, and every file's place | [Architecture](21-architecture.md) | `src/` |
| Building apps, tools and programs on a node | [Build on µSwarm](07-build-on-uswarm.md) | the API and `src/server/app.ts` |
| How versions change | [Versioning](#versioning) | `package.json`, `docs/openapi.yaml`, `src/shared/protocol/protocol.ts`, `src/shared/economy/receipts.ts` |

## Environment variables

Options are command-line flags or settings ([Settings](16-settings.md)). The environment carries
only what must not appear on a command line, or what other programs set.

| Variable | Read by | Meaning |
|---|---|---|
| `USWARM_ENGINE_KEYS` | `uswarm start` | Bearer keys of the engines that need one: `"<engine url>=<key> ..."`, pairs separated by spaces. Each must name one of the engines. The node removes it from its environment before it starts any other program. |
| `USWARM_HF_TOKEN` | `uswarm start` | A Hugging Face access token for gated repositories, saved as the `hf_token` setting and sent to huggingface.co only. Set but empty, the saved one stands. The node removes it from its environment before it starts any other program. |
| `USWARM_CONTROL_TOKEN` | `uswarm status`, `models`, `config`, `keys`, `chat`, `doctor` | The control token of a node on another machine, sent as a bearer token. |
| `USWARM_REQUIRE_CONTROL_TOKEN` | `uswarm start` / desktop app | `1` requires the control token even for direct loopback requests on `127.0.0.1` (useful on shared/multi-user hosts). Proxied loopback requests carrying `X-Forwarded-For`, `Forwarded`, or `Via` always require the control token. |
| `USWARM_PORT` | the desktop app; the installer's launcher | The port of the page and the API. The desktop app's default is 47600, and `0` picks a free ephemeral port (note: `0` changes the browser origin on each launch, so `localStorage` chats are not carried across restarts — meant for tests). In the installer's options file it becomes `--port`. |
| `USWARM_IN_BACKGROUND` | the desktop app | `1` opens the window behind other windows without taking focus, and keeps the app out of the macOS Dock. Used by scripted launches and the tests. |
| `USWARM_RELEASE_PUBLIC_KEY_PEM` | the desktop app, on macOS | An Ed25519 public key (PEM). When set, an update is installed only if `latest-mac.yml.sig` is a valid signature of the release manifest. Releases do not publish that signature yet. |
| `HF_HUB_CACHE`, `HF_HOME`, `XDG_CACHE_HOME` | the node | Where Hugging Face's cache of model snapshots is looked for, in that order of precedence. The default is `~/.cache/huggingface/hub`. |
| `VIRTUAL_ENV`, `CONDA_PREFIX` | the GPU Pool | Python environments it checks, with the system's `python3`, for a PyTorch or MLX install to reuse before it downloads a runtime of its own. `pipeline_python` names one outright. |
| `CUDA_VISIBLE_DEVICES` | the GPU Pool | The GPUs workers may use; a worker pinned to one GPU gets a narrowed copy. |
| `USWARM_TORCH_KV_BITS`, `USWARM_MLX_KV_BITS` | GPU Pool workers | `8` stores a PyTorch worker's KV cache in 8 bits; `4` or `8` does so for an MLX worker. Off by default. |
| `XDG_CONFIG_HOME` | the installer | Where a per-user install keeps its options file and systemd unit. The default is `~/.config`. |
| `NO_COLOR`, `TERM` | the command line | A non-empty `NO_COLOR`, or `TERM=dumb`, turns colour off. |

The installer's options file (`/etc/uswarm/uswarm.env`, or `${XDG_CONFIG_HOME:-~/.config}/uswarm/uswarm.env`
for a per-user install) sets `USWARM_ENGINES`, `USWARM_SHARE`, `USWARM_NICKNAME`, `USWARM_LEND_GPU`,
`USWARM_PORT`, `USWARM_NOSTR_RELAYS`, `USWARM_IROH_RELAYS` and `USWARM_ENGINE_KEYS`. The launcher turns
each into the matching option ([Server](12-server.md)).

Every variable of µSwarm is named `USWARM_<NAME>`. For one release, a variable still spelled with the
earlier name's prefix is read where its `USWARM_` spelling is not set, with one warning per variable
(`envOf` in `src/server/config/env.ts`, and the installer's launcher for its options file); the
`USWARM_` spelling always wins. Rename such variables: the old spelling stops working in the next
release ([CHANGELOG](../CHANGELOG.md)).

GPU Pool workers get only an allowlist of the node's environment: the Hugging Face cache and download
variables, the library paths, and the CUDA, ROCm, NCCL and `USWARM_` variables (`sanitizedWorkerEnv`
in `src/server/pipeline/cluster/stage-worker.ts`). The node sets some for them itself, which are not
for anyone to set: `USWARM_IPC_TOKEN`, `USWARM_TLS_CERT_PEM`, `USWARM_TLS_KEY_PEM`,
`USWARM_MAX_VRAM_MB` and `USWARM_MLX_TP_BACKEND`.

## Ports

| Port | Protocol | What listens | Reached from |
|---|---|---|---|
| 8000 (`--port`) | HTTP | The CLI node's page and API | This machine only, by default (`--host 127.0.0.1`) |
| 47600 (`USWARM_PORT`) | HTTP | The desktop app's page and API | This machine only |
| `api_listen`, e.g. 8090 | HTTP | The keyed listener, when set | Wherever the owner points it; put TLS in front of it |
| Derived from the node's identity | UDP | iroh QUIC to peers: one port on both IPv4 and IPv6, IPv4 alone where there is no IPv6, a random port if the derived one is taken | Peers; the log names the port at start |
| Derived from the node's identity, separate from iroh's | UDP | The BitTorrent DHT, for peer discovery | Anyone on the DHT |
| Random | HTTP | The managed `llama-server` | This machine only (`127.0.0.1`) |
| Random | TCP | A cluster helper's `rpc-server` | This machine only |
| Random | TCP | A cluster helper's tunnel to its `rpc-server` | `cluster_interface`; a connection must answer an HMAC challenge first |
| Random | TCP | A GPU Pool worker's direct tensor lane | Every interface; TLS with a pinned server certificate, and a token for the client |

The node reaches out to the Nostr relays (`wss://`), the iroh relays (`https://`) and the DHT
bootstrap nodes in its settings. [The network](08-network.md) explains each, and an empty list turns
that way off.

## Versioning

Each part of µSwarm that others depend on has its own version and its own rule for change.

| Part | Version now | Where it is set |
|---|---|---|
| The app and the node | 0.1.0 | `version` in `package.json` |
| The HTTP API and the typed client | 0.1.0 | `info.version` in `docs/openapi.yaml`, copied into `src/shared/protocol/api-client.ts` |
| The peer protocol | `uswarm_v1` | `EXTENSION_NAME` in `src/shared/protocol/protocol.ts` |
| Receipts | 4, signed as `uswarm-receipt-v1` | `RECEIPT_VERSION` and the signing context in `src/shared/economy/receipts.ts` |
| The credit ledger | unit `microdollar` | `LEDGER_UNIT` in `src/server/economy/ledger.ts` |

### The app

The app follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Changes go under
**Unreleased** in [`CHANGELOG.md`](../CHANGELOG.md) as they are made; a release moves them under its
version and date. A release is the tag `v<version>`: the release workflow refuses a tag that does
not match `package.json` ([Development](20-development.md#releases-and-installers)). The node
reports its version as `version` in the state, as `uswarm_info{version}` on `/metrics`, and in
`uswarm version`.

### The HTTP API

The API has no version of its own in its paths: `/v1` is the path OpenAI's and Anthropic's APIs use.
Its version is the app's, and a change that breaks a client needs a new major version.

| Change | Breaking? |
|---|---|
| A new route, a new optional request field, a new field in an answer, a new error `code`, a new typed event on `/api/events` | No. Clients must ignore what they do not know |
| Removing or renaming a route, an `operationId`, a field or an error `code` | Yes |
| Changing a field's type, unit or meaning, a status, or the error shape of a route | Yes |
| Making an optional request field required, or refusing what was taken | Yes |
| Changing a message (`detail`, `error.message`) | No. Act on `code`, which never changes once given out (`src/server/core/error-codes.ts`) |

On `/v1/*` the node keeps OpenAI's and Anthropic's own shapes, and ignores fields it does not read.
Clients read the `uswarm` object in their answers, so its fields keep their names. On
`/api/*`, `PUT /api/settings` refuses a setting it does not know, so a client written for a newer
node can be refused by an older one.

Before something is removed, it is deprecated for at least one release: `deprecated: true` on it in
`openapi.yaml`, with what to use instead in its description, and a line under **Deprecated** in the
changelog. It keeps working until a major release removes it.

### The typed client and the exported API

`src/shared/protocol/api-client.ts` is generated from the spec by `npm run api:client` and committed
with it, so it follows the spec's version and changes only when the spec does
(`tests/packaging/api-client.test.ts`). Its methods are named by `operationId`, which is why renaming
one is breaking. What `src/server/app.ts` and `src/shared/` export (`startApp`, `StartedApp`,
`NodeShell`, `NodeFacade`) follows the app's version under the same rules; an old name is kept and
marked `@deprecated` for a release before it goes, as the old name of `StartedApp.facade` was before
this release removed it.

### The peer protocol

Nodes connect over iroh on the ALPN `uswarm_v1`. Nodes on different protocol names do not connect
at all. Within one name, a new field or message is added beside the old ones: a receiver keeps only
the messages and fields its normalizers know (`MESSAGES` in `protocol.ts`) and drops the rest, so an
older peer ignores what it does not know ([The peer protocol](17-protocol.md)). A change an older
peer would misread, such as a field whose meaning or unit changes, needs a new protocol name.

A receipt's body and its signature go together: `RECEIPT_VERSION` and the signing context change
with the body or its unit. A node drops receipts of an earlier version when it opens
`receipts.jsonl`, with one logged line, because their signatures cannot be checked against the new
body.

None of these strings changes within a protocol name: the protocol name, the signing contexts,
the `type` and fields of a peer message, the key-derivation labels (`'uswarm iroh key'`), and the
refusal texts peers match word for word. They change only all together, with a new protocol name,
as they did when `uswarm_v1` replaced the old name's protocol: nodes of the two names do not
connect, every identity derives new network keys and ports, and receipts and group rosters signed
under the old labels no longer count ([The peer protocol](17-protocol.md#compatibility)).

### Files in the data directory

The data directory's path is `~/.uswarm` (`/var/lib/uswarm` for a machine-wide service). It holds the
identity and the credit ledger, so a change of its path moves the old directory once, by one rename,
when the new path holds nothing yet: the node does it for its default path
(`src/server/config/data-dir.ts`), the desktop app for its data folder
(`src/desktop/lifecycle/process-setup.ts`) and the installer for its install (`move_data` in
`scripts/install.sh`).

| File | When its format changes |
|---|---|
| `ledger.json` | It names its unit. A ledger with no unit holds credit of an earlier size: it is dropped and rewritten, with one logged line. A ledger of a unit this version does not know stops the node. The unit stays `microdollar` only so that existing ledgers load |
| `receipts.jsonl` | Each line names its version (`v`). Lines of an earlier version are dropped and the file rewritten; any other line that is not a receipt stops the node |
| `peers.json` | An entry may carry fields an earlier version did not write (`nickname`, since this release); an entry that does not hold up, or was last met over 30 days ago, is dropped when the file is opened |
| `settings.json` | A setting whose unit changes gets a new name. The old one is dropped when the file is opened, never converted. A setting this version does not have is dropped with one logged line; a known setting with a bad value stops the node |

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [The peer protocol](17-protocol.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [Frequently Asked Questions](19-faq.md) →
