# Reference

Where each fact about µSwarm is written down, the environment variables and ports that no
other page collects, and how each part of µSwarm is versioned. Words used here are defined in the [glossary](02-glossary.md).

## Reference pages

| Subject | Page | Source of truth |
|---|---|---|
| The `uswarm` commands, their options, output and exit codes | [Command line](05-cli.md) | `src/server/cli/` |
| Every setting, its option and its default | [Settings](17-settings.md) | `src/server/config/settings-store.ts` |
| Every HTTP route, in prose | [API](06-api.md) | `src/server/http/routes/` (one file per tag), guards in `src/server/http/http-server.ts` |
| Every HTTP route, field and status, machine-readable | [`openapi.yaml`](openapi.yaml) (`npm run docs:api` builds a browsable page) | the same; `tests/server/http/api-contract.test.ts` checks the node against it |
| The messages nodes exchange, and their framing | [Peer protocol](18-protocol.md) | `src/shared/protocol/protocol.ts` |
| Running a node on a server, the installer | [Server](13-server.md), [Operators](14-operators.md) | `scripts/install.sh` |
| Logs, request ids, health checks | [Server](13-server.md#logs) | `src/server/core/logger.ts`, `src/server/core/request-id.ts`, `src/server/http/health-routes.ts` |
| How the code is laid out, and how to work on it | [Development](21-development.md), [`AGENTS.md`](../AGENTS.md) | the repository |
| The patterns the code follows, the plan, and every file's place | [Architecture](22-architecture.md) | `src/` |
| Building apps, tools and programs on a node | [Build on µSwarm](07-build-on-uswarm.md) | the API and `src/server/app.ts` |
| How versions change | [Versioning](#versioning) | `package.json`, `docs/openapi.yaml`, `src/shared/protocol/protocol.ts`, `src/shared/economy/receipts.ts` |
| The words used everywhere | [Glossary](02-glossary.md) | |

## Environment variables

Options are given as command-line flags or settings ([Settings](17-settings.md)). The environment
carries only what must not appear on a command line, or what other programs set.

| Variable | Read by | Meaning |
|---|---|---|
| `SIDECAR_ENGINE_KEYS` | `uswarm start` | Bearer keys of the engines that need one: `"<engine url>=<key> ..."`, pairs separated by spaces. Each must name one of the engines. The node removes it from its environment before it starts any other program. |
| `USWARM_CONTROL_TOKEN` | `uswarm status`, `models`, `config`, `keys`, `chat`, `doctor` | The control token of a node on another machine, sent as a bearer token. |
| `SIDECAR_PORT` | the desktop app; the installer's launcher | The port of the page and the API. The desktop app's default is 47600, and 0 picks a free port. In the installer's options file it becomes `--port`. |
| `SIDECAR_IN_BACKGROUND` | the desktop app | `1` opens the window behind other windows without taking focus, and keeps the app out of the macOS Dock. Used by scripted launches and the tests. |
| `USWARM_RELEASE_PUBLIC_KEY_PEM` | the desktop app, on macOS | An Ed25519 public key (PEM). When set, an update is installed only if `latest-mac.yml.sig` is a valid signature of the release manifest. Releases do not publish that signature yet. |
| `HF_HUB_CACHE`, `HF_HOME`, `XDG_CACHE_HOME` | the node | Where Hugging Face's cache of model snapshots is looked for, in that order of precedence. The default is `~/.cache/huggingface/hub`. |
| `VIRTUAL_ENV`, `CONDA_PREFIX` | the GPU Pool | Python environments it checks, with the system's `python3`, for a PyTorch or MLX install to reuse before it downloads a runtime of its own. `pipeline_python` names one outright. |
| `NO_COLOR`, `TERM` | the command line | A non-empty `NO_COLOR`, or `TERM=dumb`, turns colour off. |

The installer's options file (`/etc/uswarm/uswarm.env`, or `~/.config/uswarm/uswarm.env`)
sets `SIDECAR_ENGINES`, `SIDECAR_SHARE`, `SIDECAR_NICKNAME`, `SIDECAR_PORT`,
`SIDECAR_NOSTR_RELAYS`, `SIDECAR_IROH_RELAYS` and `SIDECAR_ENGINE_KEYS`. The launcher turns each
of these into the matching option ([Server](13-server.md)). It also takes each of them spelled
`USWARM_` (`USWARM_ENGINES`, `USWARM_PORT`, ...), from the file or its environment; where both
spellings are set, the `USWARM_` one wins. The node itself reads only the `SIDECAR_` names.

GPU Pool workers get only an allowlist of the node's environment: the Hugging Face cache and
download variables, the library paths, and the CUDA, ROCm and NCCL variables
(`sanitizedWorkerEnv` in `src/server/pipeline/cluster/stage-worker.ts`). The node also sets
variables of its own for them, such as `SIDECAR_IPC_TOKEN` and `SIDECAR_TLS_CERT_PEM`. Those
are not for anyone to set.

## Ports

| Port | Protocol | What listens | Reached from |
|---|---|---|---|
| 8000 (`--port`) | HTTP | The CLI node's page and API | This machine only, by default (`--host 127.0.0.1`) |
| 47600 (`SIDECAR_PORT`) | HTTP | The desktop app's page and API | This machine only |
| `api_listen`, e.g. 8090 | HTTP | The keyed listener, when set | Wherever the owner points it; put TLS in front of it |
| Derived from the node's identity | UDP | iroh QUIC to peers (one port per address family), and the BitTorrent DHT | Peers; the log names the ports at start |

## Versioning

Each part of µSwarm that others depend on has its own version and its own rule for change.

| Part | Version now | Where it is set |
|---|---|---|
| The app and the node | 3.2.0 | `version` in `package.json` |
| The HTTP API and the typed client | 3.2.0 | `info.version` in `docs/openapi.yaml`, copied into `src/shared/protocol/api-client.ts` |
| The peer protocol | `sidecar_v9` | `EXTENSION_NAME` in `src/shared/protocol/protocol.ts` |
| Receipts | 3, signed as `sidecar-receipt-v3` | `RECEIPT_VERSION` and the signing context in `src/shared/economy/receipts.ts` |
| The credit ledger | unit `microdollar` | `LEDGER_UNIT` in `src/server/economy/ledger.ts` |
| The payment disclosure | `2026-12-14.1` | `PAYMENT_DISCLOSURE` in `src/server/payments/payment-disclosure.ts` |

### The app

The app follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Changes go under
**Unreleased** in [`CHANGELOG.md`](../CHANGELOG.md) as they are made; a release moves them under its
version and date. A release is the tag `v<version>`: the release workflow refuses a tag that does
not match `package.json` ([Development](21-development.md#releases-and-installers)). The node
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
The `sidecar` object in their answers crosses the wire under that name and is never renamed. On
`/api/*`, `PUT /api/settings` refuses a setting it does not know, so a client written for a newer
node can be refused by an older one.

Before something is removed, it is deprecated for at least one release: `deprecated: true` on it in
`openapi.yaml`, with what to use instead in its description, and a line under **Deprecated** in the
changelog. It keeps working until a major release removes it. `POST /api/pirateface/sync` and
`/api/pirateface/download` (now `/api/bt-index/*`) are deprecated this way.

### The typed client and the exported API

`src/shared/protocol/api-client.ts` is generated from the spec by `npm run api:client` and committed
with it, so it follows the spec's version and changes only when the spec does
(`tests/packaging/api-client.test.ts`). Its methods are named by `operationId`, which is why renaming
one is breaking. What `src/server/app.ts` and `src/shared/` export (`startApp`, `StartedApp`,
`NodeShell`, `NodeFacade`) follows the app's version under the same rules; an old name is kept and
marked `@deprecated` before it goes, as `StartedApp.sidecar` is for `facade`.

### The peer protocol

Nodes connect over iroh on the ALPN `sidecar_v9`. Nodes on different protocol names do not connect
at all. Within one name, a new field or message is added beside the old ones: a receiver keeps only
the messages and fields its normalizers know (`MESSAGES` in `protocol.ts`) and drops the rest, so an
older peer ignores what it does not know ([The peer protocol](18-protocol.md)). A change an older
peer would misread, such as a field whose meaning or unit changes, needs a new protocol name.

A receipt's body and its signature go together: `RECEIPT_VERSION` and the signing context change
with the body or its unit. A node drops receipts of an earlier version when it opens
`receipts.jsonl`, with one logged line, because their signatures cannot be checked against the new
body.

None of these strings changes as part of a rename: the protocol name, the signing contexts, the
`type` and fields of a peer message, the key-derivation labels (`'sidecar iroh key'`), and the
refusal texts peers match word for word.

### Files in the data directory

The data directory keeps its path (`~/.sidecar`, `/var/lib/sidecar`), because it holds the identity
and the credit ledger.

| File | When its format changes |
|---|---|
| `ledger.json` | It names its unit. A ledger with no unit holds credit of an earlier size: it is dropped and rewritten, with one logged line. A ledger of a unit this version does not know stops the node. The unit stays `microdollar` only so that existing ledgers load |
| `receipts.jsonl` | Each line names its version (`v`). Lines of an earlier version are dropped and the file rewritten; any other line that is not a receipt stops the node |
| `settings.json` | A setting whose unit changes gets a new name. The old one is dropped when the file is opened, never converted. A setting this version does not have is dropped with one logged line; a known setting with a bad value stops the node |
| `payments.jsonl` | An entry that carries `credits` was written in credit of an earlier size. It stays a record and a CSV row, and buys nothing |

### The payment disclosure

The disclosure an owner accepts before either payment switch works has a `version`, a date and a
count. A change to any of its statements changes the version, and an owner who accepted the old text
must accept the new one before payments work again ([Payments](11-payments.md)).

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [The peer protocol](18-protocol.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [Frequently Asked Questions](20-faq.md) →
