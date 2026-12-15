# Reference

Where each fact about µSwarm is written down, and the environment variables and ports that no
other page collects. Words used here are defined in the [glossary](02-glossary.md).

## Reference pages

| Subject | Page | Source of truth |
|---|---|---|
| The `uswarm` commands, their options, output and exit codes | [Command line](05-cli.md) | `src/server/cli/` |
| Every setting, its option and its default | [Settings](16-settings.md) | `src/server/config/settings-store.ts` |
| Every HTTP route, in prose | [API](06-api.md) | `src/server/http/routes/` (one file per tag), guards in `src/server/http/http-server.ts` |
| Every HTTP route, field and status, machine-readable | [`openapi.yaml`](openapi.yaml) (`npm run docs:api` builds a browsable page) | the same; `tests/server/http/api-contract.test.ts` checks the node against it |
| The messages nodes exchange, and their framing | [Peer protocol](17-protocol.md) | `src/shared/protocol/protocol.ts` |
| Running a node on a server, the installer | [Server](12-server.md), [Operators](13-operators.md) | `scripts/install.sh` |
| Logs, request ids, health checks | [Server](12-server.md#logs) | `src/server/core/logger.ts`, `src/server/core/request-id.ts`, `src/server/http/health-routes.ts` |
| How the code is laid out, and how to work on it | [Development](20-development.md), [`AGENTS.md`](../AGENTS.md) | the repository |
| The patterns the code follows, the plan, and every file's place | [Architecture](21-architecture.md) | `src/` |
| The words used everywhere | [Glossary](02-glossary.md) | |

## Environment variables

Options are given as command-line flags or settings ([Settings](16-settings.md)). The environment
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
of these into the matching option ([Server](12-server.md)). It also takes each of them spelled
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

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [The peer protocol](17-protocol.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [Frequently Asked Questions](19-faq.md) →
