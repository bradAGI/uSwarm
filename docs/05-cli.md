# The command line

`uswarm` runs a node, and talks to one that is running. Every command but `start`, `version` and
`help` uses the node's own HTTP API, the one the page and the SDKs use, so anything it shows you
can also get with `curl`.

| Where you are | The command |
|---|---|
| Installed with `scripts/install.sh` | `uswarm <command>` (an install moved from the name `sidecar` keeps `sidecar <command>` working) |
| A copy of the repository | `npm start -- <command>`, or `node src/server/cli.ts <command>` |
| A copy linked with `npm link` | `uswarm <command>` |

| Command | What it does |
|---|---|
| `start` | Run a node: the page, the OpenAI and Anthropic APIs, and its place in the network (the default) |
| `status` | Show what a running node is doing: engines, models, peers, credit |
| `models` | List the models a running node can answer with; share, unshare, pull or delete its own |
| `config` | Read and change a running node's settings, one at a time |
| `keys` | List, create and revoke the API keys of the keyed listener |
| `chat` | Ask one question and print the answer as it arrives |
| `doctor` | Check this machine and a running node, and say what to fix |
| `version` | Print the version of this copy (also `-v`, `--version`) |
| `help` | Show the overview, or a command's options: `uswarm help start` (also `-h`, `--help`) |

With no command, or options alone, `uswarm` starts a node. `uswarm help <command>` lists a
command's options; `uswarm help` with an unknown command prints the overview and exits with 1.

A quick start:

```bash
uswarm start --engine http://localhost:11434/v1   # in one terminal
uswarm status                                     # in another
uswarm models
uswarm chat "hello"
```

## Common options

Every command that talks to a node takes these:

| Option | Meaning |
|---|---|
| `--url <url>` | The node to ask. Default `http://127.0.0.1:8000`; the desktop app's is `http://127.0.0.1:47600`. The installer's command passes its own port |
| `--json` | Print JSON instead of a summary, for scripts |
| `-h`, `--help` | Show the command's options |
| `USWARM_CONTROL_TOKEN` | The control token of a node on another machine ([Authentication](06-api.md#authentication)). Give it in the environment, never on the command line, which every user of the machine can read |

## start

`uswarm start [options]`

Options given here are saved as settings, so the next start needs none of them. Every switch has a
`--no-` form that turns it off again (`--no-share-new-models`, `--no-peer-images`). Defaults and
details are in [Settings](17-settings.md).

| Option | Setting |
|---|---|
| `--engine <url>` (repeat) | `engines` |
| `--share <model>` (repeat) | `shared_models` |
| `--share-new-models` | `share_new_models` |
| `--moderation-model <model>` | `moderation_model` |
| `--peer-images` | `peer_images` |
| `--no-license-lookup` | `license_lookup` |
| `--nickname <name>` | `nickname` |
| `--max-tokens <n>`, `--max-concurrent <n>` | `max_tokens`, `max_concurrent` |
| `--spot-check-every <n>` | `spot_check_every` |
| `--newcomer-credit <n>`, `--receipt-credit-cap <n>`, `--newcomer-credit-budget <n>` | `newcomer_credit`, `receipt_credit_cap`, `newcomer_credit_budget` |
| `--price-floor <x>`, `--price-ceiling <x>`, `--max-price <x>` | `price_floor`, `price_ceiling`, `max_price` |
| `--price-cap-per-million <n>` | `price_cap_per_million` |
| `--payment-facilitator <url>` | `payment_facilitator` |
| `--payment-max-per-payment <amount>`, `--payment-max-per-day <amount>` | `payment_max_per_payment`, `payment_max_per_day` |
| `--no-public-network` | `public_network` |
| `--nostr-relays <a,b>`, `--dht-bootstrap <a,b>`, `--iroh-relays <a,b>` | `nostr_relays`, `dht_bootstrap`, `iroh_relays` (`""` for none) |
| `--api-listen <host:port>` | `api_listen` |

Credit options take credits (`0.2`, `2k`), kept as base units, 10,000 to a credit. Payment limits
take the payment token (`0.10`).

These five are not settings; give them at each start:

| Option | Meaning |
|---|---|
| `--port <n>` | Port for the page and API (default 8000; `0` picks a free one) |
| `--host <address>` | Interface to listen on (default `127.0.0.1`). Beyond loopback, other machines need the control token the node prints at start |
| `--data-dir <dir>` | Where the identity, settings, ledger, receipts and wallet are kept (default `~/.sidecar`) |
| `--log-level <level>` | `error`, `warn`, `info` (default) or `debug`, which adds a line per HTTP request with its `request_id` |
| `--log-format <format>` | `text` (default), or `json`: one object per line with `time`, `level`, `scope`, `msg`, and `request_id` and `err` where they apply |

An engine's key is never an option: give it in `SIDECAR_ENGINE_KEYS`
([Keys](04-engines.md#keys)). The node removes it from the environment before starting anything.

**Output.** On a terminal, `start` prints a banner and a summary: the page, the OpenAI and Anthropic
base URLs, the peer id, the data directory and the engines. When stdout is a program, its first
line is one JSON object, so the program can find the node, and its second is
`µSwarm is running. Open <url>`:

```json
{"event":"ready","peer_id":"5d646ee8cbe1f3ba1f808cb24ef9c4e3","url":"http://localhost:8000"}
```

Log lines go to stderr, each with its level first (`warn [p2p] could not reach ...`).

**Stopping.** Ctrl-C or SIGTERM leaves the network, saves what the node remembers and stops any
Ollama it started. Pressed during start, it stops the node once it has started; pressed twice, at
once (exit code 130).

## status

`uswarm status [--url <url>] [--json]`

```text
µSwarm at http://127.0.0.1:8000
  Node      my-server  5d646ee8cbe1f3ba1f808cb24ef9c4e3
  Version   3.2.0
  Sharing   active
  Engines   1 answering
            http://localhost:11434/v1  2 models
  Models    2 here (1 shared), 14 from peers
  Peers     6 connected
  Credit    served 1.2, used 0.3
  GPU Pool  stopped
```

An engine that does not answer is listed with its error. `--json` prints the whole state
(`GET /api/state`).

## models

`uswarm models [--url <url>] [--json]`, and `uswarm models share | unshare | pull | delete`

```text
MODEL          FROM          CAN DO
qwen2.5:0.5b   this machine  chat, completions, tools
Qwen3-32B      peers         chat, tools
```

The names are what a client puts in `model`. `CAN DO` is what the node found by asking the engine
once; "not asked yet" is a model of yours it has not asked, which happens once you share it.
`--json` prints `GET /v1/models` as it is.

| Command | What it does | Through |
|---|---|---|
| `models share <name>` | Offers a model of this node's engines to peers, named as its engine reports it (`engines[].models[].name` in `uswarm status --json`). It reaches peers once its license and what it can do allow; the command says when it does not yet | `shared_models`, with `PUT /api/settings` |
| `models unshare <name>` | Stops offering it | the same |
| `models pull <org/repo> [--file <name>] [--revision <rev>]` | Downloads a Hugging Face repository into the models folder, from peers first, then over BitTorrent or from Hugging Face, and follows the download to its end. `--file` picks one file of a repository of several GGUF quantizations; `--revision` is `main` (the default) or a full commit id | `POST /api/models/pull-hf`, then `GET /api/state` every second |
| `models delete <model_id> [--yes]` | Deletes a downloaded model's files for good | `POST /api/models/delete` |

```text
$ uswarm models pull Qwen/Qwen3-0.6B
Pulling Qwen/Qwen3-0.6B from Hugging Face…
Qwen3-0.6B  completed  100%  1.5 GB of 1.5 GB
Done: /home/me/.sidecar/models/Qwen3-0.6B
```

On a terminal the progress is one line, redrawn; elsewhere a line per change (with `--json`, the
download's own JSON). A download that fails or is canceled exits with 1. `delete` asks `[y/N]` on a
terminal; elsewhere it deletes nothing without `--yes` (`-y`).

## config

`uswarm config list | get <key> | set <key> <value> [--url <url>] [--json]`

Reads and changes the node's settings one at a time, as the page does. Values are as the node keeps
them, so credit is in whole base units ([Settings](17-settings.md)).

```text
$ uswarm config get nickname
kim
$ uswarm config set max_concurrent 8
max_concurrent = 8
$ uswarm config set engines '["http://localhost:11434/v1"]'
engines = ["http://localhost:11434/v1"]
$ uswarm config set nickname 1234567890123456789012345
The node refused the change (HTTP 400):
  nickname  Must be 24 characters or less
```

- `list` prints each setting and its value as JSON text; `--json` prints them as one object.
- `get` prints text as it is (so `$(uswarm config get nickname)` is the name) and anything else as
  JSON.
- `set` reads the value as JSON when it is JSON (`5`, `true`, `["a","b"]`), and as text otherwise;
  `'"123"'` is the text 123. A refused change saves nothing and names each setting at fault.
- Secrets never appear: `engine_keys` shows `(set)` for engines that have a key, and
  `payment_rpc_url` is masked. Both are set only from stdin:
  `uswarm config set payment_rpc_url - < rpc-url.txt`.

## keys

`uswarm keys list | create <name> [limits] | revoke <id> [--url <url>] [--json]`

The API keys of the keyed listener, which serves the inference routes to whoever holds a key, on the
address `api_listen` names ([API keys](06-api.md#api-keys)).

```text
$ uswarm keys list
ID                                    NAME   KEY              STATE    LIMITS                            TODAY
0b9e7a52-3c1d-4f61-9a0e-5d2f8c7b6a41  alice  sk-uswarm-0123…  active   20 rpm, 200,000 tokens a day      3 requests, 150 tokens
```

`keys create <name>` prints the new key alone on stdout, this once; the node keeps only its hash, so
`KEY=$(uswarm keys create alice)` is how a script holds it. Its limits, each optional:

| Option | Limit |
|---|---|
| `--models <a,b>` | The only models a request may name, written exactly |
| `--rpm <n>` | Requests per minute |
| `--tokens-per-day <n>` | Tokens read and written per UTC day (`200000` or `200k`) |
| `--max-price-per-million <credits>` | Most credits per million tokens a peer may ask for this key (`200`, `0.5`, `1.5k`) |

`keys revoke <id>` revokes a key at once and for good.

## doctor

`uswarm doctor [--url <url>] [--json]`

Prints one line per check, `ok`, `warn` or `fail`, with advice under each that is not ok:

| Check | Fails or warns when |
|---|---|
| Node.js | fails below 22.18 |
| Control token | fails when `--url` is another machine and `USWARM_CONTROL_TOKEN` is not set |
| Port | fails when nothing accepts a connection at the URL; the checks below are then left out |
| Node | fails when what answers is not a node's API, or refuses it |
| Engines | warns with none, or with some failing; fails when none answers |
| Discovery | warns when `nostr_relays`, `dht_bootstrap` and `iroh_relays` are all empty while `public_network` is on |
| Privacy | never: says whether `privacy_relay_only` is on |
| Version | warns when the node runs another version than this command |

It asks only the node at `--url`, never a public server. `--json` prints `{ ok, checks }`, each
check `{ name, status, detail, advice }`.

## chat

`uswarm chat [--model <name>] [--system <text>] [--max-tokens <n>] [--url <url>] <question...>`

The answer goes to stdout as it arrives, and one line about who answered (this machine, or which
peer, at what cost and speed) to stderr, so `uswarm chat "..." > answer.txt` keeps only the answer.
With no question, or `-`, the question is read from stdin:
`git diff | uswarm chat --system "Review this diff"`. Without `--model`, a model on this machine
answers. `chat` has no JSON output.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Done |
| 1 | Anything else: an option that could not be read, a node that could not be reached or refused, a failed `models pull`, an unconfirmed `models delete`, a failed `doctor` check, an unknown command |
| 130 | `start` stopped by a second Ctrl-C |

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [Engines and model formats](04-engines.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [Local API (OpenAI and Anthropic)](06-api.md) →
