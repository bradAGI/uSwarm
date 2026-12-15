# The command line

`uswarm` runs a node, and talks to one that is running. Every command but `start` uses the node's
own HTTP API, the one the page and the SDKs use, so anything it shows you can also get with `curl`.

| Where you are | The command |
|---|---|
| Installed with `scripts/install.sh` | `uswarm <command>` (an install moved from the name `sidecar` keeps `sidecar <command>` working too) |
| A copy of the repository | `npm start -- <command>`, or `node src/server/cli.ts <command>` |
| A copy linked with `npm link` | `uswarm <command>` |

```text
$ uswarm help
         ____
 _   _  / ___|  __      __   __ _   _ __   _ __ ___
| | | | \___ \  \ \ /\ / /  / _` | | '__| | '_ ` _ \
| |_| |  ___) |  \ V  V /  | (_| | | |    | | | | | |
| ._,_| |____/    \_/\_/    \__,_| |_|    |_| |_| |_|
|_|

µSwarm · peer-to-peer open-weight AI, with OpenAI and Anthropic APIs on your machine  v3.2.0

Usage: uswarm <command> [options]

Commands
  start    Run a node: the page, the OpenAI and Anthropic APIs, and its place in the swarm (the default)
  status   Show what a running node is doing: engines, models, peers, credit
  models   List the models a running node can answer with; share, unshare, pull or delete its own
  config   Read and change a running node's settings, one at a time
  keys     List, create and revoke the API keys of a running node's keyed listener
  chat     Ask a running node one question and print its answer as it arrives
  doctor   Check this machine and a running node, and say what to fix
  version  Print the version of this copy
  help     Show this help, or a command's: uswarm help start
```

## The flow

1. **`uswarm start --engine http://localhost:11434/v1`** runs a node with an engine behind it. On a
   terminal it prints the banner and where everything is: the page, the OpenAI base URL (`/v1`),
   the Anthropic base URL, the peer id and the data directory. Options given here are saved as
   settings, so the next `uswarm start` needs none of them.
2. **`uswarm status`** shows that the engine answers and what it has.
3. **`uswarm models`** lists the names a client can put in `model`: your engines' and your peers'.
4. **`uswarm chat "hello"`** asks one of them, streams the answer, and says who answered (this
   machine, or which peer, at what cost and speed).
5. Any OpenAI or Anthropic client can now use the same node ([API](06-api.md)); `uswarm status` shows
   the credit that use earns and spends.

When something does not work, **`uswarm doctor`** checks the machine and the node and says what to
fix.

## start

`uswarm start [options]`, or `uswarm [options]`: with no command, or options alone, uswarm starts a
node, as it did before it had commands. `uswarm help start` lists every option, grouped as engines
and sharing, serving peers, credit and prices, payments, network, this node's server, and logging.
Every option but those of the server and of logging is also a setting ([Settings](17-settings.md)),
and every switch has a `--no-` form that turns it off again (`--no-peer-images`, `--license-lookup`).

On a terminal, start prints the banner and a summary. When its output goes to a program instead,
its first line is one JSON object, so the program can find the node:

```json
{"event":"ready","peer_id":"5d646ee8cbe1f3ba1f808cb24ef9c4e3","url":"http://localhost:8000"}
```

Log lines go to stderr, each with its level first (`warn [p2p] could not reach ...`).
`--log-level error|warn|info|debug` keeps the lines at that level and above (default `info`;
`debug` adds a line per HTTP request with its `request_id`), and `--log-format json` writes each as
one JSON object (`time`, `level`, `scope`, `msg`, `request_id` where a request is concerned, `err`
for an error) for a log collector. Neither is a setting: give them at each start. Ctrl-C (or SIGTERM) leaves the swarm, saves what the node remembers and
stops any Ollama it started; pressed during start, it stops the node once it has started, and
pressed twice, at once. An engine's key is never an option: give it in the environment,
`SIDECAR_ENGINE_KEYS="<engine url>=<key> ..."`, which the node removes before it starts anything.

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
(`GET /api/state`) instead.

## models

`uswarm models [--url <url>] [--json]`, and `uswarm models share | unshare | pull | delete`

```text
MODEL           FROM          CAN DO
qwen2.5:0.5b    this machine  chat, completions, tools
hf:Qwen/Qwen3-32B  peers      chat, tools
```

`CAN DO` is what the node found by asking the engine once; "not asked yet" is a model of yours it
has not asked, which happens once you share it. `--json` prints `GET /v1/models` as it is.

### Changing this node's models

| Command | What it does | Through |
|---|---|---|
| `uswarm models share <name>` | Offers a model of this node's engines to peers, named as its engine reports it (`engines[].models[].name` in `uswarm status --json`). It reaches peers once its license and what it can do allow; the command says so when it does not yet | `shared_models`, with `PUT /api/settings` |
| `uswarm models unshare <name>` | Stops offering it | the same |
| `uswarm models pull <org/repo> [--file <name>] [--revision <rev>]` | Downloads a Hugging Face repository into the models folder, from peers first, then follows the download until it finishes or fails. `--file` names one file, needed for a repository of several GGUF quantizations; `--revision` is `main` (the default) or a full commit id | `POST /api/models/pull-hf`, then `GET /api/state` (`downloads`) every second |
| `uswarm models delete <model_id> [--yes]` | Deletes a downloaded model's files for good | `POST /api/models/delete` with `model_id` |

```text
$ uswarm models pull Qwen/Qwen3-0.6B
Pulling Qwen/Qwen3-0.6B from Hugging Face…
Qwen3-0.6B  completed  100%  1.5 GB of 1.5 GB
Done: /home/me/.sidecar/models/Qwen3-0.6B
```

On a terminal the progress is one line, redrawn as it changes; elsewhere it is a line per change
(with `--json`, each the download's own JSON). A download that fails or is canceled exits with 1.
`delete` asks `[y/N]` on a terminal; when stdin is not a terminal it deletes nothing without
`--yes`.

## config

`uswarm config list | get <key> | set <key> <value> [--url <url>] [--json]`

Reads and changes the node's settings, as the page does, one setting at a time. Every setting is
in [Settings](17-settings.md); values are as the node keeps them, so amounts of credit are whole
base units (10,000 to a credit).

```text
$ uswarm config get nickname
kim
$ uswarm config set max_concurrent 8
max_concurrent = 8
$ uswarm config set engines '["http://localhost:11434/v1"]'
engines = ["http://localhost:11434/v1"]
$ uswarm config set nickname 123
The node refused the change (HTTP 400):
  nickname  Must be 24 characters or less
```

- `list` prints every setting and its value as JSON text; `--json` prints them as one object.
- `get` prints text as it is (so `$(uswarm config get nickname)` is the name) and anything else as
  JSON.
- `set` reads the value as JSON when it is JSON (`5`, `true`, `["a","b"]`, `{"x":1}`), and as text
  otherwise; `'"123"'` is the text 123. The node checks the change as a whole and refuses it with
  each setting at fault, saving nothing.
- Secrets never appear: `engine_keys` lists only the engines that have a key, as `(set)`, and
  `payment_rpc_url` is masked as the page sees it. Both are set only from stdin, never as an
  argument, which every user of the machine can read:
  `uswarm config set payment_rpc_url - < rpc-url.txt`.

## keys

`uswarm keys list | create <name> [limits] | revoke <id> [--url <url>] [--json]`

The API keys of the keyed listener, which serves the OpenAI and Anthropic routes to whoever holds
a key, where `api_listen` says ([API keys](06-api.md#api-keys)).

```text
$ uswarm keys list
ID                                    NAME   KEY              STATE    LIMITS                            TODAY
0b9e7a52-3c1d-4f61-9a0e-5d2f8c7b6a41  alice  sk-uswarm-0123…  active   20 rpm, 200,000 tokens a day      3 requests, 150 tokens
```

`uswarm keys create <name>` makes a key and prints it alone on stdout, this once: the node keeps
only its hash, so `KEY=$(uswarm keys create alice)` is how a script holds it, and the warning goes
to stderr. Its limits, each optional:

| Option | Limit |
|---|---|
| `--models <a,b>` | The only models a request may name, written exactly |
| `--rpm <n>` | Requests let in per minute |
| `--tokens-per-day <n>` | Tokens read and written per UTC day (`200000` or `200k`) |
| `--max-price-per-million <credits>` | Most credits per million tokens a peer may ask for this key (`200`, `0.5`, `1.5k`) |

`uswarm keys revoke <id>` revokes a key at once and for good (`POST /api/keys/revoke`).

## doctor

`uswarm doctor [--url <url>] [--json]`

```text
ok    Node.js        22.18.0
ok    Control token  not needed on this machine
ok    Port           127.0.0.1:8000 accepts connections
ok    Node           kim answers at http://127.0.0.1:8000
warn  Engines        1 of 2 answer; http://localhost:8080/v1 (connection refused)
                     → Start the ones that fail, or take them off: uswarm config set engines '[...]'
ok    Discovery      nostr_relays, dht_bootstrap, iroh_relays
ok    Privacy        direct connections allowed (privacy_relay_only is off)
ok    Version        3.2.0

1 to look at
```

| Check | Fails or warns when |
|---|---|
| Node.js | fails below 22.18 |
| Control token | fails when `--url` is another machine and `USWARM_CONTROL_TOKEN` is not set |
| Port | fails when nothing accepts a connection at the URL's host and port; the checks below are then left out |
| Node | fails when what answers is not a node's API, or refuses it |
| Engines | warns with none (the node can only ask peers) or with some failing; fails when none answers |
| Discovery | warns when `nostr_relays`, `dht_bootstrap` and `iroh_relays` are all empty while `public_network` is on |
| Privacy | never: says whether `privacy_relay_only` is on |
| Version | warns when the node runs another version than this command |

It asks only the node at `--url`, never a public server. `--json` prints `{ ok, checks }`, each
check `{ name, status, detail, advice }`. It exits with 1 when any check fails.

## chat

`uswarm chat [--model <name>] [--system <text>] [--max-tokens <n>] [--url <url>] <question...>`

The answer goes to stdout as it arrives, and one line about who answered to stderr, so
`uswarm chat "..." > answer.txt` keeps only the answer. With no question, or `-`, the question is
read from stdin: `git diff | uswarm chat --system "Review this diff"`. Without `--model`, a model on
this machine answers.

## Talking to a node elsewhere

Every command but `start`, `version` and `help` asks `http://127.0.0.1:8000` unless `--url` names another node; the
desktop app's is `http://127.0.0.1:47600`. The installer's command passes the port of its own
configuration. A node that listens beyond loopback asks other machines for its control token
([Authentication](06-api.md#authentication)); give it in `USWARM_CONTROL_TOKEN`, never on the
command line, which every user of the machine can read.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Done |
| 1 | Anything else: an option or argument that could not be read (the message names it and the help to read), a node that could not be reached, refused or failed (a refused `config set` names each setting at fault), a `models pull` whose download failed, a `models delete` not confirmed, a `doctor` check that failed, or no such command |

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [Engines & Model Formats](04-engines.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [Local API (OpenAI and Anthropic)](06-api.md) →
