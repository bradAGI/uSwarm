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
  models   List the models a running node can answer with, its own and its peers'
  chat     Ask a running node one question and print its answer as it arrives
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

## start

`uswarm start [options]`, or `uswarm [options]`: with no command, or options alone, uswarm starts a
node, as it did before it had commands. `uswarm help start` lists every option, grouped as engines
and sharing, serving peers, credit and prices, payments, network, and this node's server. Every
option is also a setting ([Settings](16-settings.md)), and every switch has a `--no-` form that turns
it off again (`--no-peer-images`, `--license-lookup`).

On a terminal, start prints the banner and a summary. When its output goes to a program instead,
its first line is one JSON object, so the program can find the node:

```json
{"event":"ready","peer_id":"5d646ee8cbe1f3ba1f808cb24ef9c4e3","url":"http://localhost:8000"}
```

Log lines go to stderr. Ctrl-C (or SIGTERM) leaves the swarm, saves what the node remembers and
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

`uswarm models [--url <url>] [--json]`

```text
MODEL           FROM          CAN DO
qwen2.5:0.5b    this machine  chat, completions, tools
hf:Qwen/Qwen3-32B  peers      chat, tools
```

`CAN DO` is what the node found by asking the engine once; "not asked yet" is a model of yours it
has not asked, which happens once you share it. `--json` prints `GET /v1/models` as it is.

## chat

`uswarm chat [--model <name>] [--system <text>] [--max-tokens <n>] [--url <url>] <question...>`

The answer goes to stdout as it arrives, and one line about who answered to stderr, so
`uswarm chat "..." > answer.txt` keeps only the answer. With no question, or `-`, the question is
read from stdin: `git diff | uswarm chat --system "Review this diff"`. Without `--model`, a model on
this machine answers.

## Talking to a node elsewhere

`status`, `models` and `chat` ask `http://127.0.0.1:8000` unless `--url` names another node; the
desktop app's is `http://127.0.0.1:47600`. The installer's command passes the port of its own
configuration. A node that listens beyond loopback asks other machines for its control token
([Authentication](06-api.md#authentication)); give it in `USWARM_CONTROL_TOKEN`, never on the
command line, which every user of the machine can read.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Done |
| 1 | Anything else: an option or argument that could not be read (the message names it and the help to read), a node that could not be reached, refused or failed, or no such command |

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [Engines & Model Formats](04-engines.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [Local API (OpenAI and Anthropic)](06-api.md) →
