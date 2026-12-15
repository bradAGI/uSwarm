# Build on µSwarm

What you can build on a node, with a short sample for each. A node answers on
`http://localhost:8000` (`uswarm start`) or `http://localhost:47600` (the desktop app). The
[API page](06-api.md) describes every route in prose, and [`openapi.yaml`](openapi.yaml) describes
each field and status. The same spec is published as a browsable reference at
[bradagi.github.io/uswarm](https://bradagi.github.io/uswarm/). How the API, the client and the
protocol change between versions is in [Versioning](19-reference.md#versioning).

| You want to | Use | Section |
|---|---|---|
| Send chats, completions or embeddings from an app | The OpenAI or Anthropic API, with their own SDKs | [An app on the inference API](#an-app-on-the-inference-api) |
| Read and change a node: state, settings, keys, downloads | The typed client, `src/shared/protocol/api-client.ts` | [A tool on the typed client](#a-tool-on-the-typed-client) |
| Run a node inside your own program | `startApp`, `StartedApp`, `NodeShell` | [A program that embeds a node](#a-program-that-embeds-a-node) |
| Script a node from a shell | `uswarm <command> --json` | [A script on the command line](#a-script-on-the-command-line) |
| Watch a node | `/healthz`, `/readyz`, `/metrics`, `/api/events` | [Monitoring](#monitoring) |

## Run a node to build against

```bash
node src/server/cli.ts start --port 0 --data-dir /tmp/uswarm-dev \
  --nostr-relays "" --dht-bootstrap "" --iroh-relays "" --no-license-lookup
```

This node meets no peer and asks no outside service: every way of finding peers is off, and so is
the license lookup. `--port 0` picks a free port. When stdout is not a terminal, the first line is
one JSON object with the address ([The command line](05-cli.md#start)):

```json
{"event":"ready","peer_id":"fa3cb3238c656fcc9f473d5973625b8f","url":"http://localhost:54016"}
```

Add `--engine http://localhost:11434/v1` (or any engine of [Engines](04-engines.md)) for a model
to answer. Without one, a request for a model is refused with "No engine or peer serves" and 404.
The samples below were run against such a node with no engine. The ones that ask a model show that
refusal, which is as far as they can go without one.

The samples read the node's address from `NODE_URL` and fall back to `http://localhost:8000`.
`NODE_URL` is the samples' own variable; the node does not read it.

## An app on the inference API

A node takes OpenAI's `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings` and
`/v1/models`, and Anthropic's `/v1/messages`. Any client of those APIs works. On the local listener
no key is checked, but the SDKs need one, so give any.

```js
// openai-chat.mjs: npm install openai, then node openai-chat.mjs
import OpenAI from 'openai';

const NODE_URL = process.env.NODE_URL ?? 'http://localhost:8000';
const client = new OpenAI({ baseURL: `${NODE_URL}/v1`, apiKey: 'unused' });

const models = await client.models.list();
console.log('models:', models.data.map(m => m.id));
try {
  const stream = await client.chat.completions.create({
    model: models.data[0]?.id ?? 'qwen2.5:0.5b',
    messages: [{ role: 'user', content: 'Say hello in five words.' }],
    stream: true,
  });
  for await (const chunk of stream) process.stdout.write(chunk.choices[0]?.delta?.content ?? '');
  console.log();
} catch (e) {
  if (e instanceof OpenAI.APIError) console.log(e.status, e.message);
  else throw e;
}
```

On a node with no engine and no peers:

```text
models: []
404 404 No engine or peer serves "qwen2.5:0.5b"
```

The Anthropic SDK takes the node's address without `/v1`; it adds that itself:

```js
// anthropic-chat.mjs: npm install @anthropic-ai/sdk, then node anthropic-chat.mjs
import Anthropic from '@anthropic-ai/sdk';

const NODE_URL = process.env.NODE_URL ?? 'http://localhost:8000';
const client = new Anthropic({ baseURL: NODE_URL, apiKey: 'unused' });

try {
  const message = await client.messages.create({
    model: 'qwen2.5:0.5b',
    max_tokens: 256,
    messages: [{ role: 'user', content: 'Say hello in five words.' }],
  });
  console.log(message.content, message.sidecar);
} catch (e) {
  if (e instanceof Anthropic.APIError) console.log(e.status, e.error);
  else throw e;
}
```

```text
404 {
  type: 'error',
  error: {
    type: 'not_found_error',
    message: 'No engine or peer serves "qwen2.5:0.5b"'
  }
}
```

What the node adds to these APIs:

- `model` is a name or id from `/v1/models`, or a listing, `hf:<repository>` ([Listings](06-api.md#listings)). Without `model`, the first model on this device answers.
- `mode` is `auto` (default: this device, else a peer), `local` or `p2p`. OpenRouter's `provider` and `models` fields choose among peers ([Routing](06-api.md#routing)).
- Every answer carries a `sidecar` object: who answered (`mode`, `peer`, `nickname`), its `price`, what the request `cost` in base units of credit, `model_id`, `first_token_ms`, `tokens_per_second` and `truncated`. A stream carries it in its last chunk (OpenAI) or its `message_delta` event (Anthropic).
- Closing the connection cancels the request, on this device or at the peer.

## A tool on the typed client

`src/shared/protocol/api-client.ts` (`ApiClient`) has one method per operation of the spec, named
by its `operationId` and typed with its body, query and answer ([Typed client](06-api.md#typed-client)).
It is generated from `openapi.yaml` and has no dependency. Node 22.18 or newer runs it as it is,
from a copy of the repository or copied into your project with `node-state.ts`, the type of the
state, beside it.

```ts
// api-client-demo.ts, at the top of a copy of the repository: node api-client-demo.ts
import { ApiClient, ApiError } from './src/shared/protocol/api-client.ts';

const api = new ApiClient({ baseUrl: process.env.NODE_URL ?? 'http://localhost:8000' });

const state = await api.getState();
console.log(state.peer_id, state.version, `${state.peers.length} peers`);
console.log(await api.getHealth(), (await api.getReadiness()).status);
try {
  await api.updateSettings({ nickname: 'x'.repeat(40) });
} catch (e) {
  if (!(e instanceof ApiError)) throw e;
  console.log(e.status, e.code, e.errors);
}
```

```text
fa3cb3238c656fcc9f473d5973625b8f 3.2.0 0 peers
{ status: 'ok' } ready
400 invalid_settings { nickname: 'Must be 24 characters or less' }
```

Every refusal throws `ApiError`, with the HTTP `status`, the stable `code`, the node's message and,
for settings, `errors`. A success with a 503 is not a success: `getReadiness()` on a node that is not
ready throws `ApiError` with `code` `not_ready`. Routes that stream or answer with a file
(`streamState`, `getMetrics`, the CSV exports) resolve to the `Response`. From another machine, pass
the control token: `new ApiClient({ baseUrl, headers: { Authorization: 'Bearer <token>' } })`.

## A program that embeds a node

`startApp` in `src/server/app.ts` runs a whole node in your process, as the desktop app does. It
resolves to a `StartedApp`: `facade` (the node, a `NodeFacade`), `url` (its page and API on
localhost) and `close()`. `dataDir` and `port` are required. `settings` are saved to the data
directory as `uswarm start`'s options are ([Settings](17-settings.md)). `shell` is a `NodeShell`
(`src/server/system/node-shell.ts`): what a host app tells the node about the machine. Leave it out
and the node behaves as a command-line node.

```ts
// embed.ts, at the top of a copy of the repository: node embed.ts
import { startApp } from './src/server/app.ts';
import type { NodeShell } from './src/server/system/node-shell.ts';

// What the host app reports: its version, how long the owner has been away, whether it runs on battery,
// and its own updater. share_when_idle and share_on_ac_only read the first two.
const shell: NodeShell = {
  version: 'my-app 1.0.0',
  idleSeconds: () => 0,
  onBattery: () => false,
  updates: () => ({ status: 'disabled', version: null }),
};

const app = await startApp({
  dataDir: './uswarm-data', // the node's identity and credit ledger: keep it between runs
  port: 0,
  shell,
  // This node meets nobody. Leave the three lists out to join the public network.
  settings: { nostr_relays: [], dht_bootstrap: [], iroh_relays: [], license_lookup: false },
});
console.log('page and API at', app.url);
app.facade.on('peer.connected', ({ peer_id }) => console.log('peer', peer_id));
app.facade.on('request.served', event => console.log(event.role, event.model_id, event.credits));
const state = app.facade.state();
console.log(state.peer_id, state.shell);
await app.close();
```

```text
info [p2p] listening for peers on UDP 0.0.0.0:63474 and [::]:63474
page and API at http://localhost:53569
3dd804566b7e2b1ea30ffee4df4dca89 {
  version: 'my-app 1.0.0',
  can_start_at_login: false,
  updates: { status: 'disabled', version: null }
}
```

`facade` emits `changed` on every change of the state, and the typed events of
`src/server/facade/node-events.ts` (`peer.connected`, `peer.disconnected`, `engine.up`,
`engine.down`, `download.progress`, `download.finished`, `request.served`). Call
`facade.shellChanged()` when anything the shell reports may have changed. Call `close()` before the
process ends: it waits for every receipt and booking under way. The node logs to stderr; give
`startApp` a `logger` to send its lines elsewhere. µSwarm is not published to npm, so a program that
embeds it runs from a copy of the repository.

## A script on the command line

Every `uswarm` command but `start` calls the node's HTTP API, and `--json` prints what the API
answered ([The command line](05-cli.md)). Commands exit with 0 when done and 1 otherwise.

```bash
uswarm status --json | jq -r '.peer_id, (.engines | length)'
uswarm doctor --json | jq -e '.ok'          # exits with 1 when a check failed
uswarm models --json                         # GET /v1/models as it is
uswarm config get nickname --json
git diff | uswarm chat --system "Review this diff" > review.txt
```

Against the node above (`--url` names it; installed copies use `uswarm`, a copy of the repository
`node src/server/cli.ts`):

```text
$ uswarm models --url http://localhost:54016 --json
[]
$ uswarm config get nickname --url http://localhost:54016 --json
""
$ uswarm chat --url http://localhost:54016 "hello"; echo "exit=$?"
Name a model: no engine on this device serves one (HTTP 400)
exit=1
```

`uswarm status --json` prints the whole state, the object `GET /api/state` answers.
`uswarm doctor --json` prints `{ ok, checks }`, each check `{ name, status, detail, advice }`. On
this node it reports `ok: true`, with warnings for no engine and for discovery turned off. `chat`
writes the answer to stdout and who answered to stderr. To reach a node on another machine, put its
control token in `USWARM_CONTROL_TOKEN`, never on the command line.

## Monitoring

| Route | Answers | Needs the control token from another machine |
|---|---|---|
| `GET /healthz` | 200 `{"status":"ok"}` while the process answers | No |
| `GET /readyz` | 200 with its `checks` when the node has joined the swarm and an engine it lists answers (or it lists none); else 503, a `not_ready` problem | No |
| `GET /metrics` | Prometheus text: request durations, requests, tokens and credit by role, peers, engines, readiness | Yes |
| `GET /api/events` | Server-sent events: the whole state first and after every change, and named events for what happened | Yes |

```text
$ curl -s http://localhost:8000/readyz
{"status":"ready","checks":{"network":{"ok":true,"detail":"Joined the swarm"},"engines":{"ok":true,"detail":"No engine listed: requests go to peers"}}}
$ curl -s http://localhost:8000/metrics | grep '^uswarm_'
uswarm_info{version="3.2.0"} 1
uswarm_ready 1
uswarm_peers_connected 0
...
```

On `/api/events` the state comes as unnamed events (`data:` only). Each typed event comes as a named
event (`event: engine.down`) whose data is its payload, typed in `src/server/facade/node-events.ts`.
A browser's `EventSource.onmessage` sees only the state; listen with
`addEventListener('engine.down', ...)` for the rest. At most 32 streams are open at once. This reader
needs no library:

```js
// events.mjs: node events.mjs
const NODE_URL = process.env.NODE_URL ?? 'http://localhost:8000';
const response = await fetch(`${NODE_URL}/api/events`);
const decoder = new TextDecoder();
let buffer = '';
for await (const bytes of response.body) {
  buffer += decoder.decode(bytes, { stream: true });
  let end;
  while ((end = buffer.indexOf('\n\n')) >= 0) {
    const block = buffer.slice(0, end);
    buffer = buffer.slice(end + 2);
    const name = block.match(/^event: (.+)$/m)?.[1] ?? 'state';
    const data = JSON.parse(block.match(/^data: (.*)$/m)[1]);
    if (name === 'state') console.log('state:', data.peers.length, 'peers,', data.engines.length, 'engines');
    else console.log(name, data);
  }
}
```

With an engine added that does not answer (`PUT /api/settings` with `engines`), it printed:

```text
state: 0 peers, 0 engines
engine.down {
  url: 'http://127.0.0.1:9/v1',
  error: 'Could not reach http://127.0.0.1:9/v1: bad port'
}
state: 0 peers, 1 engines
```

## Authentication

| Who asks | Listener | What they send | What they reach |
|---|---|---|---|
| A program on this machine | Local (`--port`) | Nothing, but the request must be addressed to `localhost`, `127.0.0.1` or `[::1]` | Everything |
| A program on another machine, when the node listens beyond loopback (`--host 0.0.0.0`) | Local | The control token, from `control-token` in the data directory, as `Authorization: Bearer <token>` or `x-api-key: <token>` | Everything, the wallet included |
| Anyone you gave a key | Keyed (`api_listen`) | An API key, as `Authorization: Bearer <key>` or `x-api-key: <key>` | The inference routes and `/v1/models` only, within the key's limits |

The control token opens everything a local program can do, so never give it out. To share
inference, set `api_listen` and make a key ([API keys](06-api.md#api-keys)):

```bash
curl -s -X PUT http://localhost:8000/api/settings -H "Content-Type: application/json" -d '{"api_listen":"127.0.0.1:8090"}'
curl -s http://localhost:8000/api/keys -H "Content-Type: application/json" \
  -d '{"name":"alice","limits":{"requests_per_minute":20,"models":["qwen2.5:0.5b"]}}'
# {"id":"…","key":"sk-uswarm-…"}   shown this once
curl -s http://127.0.0.1:8090/v1/models -H "Authorization: Bearer sk-uswarm-…"
# {"object":"list","data":[]}
```

On the keyed listener, a request with no key or a wrong one gets 401 (`Invalid API key`), and any
route but the inference routes and `/v1/models` gets 404 even with a key. A request through a key
goes through the content check, as a peer's does, and never buys credit. The keyed listener does not
encrypt: from beyond this machine, put TLS in front of it ([Run on a server](13-server.md#letting-others-use-your-node)).

A non-GET request that carries an `Origin` other than the node's own is refused with 403, so a web
page elsewhere cannot use the API through a browser. Programs that send no `Origin` are let through.

## Errors

| Routes | Error body |
|---|---|
| `/v1/*` | OpenAI's `{ "error": { "message", "type" } }`; on `/v1/messages`, or with an `anthropic-version` header, Anthropic's `{ "type": "error", "error": { "type", "message" } }` |
| `/api/*`, `/healthz`, `/readyz`, `/metrics` | RFC 9457 Problem Details, `application/problem+json`, with a stable `code`, and the OpenAI-style `error` object these routes answered with before |

```text
$ curl -s -X PUT http://localhost:8000/api/settings -H "Content-Type: application/json" -d '{"nickname":"xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"}'
{"errors":{"nickname":"Must be 24 characters or less"},"type":"https://uswarm.dev/problems/invalid_settings","title":"Invalid settings","status":400,"detail":"Invalid settings: nickname: Must be 24 characters or less","code":"invalid_settings","instance":"/api/settings","request_id":"e87c69f6-daa3-4587-9e4b-d3dfbe43aa10","error":{"message":"Invalid settings: nickname: Must be 24 characters or less","type":"invalid_request_error","errors":{"nickname":"Must be 24 characters or less"}}}
```

Act on `code`, never on the message: codes never change once given out (`ErrorCode` in the spec,
`src/server/core/error-codes.ts`), and messages may. Every answer carries `x-request-id`, which the
node's log lines carry too; send your own (1 to 128 letters, digits and `-_.:@/+=`) to find a request
in the log.

An inference request that fails before any of its reply is sent answers with a status:

| Status | Meaning |
|---|---|
| 400 | The request is malformed or over a limit, or no peer serving the model can do what it needs |
| 401, 403, 429 | Keyed listener: no or wrong key, a model the key does not allow, over the key's limits (`Retry-After`) |
| 404 | Nobody serves the model, or none the request allows |
| 422 | Every peer declined the request after its content check |
| 502 | Any other failure of an engine or of the peers. When every peer refused for lack of credit, the error also carries `"code": "insufficient_credit"` and `retry_max_tokens` |
| 503 | Every peer was busy |

A reply that fails after part of it was sent ends where it stopped, with `finish_reason` `"length"`
(`stop_reason` `"max_tokens"`) and `sidecar.truncated` `true` ([Local API](06-api.md#routing)).

## Limits

| What | Limit |
|---|---|
| A request body | 8 MiB (413 past it); a request sent to a peer, 6 MiB as it crosses |
| Images | 8 per request, 2 MiB each, as `data:` URLs; the node fetches no URL |
| Tools, messages, stop sequences | 128 tools, 256 messages, 16 stop sequences |
| JSON schemas | 64 KiB, nested at most 32 deep |
| Embedding inputs | 256 texts per request |
| Routing | 64 peer ids per list, 8 fallback models |
| Event streams | 32 open at once (503 past it) |
| Default `max_tokens` | 512 for a chat, 16 for a completion; Anthropic's `max_tokens` is required |

Keys add their own: requests per minute, tokens per UTC day, a price cap and a list of models
([API keys](06-api.md#api-keys)). Credit in every body is in whole base units, 10,000 to a credit.
Credit is not money and is never cashed out.

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [Local API (OpenAI and Anthropic)](06-api.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [Finding peers, groups and identity](08-network.md) →
