# AGENTS.md - Operational Guidance for Ralph Workers

This file is loaded by every Ralph iteration. Update it with learnings.

## Project Commands

```bash
test_cmd="npm test"
run_cmd="npm start"
```

## Patterns That Work

## Patterns to Avoid

## Codebase Notes
 - Sidecar runs no models. A node (`server/`, Node 22+) talks to OpenAI-compatible inference servers ("engines") and joins a peer network; `index.html` is a thin page that draws the state the node pushes over `/api/events` and posts chats and settings back.
 - `server/app.js` wires a node together and starts it; `server/sidecar.js` is the facade the HTTP layer uses. `server/node.js` is the CLI, `desktop/main.js` the Electron shell that runs the same node in-process.
 - `server/swarm.js` is the only file that knows how nodes connect. The rest of the node sees links (`remotePeerId`, `send`) and messages already authenticated as coming from that peer.
 - `server/http.js` serves only the files in `STATIC_FILES`, answers only requests addressed to localhost, and accepts only JSON bodies. Add a file there if the page needs a new one.
 - Peers find each other through a WebTorrent beacon swarm (`lib/beacon.js`) and talk over the `sidecar_v3` wire extension: one unsigned `hello`, then signed frames (`lib/protocol.js`, `lib/identity.js`, `lib/peer-wire.js`).
 - A model id is the SHA-1 of the model's name as the engine reports it (`server/engines.js`).
 - Provider and consumer bill a reply with the same function, `billedTokens` in `lib/credits.js`, from the delivered text; change the rule there only. `PeerNetwork.#serve` reserves a request's worst case in the ledger (in memory) and caps concurrent peer requests; `BUSY_REFUSAL` and `CREDIT_REFUSAL` in `lib/protocol.js` are matched verbatim across the wire.
 - Two nodes that announce at the same moment deadlock in WebTorrent (each discards the other's answer as a duplicate peer); `retryUntilConnected` in `lib/beacon.js` re-announces after a random wait. This is why the peer-to-peer test takes a minute or two.
 - ICE gathering in Node always takes five seconds: the WebRTC polyfill never sends the final null candidate, and simple-peer imports it directly, so it cannot be swapped out.
 - Do not use top-level await in `desktop/main.js`: Playwright's Electron loader deadlocks on it.
 - Tests (`tests/js/`) use real pieces only: `llama-server` with `tests/fixtures/stories260K.gguf`, MLX through `uvx` on Apple Silicon, a local tracker (`tests/tracker.js`), and the Electron app driven by Playwright. Starting the desktop app in a test needs `SIDECAR_PORT=0`.
 - `server/licenses.js` answers what a model's license allows (`licenseOf(name, overrides)`); the table itself is `server/license-data.js`, where every entry cites the source read and the date. Add a model there only after reading its license, with a name in `tests/js/licenses.test.js` that reaches the entry. Patterns are anchored at the start of the name and name their versions, so anything else stays `unknown`.
 - `server/moderation.js` is the check run before a stranger is answered (`createModerator({ blockedTerms, model, classify }).check(messages)`); its word lists are `server/moderation-terms.js`. It must never log or store the text it judges, and a configured safety model that fails means refusal. `SIDECAR_SAFETY_MODEL=<path to a safety model's GGUF> npm test` also runs the check against that model through `llama-server`.
 - `docs/OPERATORS.md` is the guide for people who run a node; keep it under 500 words.
 - `wllama/` is an old fork from the in-browser engine and is no longer used.
