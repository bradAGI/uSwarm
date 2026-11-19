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
 - Nodes post their iroh address on Nostr relays (`server/discovery.js`: a NIP-78 replaceable event that expires) and connect over iroh QUIC (`server/swarm.js`). On a connection they speak the `sidecar_v3` wire protocol over one stream of length-prefixed frames: one unsigned `hello`, then signed frames (`lib/protocol.js`, `lib/identity.js`, `lib/peer-wire.js`). Peers are identified by their P-256 peer id, never by the iroh endpoint id; the iroh and Nostr keys are derived from the identity key.
 - When two nodes dial each other at once, both keep the connection the lower iroh endpoint id opened (`outranks` in `server/swarm.js`), so there is one link per pair.
 - `@number0/iroh` 1.2.0 is a native module with no build for Intel Macs. It takes and returns bytes as arrays of numbers, reports every failure as an `Error` with code `GenericFailure`, calls watch callbacks error-first, and exposes no gossip, blobs or discovery settings. `Endpoint.close()` takes three seconds while a dial to an unreachable node is in flight, and such a dial gives up after thirty.
 - nostr-tools must be given the `ws` WebSocket: with Node's built-in one it recurses until the stack overflows when a relay refuses a connection.
 - A settings file from before the iroh transport holds a `trackers` key, which is now an unknown setting and stops the node; delete the key.
 - A model id is the SHA-1 of the model's name as the engine reports it (`server/engines.js`).
 - Provider and consumer bill a reply with the same function, `billedTokens` in `lib/credits.js`, from the delivered text; change the rule there only. `PeerNetwork.#serve` reserves a request's worst case in the ledger (in memory) and caps concurrent peer requests; `BUSY_REFUSAL` and `CREDIT_REFUSAL` in `lib/protocol.js` are matched verbatim across the wire.
 - Do not use top-level await in `desktop/main.js`: Playwright's Electron loader deadlocks on it.
 - Tests (`tests/js/`) use real pieces only: `llama-server` with `tests/fixtures/stories260K.gguf`, MLX through `uvx` on Apple Silicon, a local Nostr relay (`tests/relay.js`), iroh with its relays off (`nostr_relays: [<local relay>], iroh_relays: []`), and the Electron app driven by Playwright. A test node that should meet nobody gets `nostr_relays: [], iroh_relays: []`. Starting the desktop app in a test needs `SIDECAR_PORT=0`.
 - `wllama/` is an old fork from the in-browser engine and is no longer used.
