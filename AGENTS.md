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
 - Replies stream end to end through one path: `Engine.chat` always asks the engine for a stream (`lib/sse.js` parses it, for the node, the page and the tests), a provider forwards each piece as a `fragment` and closes with a `response` (`usage`, or `error`), the asker can send `cancel`, and `server/http.js` writes OpenAI chunks when the client asked for `stream`. Text listeners are `onText` callbacks and cancellation is an `AbortSignal`, passed down from the HTTP response to the engine's `fetch`.
 - A peer request of ours stays in `#pending` after a cancel until the provider's closing `response` arrives: that is what makes both sides bill the same text. Failover happens only while no fragment has arrived; after that the reply comes back `truncated`.
 - Provider and consumer bill a reply with the same functions in `lib/credits.js`, from the delivered text and the request's own `max_tokens`, times the price carried in the request: `billedTokens` for a whole reply, `interruptedTokens` for one that stopped early; change the rules there only. `UNMETERED_REFUSAL` ends a reply whose engine reported no usage, and bills nothing on either side. `PeerNetwork.#serve` reserves a request's worst case in the ledger (in memory) and caps concurrent peer requests; `BUSY_REFUSAL`, `CREDIT_REFUSAL` and `PRICE_REFUSAL` in `lib/protocol.js` are matched verbatim across the wire.
 - Prices are pure rules in `lib/pricing.js`: `defaultPrice` (from parameters, name or size) and a demand multiplier per model that `PeerNetwork` holds in memory and steps only when a peer request arrives. A changed price is sent as a new catalog before any refusal that follows from it, which is what lets the asking side retry at the new price. Both sides compute `defaultPrice` from the same catalog entry, so `max_price` trusts the parameter count a peer advertises.
 - Which peer is asked first is decided by `rankProviders` in `lib/provider-score.js` from observations `PeerNetwork` keeps in memory per peer id. A repriced refusal is not recorded as a failure, nor is a reply this node canceled; a reply that stopped midway is. Speed is timed from the first fragment.
 - Demand makes prices move during a burst, so a peer-to-peer test that needs exact credit figures pins the price first (`price_floor` equal to `price_ceiling`).
 - Do not use top-level await in `desktop/main.js`: Playwright's Electron loader deadlocks on it.
 - `server/licenses.js` answers what a model's license allows (`licenseOf(name, overrides)`); the table itself is `server/license-data.js`, where every entry cites the source read and the date. Add a model there only after reading its license, with a name in `tests/js/licenses.test.js` that reaches the entry. Patterns are anchored at the start of the name and name their versions, so anything else stays `unknown`.
 - `server/moderation.js` is the check run before a stranger is answered (`createModerator({ blockedTerms, model, classify }).check(messages)`); its word lists are `server/moderation-terms.js`. It must never log or store the text it judges, and a configured safety model that fails means refusal. `SIDECAR_SAFETY_MODEL=<path to a safety model's GGUF> npm test` also runs the check against that model through `llama-server`.
 - `docs/OPERATORS.md` is the guide for people who run a node; keep it under 500 words.
 - Tests (`tests/js/`) use real pieces only: `llama-server` with `tests/fixtures/stories260K.gguf`, MLX through `uvx` on Apple Silicon, a local Nostr relay (`tests/relay.js`), iroh with its relays off (`nostr_relays: [<local relay>], iroh_relays: []`), and the Electron app driven by Playwright. A test node that should meet nobody gets `nostr_relays: [], iroh_relays: []`. Starting the desktop app in a test needs `SIDECAR_PORT=0`.
 - `wllama/` is an old fork from the in-browser engine and is no longer used.
 - Payments are optional and not wired into the node yet: `server/wallet.js` (the node's own wallet and its binding to the peer identity), `server/payments.js` (x402 v2 `exact` payments both ways, and the journal) and `server/sanctions.js` (address denylist) stand alone, with explicit inputs. Verify x402 APIs in `node_modules/@x402/*/dist` before using them; never call `new HTTPFacilitatorClient()` without a URL, because it falls back to a public facilitator.
 - Bought credits live only in the payment journal, never in `server/ledger.js`: the leaderboard must count served work alone.
 - Payment tests (`tests/js/payments.test.js`) run a Hardhat chain in process through `tests/js/chain.js` and compile the test token with `solc`. Keys are generated per test; no test may reach a public RPC server or facilitator.
 - `scripts/install.sh` (POSIX sh, kept clean under shellcheck) installs a node and its service; everything runs from `main`, so a download cut short does nothing. It never calls sudo and never installs Node.js. Every path it uses is set in `layout`, and what it creates is listed in `<prefix>/manifest`, which is all that `--uninstall` removes. The launcher it writes reads the options file itself, so systemd and launchd need no settings of their own. `APP_FILES` is the list of what a node needs at run time: add a new top-level file there, in `Dockerfile` and in `package.json`'s `build.files`.
 - `npm run test:install` runs the installer for real (`tests/install/`): in Debian and Alpine containers as root and as a user, from a directory, a tarball and a git tag, under a booted systemd in a privileged container, and on a Mac inside a scratch home. It needs Docker and the network, which is why it is not part of `npm test`. `check.js` is the part that runs where the install happens. The launchd agent is linted, never loaded.
 - In `node:test`, `skip: null` skips the test: give `skip` a string or `false`, never `value && 'reason'` when `value` can be null.
