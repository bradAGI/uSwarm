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
 - Nodes connect over iroh QUIC (`server/swarm.js`) and learn each other's iroh addresses in four independent ways, all inside `joinSwarm`: peers remembered from earlier runs (`server/remembered-peers.js`, `peers.json` in the data directory, dialed first), peer exchange (the `peers` message, handled in `server/swarm.js` and never passed up to `PeerNetwork`), Nostr relays (`server/discovery.js`: a NIP-78 replaceable event that expires) and the BitTorrent Mainline DHT (`server/dht.js`). An empty `nostr_relays` or `dht_bootstrap` turns that way off. On a connection they speak the `sidecar_v3` wire protocol over one stream of length-prefixed frames: one unsigned `hello`, then signed frames (`lib/protocol.js`, `lib/identity.js`, `lib/peer-wire.js`). Peers are identified by their P-256 peer id, never by the iroh endpoint id; the iroh and Nostr keys are derived from the identity key.
 - The signed announcement is the same Nostr event on both discovery paths (`announcer` and `announcedAddress` in `server/discovery.js`). On the DHT a node announces its DHT port under the SHA-1 of the wire protocol's name (`announce_peer` with an implied port), and whoever finds that port asks it for the event with a `sidecar_announcement` KRPC query on the same socket. That needs our own `k-rpc` instance handed to `bittorrent-dht` (its `krpc` option). Only a node whose DHT port strangers can reach is found this way.
 - Addresses from any source are hints. Only `Link.address()`, built from the paths a live connection uses, is remembered or passed on; `endpoint.remoteAddr()` also returns hints that were merely claimed, so do not use it for that. Peer exchange is bounded by `MAX_EXCHANGED_PEERS` per message (`lib/protocol.js`) and `MAX_INTRODUCTIONS_PER_PEER` per link (`server/swarm.js`), and a dial that authenticates as another peer than the one named is dropped.
 - A node's iroh and DHT UDP ports are derived from its identity, so they are the same after a restart and remembered addresses stay good. iroh does not free its port until the process exits: an endpoint that is closed and bound again in one process (a changed network setting, or a test) gets a random port. Tests of reconnecting after a restart therefore run nodes as processes (`startNodeProcess` in `tests/js/helpers.js`).
 - `server/node.js` leaves the swarm on SIGINT and SIGTERM; its stdout starts with the JSON `ready` line, so log lines go to stderr (`console.warn`, `console.error`).
 - When two nodes dial each other at once, both keep the connection the lower iroh endpoint id opened (`outranks` in `server/swarm.js`), so there is one link per pair.
 - `@number0/iroh` 1.2.0 is a native module with no build for Intel Macs. It takes and returns bytes as arrays of numbers, reports every failure as an `Error` with code `GenericFailure`, calls watch callbacks error-first, and exposes no gossip, blobs, DHT, pkarr or other discovery settings (checked again in its `index.d.ts`). `Endpoint.close()` takes three seconds while a dial to an unreachable node is in flight, and such a dial gives up after thirty.
 - nostr-tools must be given the `ws` WebSocket: with Node's built-in one it recurses until the stack overflows when a relay refuses a connection.
 - Settings a stored file holds that this version does not have (such as `trackers` from before the iroh transport) are dropped with one logged line when the file is opened; in an update from the API or the command line they are still refused, and a stored known setting with a bad value still stops the node.
 - A model id is the SHA-1 of the model's name as the engine reports it (`server/engines.js`).
 - Provider and consumer bill a reply with the same function, `billedTokens` in `lib/credits.js`, from the delivered text, times the price carried in the request; change the rule there only. `PeerNetwork.#serve` reserves a request's worst case in the ledger (in memory) and caps concurrent peer requests; `BUSY_REFUSAL`, `CREDIT_REFUSAL` and `PRICE_REFUSAL` in `lib/protocol.js` are matched verbatim across the wire.
 - Prices are pure rules in `lib/pricing.js`: `defaultPrice` (from parameters, name or size) and a demand multiplier per model that `PeerNetwork` holds in memory and steps only when a peer request arrives. A changed price is sent as a new catalog before any refusal that follows from it, which is what lets the asking side retry at the new price. Both sides compute `defaultPrice` from the same catalog entry, so `max_price` trusts the parameter count a peer advertises.
 - Which peer is asked first is decided by `rankProviders` in `lib/provider-score.js` from observations `PeerNetwork` keeps in memory per peer id. A repriced refusal is not recorded as a failure.
 - Demand makes prices move during a burst, so a peer-to-peer test that needs exact credit figures pins the price first (`price_floor` equal to `price_ceiling`).
 - Do not use top-level await in `desktop/main.js`: Playwright's Electron loader deadlocks on it.
 - `server/licenses.js` answers what a model's license allows (`licenseOf(name, overrides)`); the table itself is `server/license-data.js`, where every entry cites the source read and the date. Add a model there only after reading its license, with a name in `tests/js/licenses.test.js` that reaches the entry. Patterns are anchored at the start of the name and name their versions, so anything else stays `unknown`.
 - `server/moderation.js` is the check run before a stranger is answered (`createModerator({ blockedTerms, model, classify }).check(messages)`); its word lists are `server/moderation-terms.js`. It must never log or store the text it judges, and a configured safety model that fails means refusal. `SIDECAR_SAFETY_MODEL=<path to a safety model's GGUF> npm test` also runs the check against that model through `llama-server`.
 - `docs/OPERATORS.md` is the guide for people who run a node; keep it under 500 words.
 - Tests (`tests/js/`) use real pieces only: `llama-server` with `tests/fixtures/stories260K.gguf`, MLX through `uvx` on Apple Silicon, a local Nostr relay (`tests/relay.js`), a private DHT of real `bittorrent-dht` nodes (`startDht` in `tests/js/helpers.js`), iroh with its relays off, and the Electron app driven by Playwright. Every test node names all three lists so that it reaches no public server: one that should meet nobody gets `nostr_relays: [], dht_bootstrap: [], iroh_relays: []`. Starting the desktop app in a test needs `SIDECAR_PORT=0`.
 - `wllama/` is an old fork from the in-browser engine and is no longer used.
 - Payments are optional and not wired into the node yet: `server/wallet.js` (the node's own wallet and its binding to the peer identity), `server/payments.js` (x402 v2 `exact` payments both ways, and the journal) and `server/sanctions.js` (address denylist) stand alone, with explicit inputs. Verify x402 APIs in `node_modules/@x402/*/dist` before using them; never call `new HTTPFacilitatorClient()` without a URL, because it falls back to a public facilitator.
 - Bought credits live only in the payment journal, never in `server/ledger.js`: the leaderboard must count served work alone.
 - Payment tests (`tests/js/payments.test.js`) run a Hardhat chain in process through `tests/js/chain.js` and compile the test token with `solc`. Keys are generated per test; no test may reach a public RPC server or facilitator.
