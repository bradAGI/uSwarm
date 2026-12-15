# The peer protocol

Nodes talk to each other over iroh QUIC connections, on the ALPN `sidecar_v9`. On each connection
they exchange JSON frames. Each frame is preceded by its length as 4 bytes, big-endian, and is at
most `MAX_FRAME_BYTES`, so frames arrive whole and in order. Everything here is in
`src/shared/protocol/`:
- `protocol.ts` holds the limits and the normalizers, and types every message as `PeerMessage`.
- `inference-request.ts` reads the inference request a `request` message carries (the same shape every API route builds), with its limits.
- `wire-session.ts` holds the session that signs and checks frames.

Every name on this page crosses the wire: the ALPN, the frame and message `type`s, and their fields.
None of them may change; a new field or message is added beside the old ones.

## Frames

| Frame | Sent | Fields |
|---|---|---|
| `hello` | First, unsigned, by both sides | `public_key` (the sender's P-256 key), `nonce` (what the other side must sign over) |
| `signed` | Every frame after `hello` | `payload` (a message, as JSON), `seq` (counts up from 1), `signature` (over the payload, the other side's nonce, both endpoint ids and `seq`) |

Each side first sends a signed `{"type":"auth"}`, which proves it holds the key its `hello` named;
no message is accepted before that. The peer id is derived from the key, so a peer cannot claim
another's id.

## Messages

A receiver passes every message through its normalizer (`MESSAGES` in `protocol.ts`). The
normalizer keeps only the fields below, cuts each to its bound, and drops a message it cannot read.
`PeerMessage<'request'>` is the type of a `request` as the receiver accepts it. In the node,
`PeerNetwork.handle(type, handler)` and every `send` are checked against that type.

| Message | What it says | Fields |
|---|---|---|
| `announce` | The sender's nickname | `nickname` |
| `peers` | Peers the sender is connected to, for the receiver to dial | `peers[]`: `peer_id`, `address` |
| `catalog` | The models the sender serves, at its posted prices, and its GPU pool if it lends one | `models[]` (id, name, price, fingerprint, and the facts read from the weights), `gpu_pool` |
| `wanted` | Models the sender was asked for, or asked for itself, that nobody served; replaces its last list | `models[]`: `model_id`, `name`, `fingerprint`, `ollama_tag` |
| `request` | Asks for a reply, at the price agreed | `job_id`, `model_id`, `price`, `nonce`, `request` |
| `fragment` | A piece of a reply, in order; one that is too long is dropped whole | `job_id`, and the piece: `text`, `reasoning`, or a tool call |
| `cancel` | The asker no longer wants the reply | `job_id` |
| `response` | Ends a reply: the engine's usage when all of it was sent, else the reason | `job_id`, then `usage` and `finish_reason`, or `error` |
| `credit` | How much credit the sender would serve the receiver now: its claim, never billed from | `credit` (base units) |
| `receipt_offer` | After a reply that cost something: the provider's signed record of it | `job_id`, `offer` |
| `receipt_signed` | The offer back, signed by the asker too | `job_id`, `receipt` |
| `receipt_summary` | Ids of receipts the sender holds | `ids[]` |
| `receipt_request` | Receipts the receiver named that the sender lacks | `ids[]` |
| `receipt_batch` | The receipts asked for | `receipts[]` |
| `payment_required` | Sent ahead of a refusal for lack of credit: what credit the provider sells, on what terms, and proof that the wallet is its own | `job_id`, `required` (x402), `binding` |
| `payment` | The asker's signed payment for that credit | `payload` (x402) |
| `payment_response` | What became of a payment | `nonce`, `settlement` |
| `payment_query` | Asks what became of a payment whose answer never came | `payer`, `nonce` |
| `cluster` | Between one owner's machines: pair with a code, or start or stop lending memory | `request_id`, `action` (`pair`, `start`, `stop`), then `nonce` and `proof`, or `token` |
| `cluster_reply` | The answer to a `cluster` of the same `request_id` | `request_id`, then `address`, `memory` and `confirm`, or `error` |
| `group_roster` | The members of a private group, as its owner signed them | `roster`: `group_id`, `version`, `members[]`, `signature` |
| `pipeline_progress` | A GPU pool helper's download and load progress, sent to the pool's head | `attempt_id`, `phase`, `start_layer`, `end_layer`, file and byte counts, `bps` |
| `pipeline_cancel` | Tells a helper to stop downloading or loading at once | `attempt_id` |

Tensors for a GPU pool do not travel as messages. They go on separate QUIC streams, each opened
with a 4-byte magic (`PeerNetwork.handleStream`), and model files on the transfer streams
(`src/server/transfer/peer/`).

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [Settings](17-settings.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [Reference](19-reference.md) →
