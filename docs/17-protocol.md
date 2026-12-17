# The peer protocol

Every name on this page crosses the wire: the ALPN, the frame and message `type`s, their fields and
the refusal texts. None of them may change within a protocol name. A new field or message is added
beside the old ones.

## Compatibility

The protocol is `uswarm_v1`. It replaced the protocol µSwarm spoke under its earlier name, and the
two do not talk to each other: a `uswarm_v1` node neither dials nor accepts a node of the earlier
version, and neither finds the other on Nostr or the DHT, whose tags and topics are derived from the
protocol name. Every label keys are derived from changed with it, so the same identity (the same
peer id) has a new iroh key, a new Nostr key and new UDP ports, and addresses remembered from the
earlier version are not reached. Receipts are version 4, signed as `uswarm-receipt-v1`; a node drops
the receipts of earlier versions when it opens `receipts.jsonl`. Group invites and rosters are signed
under `uswarm-group-roster-v1`: a group this node owns is signed again when the node starts (its
members need a new invite), and a group joined under the earlier version is left.

## Transport

Nodes talk over iroh QUIC connections, on the ALPN `uswarm_v1`. On each connection they exchange
JSON frames over one stream. Each frame is preceded by its length as 4 bytes, big-endian, and is at
most `MAX_FRAME_BYTES` (8 MiB), so frames arrive whole and in order. The code is in
`src/shared/protocol/`:

- `protocol.ts`: the limits, the refusal texts and a normalizer per message (`MESSAGES`).
- `inference-request.ts`: the inference request a `request` message carries, the same shape every
  API route builds, with its limits.
- `wire-session.ts`: the session that signs and checks frames.

How nodes find each other's addresses is in [The network](08-network.md). Its wire strings are
contracts too: the NIP-78 announcement (Nostr kind 30078, tagged `uswarm_v1`), the DHT topic (the
SHA-1 of a channel's tag, `uswarm_v1` for the public network), and the `uswarm_announcement` KRPC
query on the DHT socket.

## Frames

| Frame | Sent | Fields |
|---|---|---|
| `hello` | First, unsigned, by both sides | `public_key` (the sender's P-256 key), `nonce` (what the other side must sign over) |
| `signed` | Every frame after `hello` | `payload` (a message, as JSON), `seq` (counts up from 1), `signature` (over the payload, the other side's nonce, both endpoint ids and `seq`) |

## Handshake

Each side first sends a signed `{"type":"auth"}`, which proves it holds the key its `hello` named.
No message is accepted before that. The peer id is derived from the key, so a peer cannot claim
another's id.

## Messages

A receiver passes every message through its normalizer. The normalizer keeps only the fields
below, cuts each to its bound, and drops a message it cannot read. All a message says is the
sender's claim.

### Discovery and catalog

| Message | What it says | Fields |
|---|---|---|
| `announce` | The sender's nickname | `nickname` |
| `peers` | Peers the sender is connected to, for the receiver to dial | `peers[]`: `peer_id`, `address` |
| `catalog` | The models the sender serves, at its posted prices, and its GPU Pool if it lends one or has an open split waiting for GPUs | `models[]` (see `catalogModel`: `model_id`, `name`, `price`, `fingerprint`, the facts read from the weights, and claims such as `license`, `capabilities`, `sampling`, `loaded`, `ollama_tag`, `downloadable`, `source_stated`), `gpu_pool` (see `normalizeGpuPool`, including optional `seeking: { model, needed_gb, have_gb }`) |
| `wanted` | Models the sender was asked for, or asked for itself, that nobody served; replaces its last list | `models[]`: `model_id`, `name`, `fingerprint`, `ollama_tag` |

### Inference

| Message | What it says | Fields |
|---|---|---|
| `request` | Asks for a reply, at the price agreed | `job_id`, `model_id`, `price`, `nonce`, `request` |
| `fragment` | A piece of a reply, in order; one that is too long is dropped whole | `job_id`, and one piece: `text`, `reasoning`, `tool_call` (`index`, `id`, `name`, `arguments`) or `embedding` (`index`, `vector`) |
| `cancel` | The asker no longer wants the reply | `job_id` |
| `response` | Ends a reply: the engine's usage when all of it was sent, else the reason | `job_id`, then `usage` and `finish_reason` (`stop`, `length`, `tool_calls`), or `error` |

### Credit and receipts

| Message | What it says | Fields |
|---|---|---|
| `credit` | What the sender would serve the receiver now, for models that are not sold: its credit line less what requests in flight hold. A claim, never billed from | `credit` (base units) |
| `receipt_offer` | After a reply that cost something: the provider's signed record of it | `job_id`, `offer` |
| `receipt_signed` | The offer back, signed by the asker too | `job_id`, `receipt` |
| `receipt_summary` | Ids of receipts the sender holds | `ids[]` |
| `receipt_request` | Receipts the receiver named that the sender lacks | `ids[]` |
| `receipt_batch` | The receipts asked for | `receipts[]` |

A billed reply ends in this order: `response`, then `receipt_offer`, then `receipt_signed`.

### Clusters, groups and GPU Pools

| Message | What it says | Fields |
|---|---|---|
| `cluster` | Between one owner's machines: pair with a code, or start or stop lending memory | `request_id`, `action` (`pair`, `start`, `stop`), then `nonce` and `proof`, or `token` |
| `cluster_reply` | The answer to a `cluster` of the same `request_id` | `request_id`, then `address`, `memory` and `confirm`, or `error` |
| `group_roster` | The members of a private group, as its owner signed them | `roster`: `group_id`, `version`, `members[]`, `signature` |
| `pipeline_progress` | A GPU Pool helper's download and load progress, sent to the pool's head | `attempt_id`, `phase`, `start_layer`, `end_layer`, file and byte counts, `bps` |
| `pipeline_cancel` | Tells a helper to stop downloading or loading at once | `attempt_id` |

## Refusal texts

A provider ends a request it will not serve with a `response` whose `error` is one of these texts.
The asker matches them verbatim (`REFUSALS` in `src/server/network/peer-errors.ts`).

| Constant | Text | What the asker does |
|---|---|---|
| `BUSY_REFUSAL` | Serving as many peer requests as this node allows at once | Tries the next provider; 503 if none answers |
| `CREDIT_REFUSAL` | This request could take your balance below the credit limit | Tries the next provider; else 502 `insufficient_credit` |
| `PRICE_REFUSAL` | This model no longer costs what the request offers | Asks again at the price of the new catalog, which the provider sends first; not a failure |
| `UNMETERED_REFUSAL` | The inference server did not report token usage | Nothing is billed on either side |
| `COUNTERSIGN_REFUSAL` | This node stopped serving you because receipts it offered you came back unsigned | Tries the next provider; the refusal lasts until the provider restarts |
| `CONTENT_REFUSAL` | This node declined the request after checking its content | Tries the next provider; not a failure; 422 if every provider declined |
| `CAPABILITY_REFUSAL` | This node cannot do what the request needs with this model | Tries the next provider; not a failure; 400 if none can |
| `IMAGES_REFUSAL` | This node does not take images from peers | As `CAPABILITY_REFUSAL` |

## Limits

| Limit | Value | Past it |
|---|---|---|
| Frame (`MAX_FRAME_BYTES`) | 8 MiB | The connection is closed |
| Piece of a `fragment` (`MAX_FRAGMENT_LENGTH`) | 16,384 characters | The fragment is dropped whole |
| Models in a `catalog` | 500 | The rest are cut |
| Nickname (`MAX_NICKNAME_LENGTH`) | 24 characters | Cut |
| Peers in a `peers` message (`MAX_EXCHANGED_PEERS`) | 16 | The rest are cut |
| Models in a `wanted` message (`MAX_WANTED_MODELS`) | 32 | Refused whole |
| Ids in `receipt_summary` or `receipt_request` (`MAX_RECEIPT_IDS`) | 512 | Refused whole |
| Receipts in a `receipt_batch` (`MAX_RECEIPTS_PER_MESSAGE`) | 64 | Refused whole |
| Members of a group roster (`MAX_GROUP_MEMBERS`) | 256 | Refused |
| `error` in a `response` or `cluster_reply` | 512 characters | Cut |
| The inference request | See [the API's limits](06-api.md#limits) | Refused |

Fingerprints (`FINGERPRINT_KINDS`) name a model's exact weights in one of three forms:

| Kind | Value |
|---|---|
| `sha256` | The SHA-256 of the one file that holds the weights, 64 hex characters |
| `sha256-parts` | For a model split over several files, the SHA-256 of their SHA-256s, one per line |
| `hf-revision` | A Hugging Face repository in lowercase, `@`, and the 40-hex commit it was downloaded at |

A catalog's `capabilities` are drawn from `CAPABILITIES`: `chat`, `completions`, `embeddings`,
`tools`, `images`, `thinking` (the model reasons apart from its answer, so a chat may ask it not to;
no request needs it). Its `sampling` lists the sampling fields the provider's engine honors, drawn
from `SAMPLING_PARAMETERS`: `temperature`, `top_p`, `frequency_penalty`, `presence_penalty`, `seed`,
`stop`. A receiver drops names it does not know, so an older node reads `thinking` as absent, and
an entry without `sampling`, from an older node, honors none. The network model shows `thinking`
when any provider claims it, like the other capabilities, and only the sampling every provider claims.

## Streams

Other traffic runs on separate QUIC streams of the same connection, told apart by their first
bytes (`PeerNetwork.handleStream`):

- GPU Pool tensors: streams opened with the 4-byte magic `SP01`; co-op chat streams with `SP02`
  (`src/server/pipeline/pipeline-wire.ts`).
- Model files (`src/server/transfer/peer/transfer-protocol.ts`): one request of a 4-byte
  big-endian length and JSON (at most 4 KiB), answered by a status byte (0 ok, 1 error), a 4-byte
  length and the body.

In the node, `PeerNetwork.handle(type, handler)` and every `send` take only `PeerMessage<'type'>`,
the type of a message as its normalizer accepts it.

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [Settings](16-settings.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [Reference](18-reference.md) →
