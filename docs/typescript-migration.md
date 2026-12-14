# TypeScript migration: findings and plan

Status: **phase 2 under way.** The first module, `server/sharing.ts`, is converted and runs as TypeScript on Node and in the desktop app, with no build step.

`npm run typecheck` runs `tsc` (TypeScript 7.0, see [typescript-version.md](typescript-version.md)) over `lib/`, `server/` and `desktop/`, emitting nothing: `.ts` files directly, and JavaScript through `allowJs` and `checkJs`. It is not yet a CI gate.

## 0. Progress

| | Errors (`npm run typecheck`) | Modules in TypeScript |
|---|---|---|
| Phase 1, TypeScript 5.9 | 210 | 0 |
| TypeScript 7.0 | 190 | 0 |
| 18 `new Promise()` hints added (TS2810) | 172 | 1: `server/sharing.ts` |
| Batch 1: small standalone server modules | **172** | 11, all passing `--strict`: `sharing`, `payment-disclosure`, `payment-networks`, `moderation-terms`, `cluster-programs`, `identity-store`, `secret-box`, `remembered-peers`, `engine-paths`, `key-listener`, `loaded-models` |

Batch 1 had no errors of its own, so the count holds; it adds types other modules can now import (`EngineFolders`, `SecretBox`, `PeerAddress`, `PaymentNetwork`, `ClusterError`...). `key-listener` now refuses an address that is none with a plain error rather than failing to destructure `null` (settings refuse such an address first, so this is never reached).

**Test baseline on Windows.** Some tests fail on `main` too and are not caused by the migration: `engine-paths` (4, symlinks need privileges), `server` (2), `security-hardening` (1) and `moderation` (1). Compare a test's failures with `main`'s before blaming a conversion.

**How a module is converted.** `server/sharing.ts` is the pattern:
1. `git mv` the file to `.ts`, so its history follows it.
2. Type its exports, its constructor's inputs as small interfaces (`SharingSettings`, `SharingHost`), and its constants `as const` with a union type derived from them (`SharingStatus`).
3. Import it everywhere by its `.ts` name: code, tests, and the paths `AGENTS.md` and `docs/` give.
4. `npm run typecheck` must not report more errors than before, and the module itself should pass `--strict`.
5. Run its tests, start the CLI node, and start the desktop app.

**Runtime requirements that changed:** Node.js **22.18** or newer (was 22), in `package.json`, `scripts/install.sh` and the docs. Docker (`node:22-slim`) and CI (`node-version: 22`) already resolve to a later 22.x.

## 1. What the checker found

| Mode | Errors | Notes |
|---|---|---|
| Default (`strict: false`), this PR | **210** | 76 of them in `server/pipeline-cluster.js` |
| `--strict` | **4,683** | 2,740 are TS7006 (parameter has implicit `any`) and 634 TS7031 (destructured binding implicit `any`): annotations, not defects |

Default-mode errors by kind:

| Code | Count | Meaning | Typical cause here |
|---|---|---|---|
| TS2339 | 123 | Property does not exist on type | Objects built as `{}` then filled in; reply objects inferred from their first literal |
| TS2345 | 24 | Argument type mismatch | Inferred `never[]`, `null` initialisers |
| TS18047 | 19 | Possibly `null` | Fields initialised to `null` and set later |
| TS2554 | 13 | Wrong argument count | Callbacks stored in `Map`s and tuple tables whose type was inferred from a zero-argument default |
| TS2551 | 6 | Property misspelt? | `next_tree_parents` in `pipeline-cluster.js` |
| other | 25 | | |

**No real bug found among the likeliest candidates.** Every TS2554, TS2551, TS2349 and TS2722 was checked by hand. All are inference artefacts. The suspicious `next_tree_parents` is in fact sent by `workers/pipeline/stage_mlx.py:1542`, so it is a gap in the type the checker guessed, not a typo. Typing the wire replies (phase 2) removes this whole class of error.

Hot spots, in order: `server/pipeline-cluster.js` (76), `server/payments.js` (18), `server/peers.js` (12), `lib/protocol.js` (10), `server/accounting.js` (8).

## 2. Names

The product has been renamed from **Sidecar** to **µSwarm**, but the code still mostly says Sidecar. Occurrences in `server/ lib/ desktop/ public/`:

| Name | In code | In docs, README and skills | Files |
|---|---|---|---|
| `sidecar` / `Sidecar` | 245 | 95 | 63+ |
| `µSwarm` / `uswarm` / `uSwarm` | 63 | 100 | 18+ |
| `pirateface` / `PirateFace` | 209 | 6 | 9 |

These names fall into **four kinds, and they cannot all be renamed the same way:**

1. **Cryptographic domain separators and wire identifiers. Never rename in place.** `'sidecar iroh key'`, `'sidecar nostr key'`, `'sidecar iroh port'`, `'sidecar dht port'`, `'sidecar group tag'`, `'sidecar group announcement key'`, `'sidecar-receipt-v3'`, `'sidecar-wallet-binding-v1'`, `'sidecar-group-roster-v1'`, `'sidecar-wire-v3'`, `'sidecar_v9'`, `'sidecar_announcement'`, `'sidecar-pipeline'`, `'sidecar-tensor'`.
   - The iroh key, Nostr key and UDP ports are **derived from these strings**. Changing one gives every node a new network identity and new ports, invalidates every remembered address and every signed receipt, and splits the network.
   - They can only change together with a protocol version bump, as `sidecar_v9` → `v10` would.
   - Recommendation: keep them, and gather them into one `lib/domains.ts` with a comment that says why.
2. **Public API contract. Keep, or alias with deprecation.**
   - The `sidecar` object on every inference response.
   - The `sidecar` routing field (`sidecar.min_bits_per_weight`).
   - The `SIDECAR_*` environment variables: 32 distinct, against 1 `USWARM_*`.
   - Clients and scripts depend on all of these. Add `uswarm` and `USWARM_*` aliases first, and remove the old names only in a major version.
3. **Stored user data. Rename only with a migration.**
   - 11 `localStorage` keys (`sidecar_conversations`, `sidecar_theme`, ...). Renaming them silently loses every conversation.
   - `ledger.json`'s `unit: "microdollar"` is already handled this way.
   - Read the old key once, write the new one, and delete the old.
4. **Internal identifiers. Free to rename during the conversion.**
   - The `Sidecar` class (`server/sidecar.js`), `startSidecar`, `package.json` `"name": "sidecar"` (the product name is already `uSwarm`), `pirateface.js` (whose routes already have the neutral alias `/api/bt-index/*`), and log prefixes.

Other naming observations:
- `skills/sidecar/SKILL.md` and `skills/uswarm/SKILL.md` both exist. One should go, or point to the other.
- The `/api/pirateface/*` routes duplicate `/api/bt-index/*`. They are marked deprecated in `docs/openapi.yaml`.
- File names are consistently kebab-case, and exports are named, with no default exports. Keep both.

## 3. Components and layout

### Today

```
desktop/   4 files    Electron shell (main, menus, updates, mac-updater)
lib/      25 files    pure functions shared by node and page, served raw to the browser
public/    3 files    the page; app.js is ONE 8,735-line file
server/   63 files    flat, no subfolders
workers/   9 files    Python GPU stage workers (out of scope)
tests/js/ 61 files    node:test, real components
```

**The largest files, which have the most to gain from splitting:**

| File | Lines | Holds |
|---|---|---|
| `public/app.js` | 8,735 | Every view of the page: state, sidebar, models, discover, explore filters, peers, activity, chat, settings, cluster, swarms, API keys |
| `server/pipeline-cluster.js` | 4,031 | Pipeline helper and head, layer splitting, speculative decoding loop, failover |
| `server/pirateface.js` | 2,032 | Magnet index sync, DHT scrape, WebTorrent download and seed |
| `server/sidecar.js` | 1,720 | The facade: about 60 public methods across every feature |
| `server/peers.js` | 1,465 | Catalog, offers, serving, routing, payments flow |
| `server/model-transfer.js` | 1,351 | P2P file transfer |

### Proposed layout

Move files **while** converting each domain, not as a separate big-bang move. That way every move is reviewed alongside its types.

```
src/
  shared/            ← lib/ (still compiled for the browser)
    protocol/        protocol, peer-wire, identity, payment-wire, domains
    economy/         credits, pricing, money, receipts, standing, spot-check
    models/          listings, quantization, model-name, standard-copy
    ui/              conversations, markdown, explore, model-status, model-view, table-sort, activity, html
  node/              ← server/
    app.ts, node.ts (CLI)
    facade/          sidecar.ts split by feature (inference, settings, models, groups, payments, clusters)
    http/            http, openai-api, anthropic-api, api-keys, key-listener
    engines/         engines, detect, engine-paths, loaded-models, managed-engine, starter, starter-data
    models/          model-facts, gguf-header, rad-header, hf-snapshot, hf-hub, hf-download, model-library, licenses, license-terms
    network/         swarm, discovery, dht, remembered-peers, groups, peers, network-memory, wanted, sharing
    economy/         accounting, ledger, receipt-store, receipt-gossip, spot-checks
    payments/        wallet, payments, cashier, sanctions, payment-disclosure, payment-networks, secret-box
    safety/          moderation, moderation-terms
    transfer/        model-transfer, torrent-index (← pirateface)
    cluster/         cluster, cluster-engine, cluster-lending, cluster-tunnel, cluster-programs, owned-program
    pipeline/        pipeline-cluster (split: helper, head, decode-loop, failover), -env, -shards, -tuner, -wire
  desktop/           ← desktop/
  page/              ← public/app.js split by view (state, sidebar, models, discover, peers, activity, chat, settings, cluster, swarms, api-keys)
```

Every move breaks paths that `AGENTS.md`, `docs/` and `STATIC_FILES` in `server/http.js` name. Update them in the same PR as the move.

## 4. Decisions needed before phase 2

1. **Build step.** The page and `lib/` are served to the browser as they are, and there is no build today, by design. Choose one:
   - **(a)** Keep browser-facing code as JavaScript with JSDoc types, checked by `tsc`. No build step.
   - **(b)** Add esbuild for the page only.
   - **(c)** Compile everything to `dist/`.
   (a) is cheapest and keeps the design. (b) is needed before `public/app.js` can become typed modules.
2. **How the node runs TypeScript.** Node 22.18+ strips types natively, so `.ts` files run with no build. The Electron 45 runtime also needs checking. The alternative is compiling `server/` with `tsc`.
3. **Renames.** Agree on the four kinds in section 2 before any rename lands.
4. **CI gate.** Once the 210 default-mode errors are fixed, make `npm run typecheck` a required check, then raise strictness one directory at a time.

## 5. Phases

| Phase | Work | Estimate |
|---|---|---|
| 1 ✅ | `tsconfig`, `checkJs`, `npm run typecheck`, this survey | done |
| 2 | Type `lib/protocol`, wire messages, receipts and credits (`.d.ts` or `.ts`), then fix the 210 errors and add the CI gate | ~1–1.5 weeks |
| 3 | Convert `server/` domain by domain into the new layout, smallest first, ending with `peers`, the `sidecar` facade and `pipeline-cluster` | 2–4 weeks |
| 4 | `desktop/`, then split and type `public/app.js` (needs the build-step decision) | ~1–1.5 weeks |
| 5 | Tests to TypeScript (optional; they can stay JavaScript) | 1–2 weeks |
