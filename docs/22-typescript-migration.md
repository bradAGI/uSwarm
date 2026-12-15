# TypeScript migration: findings and plan

Status: **complete. Every file of the repository is TypeScript** (306 `.ts`/`.mts` files: `server/`, `desktop/`, `lib/`, `public/` and `tests/`), and `npm run typecheck` reports **zero errors** over all of them; CI runs it on every push and pull request. There is no build step: Node and Electron strip types at run time, and the node strips them from the page's files as it serves them (`src/server/http/read-page-file.ts`). The only JavaScript left is the two three-line launchers in `tests/support/cluster/bin/` (programs found by name on PATH must be extensionless, and Node strips types only from `.ts`); their code is in `tests/support/cluster/stand-ins/`.

`npm run typecheck` runs `tsc` (TypeScript 7.0, see [23-typescript-version.md](23-typescript-version.md)) over `lib/`, `server/` and `desktop/`, emitting nothing: `.ts` files directly, and JavaScript through `allowJs` and `checkJs`. It is not yet a CI gate.

## 0. Progress

| | Errors (`npm run typecheck`) | Modules in TypeScript |
|---|---|---|
| Phase 1, TypeScript 5.9 | 210 | 0 |
| TypeScript 7.0 | 190 | 0 |
| 18 `new Promise()` hints added (TS2810) | 172 | 1: `src/server/network/sharing-gate.ts` |
| Batch 1: small standalone server modules | 172 | 11, all passing `--strict`: `sharing`, `payment-disclosure`, `payment-networks`, `moderation-terms`, `cluster-programs`, `load-or-create-identity`, `secret-box`, `remembered-peers`, `engine-paths`, `key-listener`, `loaded-models` |
| Oversized files split (transfer, facade, peer network, pipeline) | 124 | 11 |
| Every file of `server/`, `desktop/`, `lib/` renamed to `.ts` (164 files) | 421 | 175 |
| `new Promise()` JSDoc hints replaced by `new Promise<void>()` | 404 | 175 |
| `public/` (57 files, split into `node-api/`, `store/`, `views/`) made TypeScript and included | 1,081 | 232 |
| Types fixed area by area (pipeline, page, network/economy/payments/HTTP, models/engines/transfer/desktop) | 0 outside tests | 232 |
| Tests made TypeScript (73 files) and included in the type check | 789 | 305 |
| Test types fixed; optional arguments typed in the application; stand-ins moved to `.ts` | **0** | 306 |

Batch 1 had no errors of its own, so the count holds; it adds types other modules can now import (`EngineFolders`, `SecretBox`, `PeerAddress`, `PaymentNetwork`, `ClusterError`...). `key-listener` now refuses an address that is none with a plain error rather than failing to destructure `null` (settings refuse such an address first, so this is never reached).

**Test baseline on Windows.** Some tests fail on `main` too and are not caused by the migration: `engine-paths` (4, symlinks need privileges), `server` (2), `security-hardening` (1) and `moderation` (1). Compare a test's failures with `main`'s before blaming a conversion.

The count rose when the files became TypeScript: a `.ts` file must declare the fields a class assigns and the shape of an object built up property by property, which JavaScript checking let pass. Most of the 404 are those two kinds (TS2339).

**How a module is converted.** `src/server/network/sharing-gate.ts` is the pattern:
1. `git mv` the file to `.ts`, so its history follows it.
2. Type its exports, its constructor's inputs as small interfaces (`SharingSettings`, `SharingHost`), and its constants `as const` with a union type derived from them (`SharingStatus`).
3. Import it everywhere by its `.ts` name: code, tests, and the paths `AGENTS.md` and `docs/` give.
4. `npm run typecheck` must not report more errors than before, and the module itself should pass `--strict`.
5. Run its tests, start the CLI node, and start the desktop app.

**Runtime requirements that changed:** Node.js **22.18** or newer (was 22), in `package.json`, `scripts/install.sh` and the docs. Docker (`node:22-slim`) and CI (`node-version: 22`) already resolve to a later 22.x.

## 1. What the checker found

| Mode | Errors | Notes |
|---|---|---|
| Default (`strict: false`), this PR | **210** | 76 of them in `src/server/pipeline/pipeline-cluster.ts` |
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

Hot spots, in order: `src/server/pipeline/pipeline-cluster.ts` (76), the payments core (18; since split into `payment-provider.ts`, `payment-buyer.ts`, `payment-journal.ts` and `chain.ts`), `src/server/network/peer-network.ts` (12), `src/shared/protocol/protocol.ts` (10), `src/server/economy/accounting.ts` (8).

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
   - Recommendation: keep them, and gather them into one `src/shared/domains.ts` with a comment that says why.
2. **Public API contract. Keep, or alias with deprecation.**
   - The `sidecar` object on every inference response.
   - The `sidecar` routing field (`sidecar.min_bits_per_weight`).
   - The `SIDECAR_*` environment variables: 32 distinct, against 1 `USWARM_*`.
   - Clients and scripts depend on all of these. Add `uswarm` and `USWARM_*` aliases first, and remove the old names only in a major version.
3. **Stored user data. Rename only with a migration.**
   - 11 `localStorage` keys (`sidecar_conversations`, `sidecar_theme`, ...). Renaming them silently loses every conversation.
   - `ledger.json`'s `unit: "microdollar"` is already handled this way.
   - Read the old key once, write the new one, and delete the old.
4. **Internal identifiers. Renamed (done).**
   - The facade class `Sidecar` is now `NodeFacade` (`src/server/facade/node-facade.ts`), and `startSidecar` is `startApp` (`src/server/app.ts`).
   - `PirateFaceManager` is `TorrentIndex` (`src/server/transfer/torrent/torrent-index.ts`). Its routes keep the alias `/api/bt-index/*` beside the deprecated `/api/pirateface/*`.
   - The package `name` is `uswarm`. The desktop app keeps using `%APPDATA%/sidecar` (or the platform's equivalent) when that folder exists and the new one holds no identity, so no identity, ledger or chat is lost. This covers running from source and packaged builds whose `app.asar` still named the package `sidecar` (`keepLegacyDataFolder`, `src/desktop/lifecycle/process-setup.ts`).
   - Product text that still says Sidecar (user agents, messages, the payment disclosure) is left for a branding change: the disclosure is versioned, and changing its text asks every owner to accept it again.

Other naming observations:
- The stale `skills/sidecar/` copy is removed; `skills/uswarm/SKILL.md` is the agent skill.
- The `/api/pirateface/*` routes duplicate `/api/bt-index/*`. They are marked deprecated in `docs/openapi.yaml`.

## 3. Layout and conventions

### Conventions (in force)

1. **Folders by domain.** Every server file lives in the folder of what it is about; only the two entry points (`app.js`, `cli.js`) sit at the top of `server/`.
2. **A file is named after its main export**, in kebab-case: `PeerNetwork` is in `peer-network.js`, `SharingGate` in `sharing-gate.ts`, `TorrentIndex` in `torrent-index.js`. A module of related functions is named for its topic (`hf-snapshot.js`, `pipeline-wire.js`).
3. **Classes are named for what they are**, not for a brand or a role suffix: `NodeFacade`, `ClusterLending`, `PipelineTuner`.
4. **Every error class ends in `Error`**: `InvalidSettingsError`, `PeerUnavailableError`, `WrongChainError`.
5. **Exports are named**, never default.
6. **A test file is named after the module it tests** (`tests/server/network/sharing-gate.test.ts`). Fake engines are in `tests/support/engines/`, other test servers in `tests/support/`.
7. **Strings that cross the wire or derive keys never change with a rename** (section 2, kind 1).

### Layout (done)

```
src/
  server/            the node
    app.ts, cli.ts   wiring (startApp) and the uswarm command's entry point
    cli/             the uswarm commands, their options, banner and node client
    config/          settings-store, secret-box
    facade/          node-facade (NodeFacade: what the HTTP layer calls), services/
    http/            http-server, read-page-file, control-access, openai-api, anthropic-api, api-keys, key-listener
    engines/         engine, engine-registry, engine-detection, engine-paths, loaded-models, managed-engine, starter
    models/          model-facts, model-library, local-models, gguf-header, rad-header, hf-download, hf-hub, hf-snapshot, licenses
    network/         swarm, discovery, dht, peer-network (+ peer-server, peer-asker, model-offers...), groups, sharing-gate
    economy/         accounting, ledger, receipt-store, receipt-gossip, spot-checks
    payments/        wallet, payment-provider, payment-buyer, payment-journal, chain, cashier, denylist (+ ofac-snapshot.txt), payment-disclosure, payment-networks
    safety/          moderation, moderation-terms
    transfer/        model-transfers (+ peer/), torrent/ (torrent-index and its parts), file-safety
    cluster/         cluster, cluster-engine, cluster-lending, cluster-tunnel, cluster-programs, cluster-error
    pipeline/        pipeline-cluster (+ cluster/), pipeline-env, pipeline-shards, pipeline-tuner, pipeline-wire, ephemeral-tls
    system/          owned-program, path-picker, loopback, release-download, find-binary
  shared/            used by the node and, where STATIC_FILES lists a file, the page (served at /shared/...)
    protocol/        protocol, inference-request, peer-wire, payment-wire, identity, sse*
    economy/         credits, pricing, receipts, standing, spot-check, provider-score, money*, activity*
    models/          listings*, quantization*, model-name*, standard-copy*, model-status*
    ui/              conversations*, explore*, html*, markdown*, model-view*, table-sort*
  desktop/           main.ts (composition root), lifecycle/, window/, system/, menus/, updates/
  page/              index.html, app.ts, boot.ts, node-api/, store/, views/, icons/, images/ (README.md)
tests/               mirrors src/
  shared/            {protocol,economy,models,ui}/
  server/            <domain>/ as in src/server, core.test.ts, node.test.ts (a whole node)
  desktop/           the desktop app through Playwright, its updates
  regressions/       audit-fixes, qa-fixes, security-hardening
  fuzz/              everything a stranger can send
  packaging/         the installer parses and copies what the desktop app ships of the node
  docker/            install/, starter/ (npm run test:install, test:starter)
  support/           helpers, fixture writers, a Nostr relay, engines/ (fake engines), cluster/ (bin/, stand-ins/)
  models/            fetch-models.ts, models.json (pinned real models)
  fixtures/
workers/pipeline/    Python GPU stage workers
```
`*` = served to the browser (`STATIC_FILES` in `src/server/http/http-server.ts`), at `/shared/` and the rest of its path: `/shared/ui/markdown.ts`. Those stay JavaScript.

### Still to split

| File | Lines | Holds |
|---|---|---|
| `src/page/app.js` | 8,735 | Every view of the page: state, sidebar, models, discover, explore filters, peers, activity, chat, settings, cluster, swarms, API keys |
| `src/server/pipeline/pipeline-cluster.ts` | 4,031 | Pipeline helper and head, layer splitting, speculative decoding loop, failover, and an unrelated `ThinkingStreamParser` |
| `src/server/transfer/torrent/torrent-index.ts` | 2,032 | Magnet index sync, DHT scrape, WebTorrent download and seed |
| `src/server/facade/node-facade.ts` | 1,720 | About 60 public methods across every feature; to split by feature (inference, settings, models, groups, payments, clusters) |
| `src/server/network/peer-network.ts` | 1,465 | Catalog, offers, serving, routing, payments flow |
| `src/server/transfer/model-transfers.ts` | 1,351 | P2P file transfer |

## 4. Decisions

1. **Build step for the page: open.** The page and the served `lib/` files run in the browser with no build. Either they stay JavaScript with JSDoc types, checked by `tsc` (no build), or esbuild bundles the page, which `src/page/app.js` needs before it can become typed modules.
2. **How the node runs TypeScript: decided.** Node 22.18+ and Electron 45 strip types; there is no build for `server/` or `desktop/` ([23-typescript-version.md](23-typescript-version.md)).
3. **Renames: decided and done** (section 2).
4. **CI gate: open.** Once the default-mode errors are fixed, make `npm run typecheck` a required check, then raise strictness one folder at a time.

## 5. Phases

| Phase | Work | Estimate |
|---|---|---|
| 1 ✅ | `tsconfig`, `checkJs`, `npm run typecheck`, this survey | done |
| 2 | Type `src/shared/protocol`, wire messages, receipts and credits (`.d.ts` or `.ts`), then fix the 210 errors and add the CI gate | ~1–1.5 weeks |
| 3 | Convert `server/` domain by domain into the new layout, smallest first, ending with `peers`, the `sidecar` facade and `pipeline-cluster` | 2–4 weeks |
| 4 | `desktop/`, then split and type `src/page/app.js` (needs the build-step decision) | ~1–1.5 weeks |
| 5 | Tests to TypeScript (optional; they can stay JavaScript) | 1–2 weeks |

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [Architecture and patterns](21-architecture.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [TypeScript version and references](23-typescript-version.md) →
