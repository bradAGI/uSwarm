# Architecture and patterns

This page names the patterns µSwarm follows, so that each part of the code can be looked up
against a well-known description. It also gives the plan that brings the code the rest of the
way, maps the page's screens, and maps every file under `src/` to its layer, its pattern and the
change it still needs.
IDs such as SDK-2 or API-8 are the labels of a gap report of December 2026 that is not in the
repository; they are kept only so that the commits that cite them can be found. F0 to B5 are the
phases below.

## Pattern catalogue

Status: **In use** (the code follows it), **Partly** (some of the code does), **Planned** (a phase
below adopts it).

### How the code is put together

| Pattern | Where it applies here | Status |
|---|---|---|
| [Hexagonal architecture (ports and adapters)](https://alistair.cockburn.us/hexagonal-architecture/) | The core (`facade/`, the domain folders, `src/shared/`) knows nothing of HTTP, the terminal or Electron; `http/`, `cli/` and `src/desktop/` drive it, and `engines/`, `network/`, `payments/` adapters are driven by it | In use |
| [Composition root](https://blog.ploeh.dk/2011/07/28/CompositionRoot/) | Objects are wired in one place: `src/server/app.ts`, `src/desktop/main.ts`, `src/page/app.ts` | In use |
| [Functional core, imperative shell](https://www.destroyallsoftware.com/screencasts/catalog/functional-core-imperative-shell) | Billing, pricing, standing, listings and the protocol's checks are pure functions in `src/shared/`; I/O lives around them | In use |
| [Facade](https://refactoring.guru/design-patterns/facade) | `NodeFacade` is the one door every adapter uses | In use |
| [Anti-corruption layer](https://learn.microsoft.com/en-us/azure/architecture/patterns/anti-corruption-layer) | `openai-api.ts` and `anthropic-api.ts` translate each vendor's shape into the node's one request shape and back | In use |
| [Mediator](https://refactoring.guru/design-patterns/mediator) | `PeerNetwork` coordinates sessions, offers, requests, payments and gossip | In use |
| [Repository](https://martinfowler.com/eaaCatalog/repository.html) | `SettingsStore`, `Ledger`, `ReceiptStore`, `ApiKeys`, `NetworkMemory`, `Groups`; the page's `storage.ts` | In use |
| [Adapter](https://refactoring.guru/design-patterns/adapter) and [Gateway](https://martinfowler.com/articles/gateway-pattern.html) | Engines, Hugging Face, iroh, the DHT, Nostr, x402, the OS keychain | In use |
| [Policy / Strategy](https://refactoring.guru/design-patterns/strategy) | `licenses.ts`, `sharing-gate.ts`, `moderation.ts`, `denylist.ts`, the provider ranking | In use |
| [Command](https://refactoring.guru/design-patterns/command) | CLI commands (`cli-commands.ts`), desktop menu items | In use |
| [Observer](https://refactoring.guru/design-patterns/observer) | `changed` events from the stores up to `NodeFacade` and the page | In use, with typed events beside `changed` (B5) |
| [Registry](https://martinfowler.com/eaaCatalog/registry.html) | `EngineRegistry` | In use |

### Data, contracts and errors

| Pattern | Where it applies here | Status |
|---|---|---|
| [Parse, don't validate](https://lexi-lambda.github.io/blog/2019/11/05/parse-don-t-validate/) | Every message, request and receipt from outside is normalized into a typed value at the boundary (`protocol.ts`, `PeerMessage`) | In use |
| [Contract-first API](https://learn.openapis.org/) with [contract tests](https://martinfowler.com/bliki/ContractTest.html) | `docs/openapi.yaml`, its lint and quality tests, and `api-contract.test.ts` holding real answers to it | In use |
| Generated client | `src/shared/protocol/api-client.ts`, written from `openapi.yaml` by `scripts/generate-api-client.ts` and committed; a test fails while the two differ | In use |
| [RFC 9457 Problem Details](https://www.rfc-editor.org/rfc/rfc9457) | One error body for the node's own `/api/*` routes, with a stable `code`; `/v1/*` keeps OpenAI's and Anthropic's shapes | In use |
| Typed error hierarchy | One `UswarmError` base with `status`, `code` and `details`, which every error class extends | In use |
| [Idempotent receiver](https://www.enterpriseintegrationpatterns.com/patterns/messaging/IdempotentReceiver.html) | A repeated payment or payment query is answered from the journal, so settlement is credited once | In use |
| Append-only log | `receipts.jsonl` and the payment journal | In use |
| Atomic write (write, then rename) | `NetworkMemory` and the stores that save through a rename | Partly |
| [Optimistic concurrency](https://martinfowler.com/eaaCatalog/optimisticOfflineLock.html) | `If-Match` on `PUT /api/settings` (API-10) | Planned |

### Resilience

| Pattern | Where it applies here | Status |
|---|---|---|
| [Retry with exponential backoff](https://learn.microsoft.com/en-us/azure/architecture/patterns/retry) | Hugging Face lookups, asking engines their capabilities again (`ASK_AGAIN_MS` doubling) | In use |
| [Circuit breaker](https://martinfowler.com/bliki/CircuitBreaker.html) | A provider that failed cools down before it is asked again (`afterFailure`) | In use |
| [Rate limiting (token bucket)](https://en.wikipedia.org/wiki/Token_bucket) | API keys per minute and per day, receipt gossip | In use |
| [Bulkhead](https://learn.microsoft.com/en-us/azure/architecture/patterns/bulkhead) | `max_concurrent` caps the peer requests served at once | In use |
| Timeouts on every outside call | Engines, peers, Hugging Face, the chain | In use |
| Graceful shutdown | SIGINT and SIGTERM close the node, its children and its files | In use |
| [Health endpoints](https://microservices.io/patterns/observability/health-check-api.html) | `GET /healthz` (alive) and `GET /readyz` (ready to serve) | In use |

### Security

| Pattern | Where it applies here | Status |
|---|---|---|
| [Defense in depth](https://csrc.nist.gov/glossary/term/defense_in_depth) | Host check, origin check, JSON-only bodies, the control token, CSP | In use |
| [Output encoding](https://cheatsheetseries.owasp.org/cheatsheets/Cross_Site_Scripting_Prevention_Cheat_Sheet.html) | `esc()` on every value written into HTML | In use; numbers and labels too |
| [Content Security Policy](https://developer.mozilla.org/en-US/docs/Web/HTTP/CSP) | The page's CSP allows only its own scripts | In use |
| [Trusted Types](https://developer.mozilla.org/en-US/docs/Web/API/Trusted_Types_API) | The browser refuses any HTML string that did not pass the one escaping policy | In use (F6): `require-trusted-types-for 'script'; trusted-types uswarm`, the policy in `components/dom.ts` |
| Secrets never on a command line | Engine keys and the control token come from the environment | In use |
| Constant-time comparison | API keys and the control token | In use |

### Observability

| Pattern | Where it applies here | Status |
|---|---|---|
| [Structured logging](https://12factor.net/logs) | Levels and JSON lines instead of `console` text | In use |
| [Correlation id](https://microservices.io/patterns/observability/distributed-tracing.html) | `x-request-id` in replies, errors and logs | In use |
| [OpenTelemetry semantic conventions](https://opentelemetry.io/docs/specs/semconv/) | Names for `/metrics` and later traces | In use (B5) |

### Front end

| Pattern | Where it applies here | Status |
|---|---|---|
| [Unidirectional data flow (Flux)](https://facebookarchive.github.io/flux/docs/in-depth-overview) | node-api → store → views; views never fetch (`src/page/README.md`) | In use |
| [Feature-Sliced Design](https://feature-sliced.design/) | Layers that import only downward; `src/page/components/` is its `shared/ui` | In use |
| [WAI-ARIA Authoring Practices](https://www.w3.org/WAI/ARIA/apg/patterns/) | One component per widget pattern (below) | In use (F3) |
| [Container and presentational split](https://www.patterns.dev/react/presentational-container-pattern/) | A component renders HTML from its inputs; wiring events and state lives in the view | In use (F4): every view draws its controls through the components |
| [Design tokens](https://design-tokens.github.io/community-group/format/) | Every color, size and space is a CSS custom property in `styles/tokens.css` | In use (colors and font sizes; spacing used by new rules) |
| [CSS cascade layers](https://developer.mozilla.org/en-US/docs/Web/CSS/@layer) | `@layer tokens, base, components, views` decides which rule wins | In use |
| [BEM naming](https://getbem.com/naming/) | `block__element--modifier` classes for every component | In use for new classes (`settings-card__title`, `setting-row--stacked`, `btn-row`); older names change with their component |
| [Event delegation](https://javascript.info/event-delegation) | One listener per view root instead of rebinding `onclick` after each render | In use (F4); a dialog's controls answer through `actions` in `components/dialog.ts` |

### Tests

| Pattern | Where it applies here | Status |
|---|---|---|
| [Testing trophy](https://kentcdodds.com/blog/the-testing-trophy-and-testing-classifications) | Most tests run real nodes and engines; fast unit tests for pure functions and components | In use |
| [Fakes at the boundary](https://martinfowler.com/articles/mocksArentStubs.html) | Real HTTP fake engines (`tests/support/engines/`, among them `gguf-engine.ts` standing in for llama-server), a hub replay server, the relay's in-memory store | In use (X-2) |
| [Fuzz and property testing](https://en.wikipedia.org/wiki/Fuzzing) | `tests/fuzz/` feeds every boundary random and mutated input | In use |
| Contract tests | `api-contract.test.ts`, `openapi-quality.test.ts`, `protocol-docs.test.ts` | In use |

## Target structure for the page

### Components (`src/page/components/`)

Each file implements one documented pattern, links it in its header, escapes every value it
writes, and has its own stylesheet and tests.

| Component | Pattern | Replaces |
|---|---|---|
| `button.ts` | [Button](https://www.w3.org/WAI/ARIA/apg/patterns/button/) | Hand-written `.btn` markup across the views |
| `dialog.ts`, `confirm-dialog.ts` | [Dialog (modal)](https://www.w3.org/WAI/ARIA/apg/patterns/dialog-modal/), [Alert dialog](https://www.w3.org/WAI/ARIA/apg/patterns/alertdialog/) | `views/shell/dialogs.ts`, `confirm()` in `row-menu.ts`, the confirmation in `settings/payments.ts` |
| `context-menu.ts` | [Menu button](https://www.w3.org/WAI/ARIA/apg/patterns/menu-button/) | 5 copies of menu positioning: `row-menu.ts`, `pool-controls.ts`, `model-table.ts`, `peers-view.ts`, `models/network-filters.ts` |
| `tabs.ts` | [Tabs](https://www.w3.org/WAI/ARIA/apg/patterns/tabs/) | The tab half of `components/controls.ts`; 7 tab lists, 3 without `tabpanel` roles |
| `splitter.ts` | [Window splitter](https://www.w3.org/WAI/ARIA/apg/patterns/windowsplitter/) | The splitter half of `components/controls.ts` |
| `data-table.ts` | [Table](https://www.w3.org/WAI/ARIA/apg/patterns/table/), [sortable](https://www.w3.org/WAI/ARIA/apg/patterns/table/examples/sortable-table/) | `components/tables.ts`, `resizable-tables.ts`, and the header copies in `model-table.ts` and `peers-view.ts` |
| `switch.ts` | [Switch](https://www.w3.org/WAI/ARIA/apg/patterns/switch/) | On/off settings written as checkboxes |
| `disclosure.ts` | [Disclosure](https://www.w3.org/WAI/ARIA/apg/patterns/disclosure/) | The styled `<details>` blocks in `index.html` |
| `state-chip.ts`, `badge.ts` | Status chip, badge | Inline `.state[data-tone]` chips; `.badge` markup (styled in `styles/components/chips.css`) |
| `alert-strip.ts`, `toast.ts` | [Alert](https://www.w3.org/WAI/ARIA/apg/patterns/alert/) | The alert strips of `models-view.ts`, `discover-list.ts`, `peers-view.ts`; status messages |
| `empty-state.ts` | Empty state | 23 `<p class="empty">` blocks |
| `download-strip.ts` | Progress (`role=progressbar`) | The copies in `discover-detail.ts` and `model-pane.ts` |
| `copy-button.ts` | Button | `components/clipboard.ts`, 19 `data-copy` uses |
| `tooltip.ts` | [Tooltip](https://www.w3.org/WAI/ARIA/apg/patterns/tooltip/) | the browser's `title` on controls: every control's `data-tip`, one shared bubble |
| `form-field.ts` | Labeled input | Inputs whose labels are written by hand in each settings view |
| `dom.ts` | Render helpers | Already here |

### Styles (`src/page/styles/`)

| File | Holds |
|---|---|
| `tokens.css` | Every color (light and dark, with `light-dark()`), a spacing scale and a type scale, `--warn` included |
| `base.css` | Element defaults, layout, the page shell |
| `components/<name>.css` | One stylesheet per component, in `@layer components` |
| `views/<name>.css` | What a single view still needs, in `@layer views`; `layout.css` last, for the narrow window |

The `<style>` block that was in `index.html` and its 43 inline `style` attributes, plus the fixed
ones in the views, are in these files, each with its line in `STATIC_FILES` and its `<link>` in
`index.html` (`src/page/README.md` lists them). No `style` attribute remains: a width or offset
computed from data (progress bars, piece maps, column widths) is set through the CSSOM
(`style.setProperty`, `components/computed-styles.ts`), so `style-src` is `'self'` alone (F6).

## Target structure for the server

The server keeps its folders by domain (package by feature), each holding its own adapters and
rules. What changed is what every domain shares, and the HTTP adapter, which held all 54 routes of
the control listener in one 679-line file. Every row below is now in place.

| Where | Holds | Phase |
|---|---|---|
| `src/server/core/uswarm-error.ts` | The base error: `status`, a stable `code`, `details`; every error class extends it (32 in `src/server`) | B2 |
| `src/server/core/error-codes.ts` | Every stable error code, in one list that `openapi.yaml` mirrors | B2 |
| `src/server/core/logger.ts` | An injectable logger with levels and JSON lines, which replaced 113 bare `console` calls | B4 |
| `src/server/core/request-id.ts` | `x-request-id`, accepted or made, returned and logged | B4 |
| `src/server/http/http-server.ts` | The server, its guards and the error mapper only (under 250 lines) | B2 |
| `src/server/http/routes/<tag>-routes.ts` | One file of routes per OpenAPI tag: activity, anthropic, api-keys, bittorrent, clusters, desktop, downloads, groups, managed-engine, metrics, models, openai, payments, settings, starter, state | B2 |
| `src/server/http/health-routes.ts` | `GET /healthz` (alive) and `GET /readyz` (listening, swarm started, an engine answering) | B3 |
| `src/server/http/problem-details.ts` | RFC 9457 bodies for `/api/*`; `/v1/*` keeps OpenAI's and Anthropic's error shapes | B2 |
| `src/server/system/release-download.ts` | One GitHub release download with its SHA-256 check, for the managed engine and the GPU runtime | B0 |
| `src/server/facade/node-facade.ts` | Typed events (peer, engine, download, request served) beside `changed`; typed parameters and `NodeState` | B5, SDK-3 |
| `src/shared/protocol/node-state.ts` | `NodeState`, the state `GET /api/state` answers, typed once for the node, the page and the client | SDK-3 |
| `src/shared/protocol/api-client.ts` | The one typed client of the HTTP API, generated from `openapi.yaml`, used by the CLI and the page | SDK-2 |

## The plan

Each phase is its own commit, or a few. Every phase ends with the type check at 0 errors, its
tests passing or failing as on `main`, and the docs updated in the same commit (AGENTS.md).
The page phases end with one short check in the running app.

| Phase | What | Done when |
|---|---|---|
| F0 | Page and shared cleanup from the review: the payments export link into `node-api/`; every `localStorage` key through `storage.ts`; one `compareValues`; torrent limits out of `models/model-facts.ts` (ends two import cycles); `protocol.ts` split into the wire contract and `inference-request.ts`; `ephemeral-tls.ts` to the server; `network-filters.ts` into `views/models/`; stale headers and comments | No route string in a view; no `localStorage` outside `storage.ts`; no import cycle in `src/page` |
| F1 | This page; the binding rules in AGENTS.md (a new widget starts from a component; every value is escaped; no inline styles, no hard-coded colors) | `tests/packaging/docs.test.ts` passes with this page listed |
| F2 | Styles out of `index.html` into `styles/`, with layers and tokens; `--warn` and `.badge` defined; the 13 selectors nothing uses removed (`disclosure-row`, `group-invite-drawer`, `group-member`, `managed-actions`, `managed-card`, `managed-head`, `managed-head-title`, `mode-badge`, `mode-badges`, `privacy-facts`, `quickstart-foot`, `tab-badge`, `w-pulse`) | No `<style>` in `index.html`; no hex color outside `tokens.css`; the page looks the same |
| F3 | The components above, each with tests of its markup and roles; numbers and labels escaped | Every component has a test file; the five context menus, two table headers and two download strips are one each |
| F4 | Views use the components; event delegation per view root; `gpu-pool-view.ts` and `models-view.ts` split by pane | No view writes `.btn`, `.state` or a menu by hand |
| F5 | Accessibility gaps: `aria-labelledby` on dialogs, keyboard column resize, `tabpanel` roles, text labels in the status bar | Every interactive element has a name and a keyboard path |
| F6 | Trusted Types in the page's CSP, with `escape-html.ts` as the one policy | The page runs with `require-trusted-types-for 'script'` |
| B0 | Server cleanup from the review: one shared loopback check (three disagree today, and they guard access); one GitHub-release download with its SHA-256 check; the payments core split into journal, provider, buyer and chain; layer maths out of `pipeline-wire.ts`; the model scan out of `pick-native-path.ts`; files renamed after their exports; dead code removed; the old name out of user-facing messages and stale headers | One `isLoopbackAddress`, tested; every file named after its main export |
| B1 | Backend rules written into AGENTS.md (core imports no adapter; errors extend `UswarmError`) | — |
| B2 | `UswarmError`, and RFC 9457 Problem Details for `/api/*` errors with stable codes (API-8, SDK-7) | Every `/api/*` error has a `code` listed in `openapi.yaml` |
| B3 | `/healthz` and `/readyz` (API-1); the Docker health check uses `/healthz` | Both in the spec and the contract test |
| B4 | An injectable logger with levels and JSON output, and request ids (CLI-6, SDK-5, API-7) | No bare `console` call outside the logger |
| B5 | Typed events, `/metrics` named by OpenTelemetry's conventions (API-2, API-5, SDK-4) | The page no longer needs the full-state stream (not yet met: the page still reads every state push) |

## Checklists

Every item of the plan and the December 2026 reviews, by area. A ticked item is done on
`Traves-Theberge/typescript-phase1`; tick an item in the same commit as its change.

### Front end

**F0 Page and shared cleanup**
- [x] Move the payments export link (`views/settings/payments.ts:231`) into `node-api/client.ts`
- [x] Send every `localStorage` key through `store/storage.ts`: `store/gpu-pool-models.ts`, `store/conversations.ts:19`, the pane keys in `views/shell/sidebar.ts` and `views/gpu-pool/pool-models.ts`
- [x] Delete the copy of `compareValues` in `views/models/model-table.ts:239`; use `shared/ui/table-sort.ts`
- [x] Move seeding and torrent limits out of `views/models/model-facts.ts` (lines 342-430) into `models/torrent-limits.ts`, ending the two import cycles (with `peers-view.ts` and `network-filters.ts`: the helpers both sides used now live in `model-facts.ts`)
- [x] Move `views/network-filters.ts` into `views/models/`; `usd` into `page/lib/format.ts`
- [x] Split `shared/protocol/protocol.ts` into the wire contract and `inference-request.ts`
- [x] Move `ephemeral-tls.ts` out of `shared/protocol/` into `src/server/pipeline/`
- [x] Naming pass: one folder per screen in `views/` (`activity/`, `peers/`, `groups/`, `gpu-pool/`, `welcome/`, `shell/` for the window frame, `cluster/` for pairing), `components/` and `lib/` at the top of `src/page/`, GPU Pool and Friends & Devices code named after the glossary, single-export files named after their export, and `tests/packaging/file-names.test.ts` holding the rules
- [x] Fix stale headers: `app.ts`, `store/store.ts:10`, `wire-session.ts`, `credits.ts`, `escape-html.ts`, `desktop/updates/mac-updater.ts:92,353`

**F1 Rules**
- [x] AGENTS.md: a new widget starts from a component; every value is escaped; no inline styles; no color outside `tokens.css`; class names follow BEM (and the contributor-facing part in CONTRIBUTING.md)

**F2 Styles**
- [x] `src/page/styles/tokens.css`, `base.css`, `components/`, `views/`, each in its `@layer`, served through `STATIC_FILES`
- [x] No `<style>` block in `index.html` (lines 13-832 before); its 43 inline styles and the fixed ones in views become classes (ten computed widths stay)
- [x] Define `--warn` (`settings/payments.ts:244`) and style `.badge`, `.badge-ok`
- [x] Use `--on-accent` for the 97 hard-coded colors; the welcome screen's palette moves into the tokens
- [x] Remove the 13 unused selectors listed in phase F2
- [x] A spacing and type scale replaces sizes like 11.5px, 12px, 12.5px (the type scale holds every size in use, so nothing moved; merging the half steps is a visual change for later)
- [x] Look at the running app (the design pass that followed changed its looks on purpose; Loupe run `20261215-0242-polish-everything`)

**F3 Components** (`src/page/components/`, each with its pattern link, stylesheet and tests)
- [x] `button`, `copy-button`
- [x] `dialog`, `confirm-dialog` (replaces `confirm()` in `row-menu.ts` and the confirmation in `settings/payments.ts`; Clear chat asks through it too)
- [x] `context-menu` (replaces the 5 copies of menu positioning)
- [x] `tabs` (horizontal and vertical), `splitter` (from `components/controls.ts`)
- [x] `data-table` with sortable headers and keyboard column resize (from `tables.ts`, `resizable-tables.ts`, and the copies in `model-table.ts` and `peers-view.ts`)
- [x] `switch`, `disclosure`, `tooltip`, `form-field`, and `icon` (the one line-icon set)
- [x] `state-chip`, `badge`, `alert-strip`, `toast`, `empty-state`, `download-strip`; each component has its tests in `tests/page/components/`
- [x] Escape every interpolated number and label (`model-table.ts`, `discover-detail.ts`, `wanted.ts`, `peers-view.ts`, `sidebar.ts`)
- [x] `components/clipboard.ts` stops importing the status bar view (replaced by `copy-button.ts`)
- [x] Look at the running app

**F4 Views**
- [x] Every view builds its buttons, chips, menus, tables and dialogs from the components: no view writes a `<button>`, `.btn`, `.state`, tag, badge, chip, empty state, checkbox row, switch or `<table>` by hand (155 buttons and links, 57 state chips, 18 tags, badges and chips, 22 empty states, 17 tables, 6 checkbox and switch rows). The components grew what the views needed, each with its test: `button` an icon after the label and a `bare` kind for buttons another pattern styles (segmented options, list items, the sidebar's links); `stateChip` an icon, trailing markup, a class and a paragraph form; `tag`, `badge` and `chip` an icon or variant; `dataTable` and `plainHeaderCells`; `trailingSwitch` for the welcome screen
- [x] One delegated listener per view root, instead of rebinding `onclick` after each render: a dialog's controls answer through `actions` and `onSubmit` (`components/dialog.ts`), one listener bound on `#modal` by `mountDialog`, so the withdraw, recovery-key, share, earn-credit, magnet, link, torrent-limit and confirm dialogs bind nothing to what they draw; every other listener is bound in a view's `mount…()`
- [x] Split `views/gpu-pool/gpu-pool-view.ts` and `views/models/models-view.ts` by pane: `renderGpuPool` works out `poolSnapshot()` (`pool-snapshot.ts`) and draws `pool-table.ts`, `pool-general.ts`, `pool-gpus.ts`, `pool-memory.ts`, `pool-tuning.ts` and `pool-logger.ts` from it; `mountModelsView` wires `model-list-controls.ts`, `model-pane-controls.ts` and the starter's controls (`starter.ts`)
- [x] The views that called `node-api/client.ts` go through `store/actions/` (the commands they hand to `sendCommand` and `sendRequest` are re-exported there; `store/actions/groups.ts` is new); `src/page/README.md` states the one exception, the URLs of the CSV exports
- [x] Framework trial: `views/models/wanted.ts` ported to lit-html and to Preact with htm, each checked headless and then discarded; the result, below, is to stay with the components
- [x] Look at the running app: every screen in light and dark at 1,280 and 600 pixels, and 142 states (each tab, a selected row, row and column menus, every dialog with its error and its answer) captured headless before and after, pixel for pixel the same, with no console error or Trusted Types violation

#### Framework trial

`views/models/wanted.ts` (100 lines) was ported twice, the library's ESM files served unbuilt
through `STATIC_FILES`: lit-html 3.3.3, and Preact 11.3.0 with htm 3.1.1. Both drew the same table
as the components, checked in headless Chromium on a node with three wanted models (one named
with markup): the same pixels, the same DOM (Preact's without the whitespace between cells),
sorting, filtering, the empty state and state pushes working, no console error and no
`securitypolicyviolation`. Both were then discarded.

| Approach | Bytes added (gzip, raw) | View lines | Trusted Types | Store fit | Porting effort |
|---|---|---|---|---|---|
| Components (today) | 0 | 100 | One policy, `uswarm` | `part()` redraws a part when its string changes | — |
| lit-html | 3.2 KB (7.3 KB) | 101 | Creates its own `lit-html` policy when loaded: under today's CSP the whole page fails to start; needs `trusted-types uswarm lit-html` | `render()` from the same store listener; on first render it adds to what a container holds, so static markup there must be cleared | Every string component needs a template twin; attribute names cannot be bound, so `button({ data })` and `dataAttrs` have no direct port |
| Preact + htm | 5.5 KB (13.2 KB) | 104 | Nothing beyond `uswarm`: it writes `innerHTML` only for `dangerouslySetInnerHTML`, as given (so a reply's markdown would pass `uswarm`'s TrustedHTML) | `render()` from the same store listener; replaces what a container holds | The same twins for the 21 components, as functions of props; 26 view files that write through `setHtml` |

Neither port made the view shorter or safer: both escape what they bind, as `esc()` does, but a
string a component built can only be put into either by `unsafeHTML` or `dangerouslySetInnerHTML`,
which is the sink the policy guards, so the port wrote the buttons, tag and copy button out by hand.
Neither ships types for the type check without vendoring its `.d.ts` files too.

**Recommendation:** stay with the components. The views already have what a framework would
bring here (escaped markup from small functions, one delegated listener per view root, a part
redrawn only when it changed), and the trial found no behaviour or look either port improved. Adopting
one would mean a second set of components, a library of 3 to 6 KB gzip with its own update path, and,
for lit-html, a second Trusted Types policy. Reconsider when a view needs to keep DOM state across
redraws that `part()` cannot (focus or a caret inside a list that redraws); Preact with htm is then the
fitter of the two, since it needs no change to the CSP.

**F5 Accessibility**
- [x] `#modal` gets `aria-labelledby`
- [x] Every tab list has `role=tabpanel` and `aria-controls` (`views/shell/page-tabs.ts`)
- [x] Column resize works from the keyboard
- [x] Status bar buttons have text labels, not only `title`
- [x] Status dots carry text, not only color; emoji icons are replaced by line icons beside text labels

**Design pass** (Loupe run `20261215-0242-polish-everything`: a classic desktop client with LM Studio's chat composer and settings cards)
- [x] Settings as a section list with grouped cards, stacking under 1,024 pixels; payments moved there from Activity
- [x] Chat composer card with the model chip inside it; keyboard model list; Options closes on Escape; Clear chat confirms
- [x] One line-icon set; the selected view tinted, not solid; light and dark checked
- [x] Every size from 390x844 to 2560x1440 fits: sidebar drawer, icon toolbar with tooltips, two-line rows on a phone, status bar without sideways scroll
- [x] The window says when the node is gone (strip, dimmed and inert views)
- [x] Desktop: Help menu with About on Windows and Linux; window background from the theme

**F6 Trusted Types**
- [x] The page's CSP requires Trusted Types, with one policy (`uswarm`, in `components/dom.ts`) passing the markup `esc()` built; `tests/packaging/page-icons.test.ts` holds that no other module writes HTML

### Back end

**B0 Server cleanup**
- [x] One `isLoopbackAddress` (`system/is-loopback-address.ts`), tested, replacing the three that disagree (`network/swarm.ts:41`, `engines/managed-engine.ts:55`, `http/control-access.ts:20`), and the desktop updater's copy
- [x] One GitHub release download with its SHA-256 check (`system/release-download.ts`) for `managed-engine.ts` and `pipeline/pipeline-env.ts`
- [x] Split the payments core into `payment-journal.ts`, `payment-provider.ts`, `payment-buyer.ts`, `chain.ts` (with `payment-error.ts` and `payment-requirements.ts`, which both sides share)
- [x] Move the layer and payout maths out of `pipeline/pipeline-wire.ts` into `pipeline/cluster/layer-plan.ts`
- [x] Move `discoverLocalModels` out of `system/pick-native-path.ts` into `models/local-models.ts`; use `hubCacheDir`
- [x] Move `findBinary` into `system/find-binary.ts`, `ClusterError` into `cluster/cluster-error.ts`, the `Engine` class into `engines/engine.ts`, `torrent-index.ts` into `transfer/torrent/`, `allows-live-dht.ts` beside the torrent code
- [x] Rename after their exports: `http/read-page-file.ts`, `models/is-unseeded.ts`, `payments/denylist.ts`, `network/load-or-create-identity.ts`, `pipeline/cluster/collect-auto-helpers.ts`
- [x] Remove dead code: `#registry` in `peer-network.ts`, the `FRAME_HEADER_BYTES` export; the unused hybrid topology planner deleted with its test
- [x] User-facing text says µSwarm: `managed-engine.ts`, `model-library-service.ts`, `pick-native-path.ts`, `payment-provider.ts`, `payment-disclosure.ts` (version `2026-12-14.1`)
- [x] Fix stale headers: `pipeline-tuner.ts:6,8`, `pipeline-cluster.ts:4`, `hf-download.ts:1-7`, `pick-native-path.ts:2`; add headers to the files that started with imports

**B1 Rules**
- [x] AGENTS.md: the core imports no adapter; errors extend `UswarmError`; no bare `console`

**B2 Errors and routes** (changes what the API answers: confirm first)
- [x] `core/uswarm-error.ts` and `core/error-codes.ts`; every error class in `src/server` (32) extends `UswarmError`
- [x] `/api/*` errors as RFC 9457 Problem Details with a stable `code`, each listed in `openapi.yaml`
- [x] `http/http-server.ts` under 250 lines; routes in `http/routes/<tag>-routes.ts`, one file per OpenAPI tag

**B3 Health** (confirm first)
- [x] `GET /healthz` and `GET /readyz`, in the spec and the contract test; the Docker health check uses `/healthz`

**B4 Logging** (confirm first)
- [x] `core/logger.ts` with levels and JSON lines, injected through `startApp`; no bare `console` outside it (113 in `src/server` and 6 in `src/desktop` replaced; the macOS updater's swap script, which runs in another process from a string, keeps its own)
- [x] `x-request-id` accepted or made, returned and logged; `--log-level`, `--log-format` on the CLI

**B5 Events and metrics**
- [x] Typed facade events (peer, engine, download, request served) and typed events on `/api/events` (`facade/node-events.ts`)
- [x] `GET /metrics` named by OpenTelemetry's conventions (`http/node-metrics.ts`)
- [ ] The page follows the named events instead of the whole state (`src/page/node-api/events.ts` still reads every state push from `/api/events`)

**Also from the gap report**
- [x] One typed client for the HTTP API, generated from `openapi.yaml`, used by the CLI and the page (SDK-2): `shared/protocol/api-client.ts`, written by `npm run api:client`, held to the spec by `tests/packaging/api-client.test.ts`
- [x] Typed `NodeFacade` parameters and a shared `NodeState` (SDK-3): `shared/protocol/node-state.ts`, whose keys `tests/packaging/node-state.test.ts` holds to the spec's `State`, and the spec's to a real node's in `api-contract.test.ts`
- [x] The CLI's `config`, `models`, `keys` and `doctor` commands (CLI-1 to CLI-4)
- [x] A fake engine and relay so `npm test` passes on any machine (X-2): tests skip what the machine lacks, with the reason (`npm run test:doctor`)
- [x] The installer installs as `uswarm` and migrates `sidecar` installs (X-1)
- [x] Desktop installers for every platform, with the terms page: NSIS per user or per machine and a portable zip (Windows), DMG and pkg (macOS), AppImage, deb, rpm and tar.gz (Linux), signed when the repository has the certificates

### Docs

**Done in this effort**
- [x] Pages numbered in reading order, in seven parts, glossary second, each ending with links to the page before and after
- [x] Glossary, reference page (environment variables, ports) and this architecture page
- [x] Every route in the API page; the OpenAPI spec described for people and agents, linted, and held to the node by tests
- [x] The peer protocol page; the command line page
- [x] AGENTS.md as the one guide, loaded by CLAUDE.md and GEMINI.md
- [x] Old name, app file names, Ollama, the vLLM port, the CI job list and the contributor type-check rule fixed

**Follow-ups**
- [x] Bring `23-typescript-migration.md` up to date, with its "Still to split" table
- [x] Bring `24-typescript-version.md` up to date
- [x] README: trim the marketing language and the tables that cannot be checked; point the quickstart at `03-install.md` instead of repeating it
- [x] Decide the copyright holder in `LICENSE`, matching `package.json`
- [x] Delete the four screenshots no page uses (`discover.png`, `discover-dark.png`, `first-model.png`, `wallet.png`), or use them
- [x] A "Build on µSwarm" guide (X-4), and the API reference published with the docs: [`07-build-on-uswarm.md`](07-build-on-uswarm.md), and `.github/workflows/docs.yml` publishing `npm run docs:api` to GitHub Pages
- [x] A versioning policy for the API, the SDK and the protocol (X-6, API-9): [Versioning](19-reference.md#versioning)
- [x] `src/page/README.md` lists the components and their patterns (with F3)
- [ ] Each docs change keeps the docs test passing: numbers, index, footers, links

## Site map

The node's page is one document (`src/page/index.html`) whose sidebar switches between screens;
there are no URLs per screen. `robots.txt` disallows everything, because the page is for its
owner on localhost, so no crawler sitemap (`sitemap.xml`) is published. This is the map of the
screens, what each holds, the files that draw it, and the components the plan gives it.

| Screen (sidebar label) | Root element | Parts | View files | Components it will use |
|---|---|---|---|---|
| Chat | `#view-chat` | Conversation list, messages, composer, model picker | `views/chat/conversation-list.ts`, `messages.ts`, `composer.ts`, `model-picker.ts`; `store/actions/chat.ts`, `store/conversations.ts` | `button`, `empty-state`, `alert-strip`, `context-menu` (conversation actions) |
| Library, with On this device and On the network | `#view-models` (filter `all`, `local`, `network`) | Models table, row menu, column menu, model pane with tabs (General, Price, Providers, API), wanted list, first-model starter | `views/models/models-view.ts`, `model-table.ts`, `model-list-controls.ts`, `row-menu.ts`, `model-pane.ts`, `model-pane-controls.ts`, `model-facts.ts`, `wanted.ts`, `starter.ts`, `network-filters.ts`, `torrent-limits.ts` | `data-table`, `context-menu`, `tabs`, `state-chip`, `download-strip`, `alert-strip`, `empty-state`, `confirm-dialog` |
| Get Models | `#view-discover` | Search and filters, results list, detail pane, downloads | `views/discover/discover-controls.ts`, `discover-list.ts`, `discover-detail.ts` | `data-table`, `badge`, `download-strip`, `alert-strip` |
| GPU Pool | `#view-pool` | Pool models, controls, helpers and memory, pairing | `views/gpu-pool/gpu-pool-view.ts`, `pool-snapshot.ts`, `pool-table.ts`, `pool-general.ts`, `pool-gpus.ts`, `pool-memory.ts`, `pool-tuning.ts`, `pool-logger.ts`, `pool-controls.ts`, `pool-models.ts`; `views/cluster/pairing.ts` (pairing the owner's machines); `store/actions/gpu-pool.ts`, `gpu-pool-models.ts`, `store/gpu-pool-models.ts` | `context-menu`, `badge`, `switch`, `empty-state`, `disclosure` |
| Friends & Devices | `#view-swarms` | Overview, models shared with each swarm, invites | `views/groups/groups-view.ts` | `tabs`, `state-chip`, `copy-button`, `empty-state` |
| Peers | `#view-peers` | Connected peers and Leaderboard tabs; peers table with connection, credit and speed; column menu; peer pane with tabs (General, Models offered, Spot checks, Exchanges) | `views/peers/peers-view.ts`, `views/models/network-filters.ts` | `data-table`, `context-menu`, `state-chip`, `alert-strip` |
| Activity | `#view-credits` | Totals, Swarm Activity tab (periods, export), USDC Settlement (optional) tab (payments, withdrawal) | `views/activity/activity-view.ts`, `views/settings/payments.ts` | `tabs`, `data-table`, `confirm-dialog`, `form-field` |
| Settings | `#view-settings` | General, Engines, Network & sharing, API (keys and listener); the desktop app's own settings | `views/settings/settings-form.ts`, `setting-readers.ts`, `engines.ts`, `path-pickers.ts`, `api-keys.ts`, `desktop.ts` | `tabs`, `form-field`, `switch`, `copy-button`, `empty-state` |

Around every screen (the window frame, in `views/shell/`, and the welcome screen):

| Element | Root element | File | Component |
|---|---|---|---|
| Sidebar (navigation) | `nav` in `index.html` | `views/shell/sidebar.ts` | Navigation landmark |
| Status bar | the footer in `index.html` | `views/shell/status-bar.ts` | Status (live region), `button` |
| Welcome screens (first run) | `#welcome-screen` | `views/welcome/welcome-screen.ts` | `dialog` |
| Dialogs | `#modal` | `views/shell/dialogs.ts` | `dialog`, `confirm-dialog` |
| Theme | `<html data-theme>` | `views/shell/theme.ts` | `styles/tokens.css` |

## File map

For a plain description of every file in the repository, tests and docs included, see the [repository guide](25-repository-guide.md).

Every file under `src/` (images aside), by folder: its layer, the pattern it follows, and what
the plan still changes. "Keep" means it already fits.

### `src/desktop/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `main.ts` | Desktop | Composition root | Keep |

### `src/desktop/lifecycle/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `environment.ts` | Desktop | Application lifecycle | Keep |
| `process-setup.ts` | Desktop | Application lifecycle | Keep |
| `shutdown.ts` | Desktop | Application lifecycle | Keep |

### `src/desktop/menus/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `app-menus.ts` | Desktop | Command (menu items as commands) | Keep |

### `src/desktop/system/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `external-links.ts` | Desktop: adapter | Adapter (operating system) | Keep |
| `shell-bridge.ts` | Desktop: adapter | Adapter (operating system) | Keep |

### `src/desktop/updates/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `app-updates.ts` | Desktop: adapter | Adapter (auto-update) | Keep |
| `mac-updater.ts` | Desktop: adapter | Adapter (macOS updates) + verifier | Keep |

### `src/desktop/window/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `main-window.ts` | Desktop | View controller | Keep |
| `window-security.ts` | Desktop | Guard (navigation and permissions) | Keep |

### `src/page/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `README.md` | Page | Documentation | Lists the components and their patterns (F3) |
| `app.ts` | Page | Composition root | Keep |
| `boot.ts` | Page | Bootstrap | Keep |
| `icon.svg` | Page: assets | Static asset (the mark) | Keep |
| `index.html` | Page | Page shell | `#modal` gets `aria-labelledby` (F5) |
| `manifest.webmanifest` | Page: assets | Web app manifest | Keep |
| `robots.txt` | Page: assets | Static asset | Keep |

### `src/page/node-api/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `client.ts` | Page: gateway | Gateway (API client) | Calls through the shared typed client, `shared/protocol/api-client.ts` (done, SDK-2) |
| `events.ts` | Page: gateway | Subscription (server-sent events) | Follow the typed events (API-2, B5); still reads every state push |

### `src/page/components/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `clipboard.ts` | Page: components | Copy button | Stops importing the status bar view; becomes `components/copy-button.ts` (F3) |
| `controls.ts` | Page: components | Tabs + Window splitter (APG) | Splits into `components/tabs.ts` and `components/splitter.ts`; every tab panel gets `role=tabpanel` |
| `dom.ts` | Page: components | Render helpers (`$`, `part`) | Keep |
| `resizable-tables.ts` | Page: components | Table column resize | Part of `data-table`; resizable from the keyboard |
| `tables.ts` | Page: components | Table (APG sortable table) | Becomes `components/data-table.ts` |

### `src/page/lib/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `format.ts` | Page: lib | Pure view helpers | Keep (holds `usd` too) |

### `src/page/store/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `conversations.ts` | Page: store | Repository (localStorage) | Keep |
| `gpu-pool-models.ts` | Page: store | Repository (localStorage) | Keep |
| `selectors.ts` | Page: store | Selectors (derived state) | Keep |
| `storage.ts` | Page: store | Repository (localStorage) | Keep (owns every key, the five pane keys included) |
| `store.ts` | Page: store | Flux store | Keep |

### `src/page/store/actions/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `chat.ts` | Page: store | Action creators (async actions) | Keep |
| `gpu-pool.ts` | Page: store | Action creators (async actions) | Keep |
| `groups.ts` | Page: store | Action creators (commands for `sendRequest`) | Keep |
| `gpu-pool-models.ts` | Page: store | Action creators (async actions) | Keep |
| `models.ts` | Page: store | Action creators (async actions) | Keep |
| `node.ts` | Page: store | Action creators (async actions) | Keep |
| `payments.ts` | Page: store | Action creators (async actions) | Keep |
| `settings.ts` | Page: store | Action creators (async actions) | Keep |

### `src/page/styles/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `tokens.css` | Page: styles (`@layer tokens`) | Design tokens | Keep |
| `base.css` | Page: styles (`@layer base`) | Element defaults, page shell | Keep |
| `components/*.css` | Page: styles (`@layer components`) | One stylesheet per component | Each becomes the stylesheet of its `components/*.ts`, with BEM names (F3) |
| `views/*.css` | Page: styles (`@layer views`) | Per-view leftovers, `layout.css` last | Shrink as views use the components (F4) |

### `src/page/views/`

One folder per screen, named as the sidebar names it; no file at the top of the folder.

### `src/page/views/activity/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `activity-view.ts` | Page: views | Feature view | First framework trial candidate |

### `src/page/views/chat/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `composer.ts` | Page: views | Feature view (Feature-Sliced "widget") | Use the shared components; no hand-built menus, chips, tables or dialogs (F3, F4) |
| `conversation-list.ts` | Page: views | Feature view | First candidate for a framework trial |
| `messages.ts` | Page: views | Feature view (Feature-Sliced "widget") | Use the shared components; no hand-built menus, chips, tables or dialogs (F3, F4) |
| `model-picker.ts` | Page: views | Feature view (Feature-Sliced "widget") | Use the shared components; no hand-built menus, chips, tables or dialogs (F3, F4) |

### `src/page/views/cluster/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `pairing.ts` | Page: views | Feature view (Feature-Sliced "widget"): pairing the owner's machines into a Cluster, and starting and stopping it | Use the shared components; no hand-built menus, chips, tables or dialogs (F3, F4) |

### `src/page/views/discover/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `discover-controls.ts` | Page: views | Feature view (Feature-Sliced "widget") | Use the shared components; no hand-built menus, chips, tables or dialogs (F3, F4) |
| `discover-detail.ts` | Page: views | Feature view | Use `download-strip`; escape sizes |
| `discover-list.ts` | Page: views | Feature view | Use `badge`, `alert-strip`, `data-table` |

### `src/page/views/gpu-pool/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `gpu-pool-view.ts` | Page: views | Feature view | Done (F4): draws each pane from one snapshot |
| `pool-general.ts`, `pool-gpus.ts`, `pool-logger.ts`, `pool-memory.ts`, `pool-table.ts`, `pool-tuning.ts` | Page: views | Feature view, one per pane | Keep |
| `pool-snapshot.ts` | Page: views | Selector (view model) | Becomes store selectors when a framework takes the view |
| `pool-controls.ts` | Page: views | Feature view | Use `context-menu` |
| `pool-models.ts` | Page: views | Feature view (Feature-Sliced "widget") | Use the shared components; no hand-built menus, chips, tables or dialogs (F3, F4) |

### `src/page/views/groups/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `groups-view.ts` | Page: views | Feature view (Friends & Devices) | Use `state-chip`, `empty-state` |

### `src/page/views/models/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `model-facts.ts` | Page: views | Feature view | Keep |
| `model-pane.ts` | Page: views | Feature view | Use `download-strip`, `tabs` |
| `model-table.ts` | Page: views | Feature view | `data-table` sort header, `context-menu` for columns; escape labels and numbers (F4) |
| `model-list-controls.ts`, `model-pane-controls.ts` | Page: views | Event delegation, one root each | Keep |
| `models-view.ts` | Page: views | Feature view | Done (F4): split by pane |
| `network-filters.ts` | Page: views | Feature view | Use `context-menu` (F4) |
| `row-menu.ts` | Page: views | Feature view | Use `context-menu`; replace `confirm()` with `confirm-dialog` |
| `starter.ts` | Page: views | Feature view (Feature-Sliced "widget") | Use the shared components; no hand-built menus, chips, tables or dialogs (F3, F4) |
| `torrent-limits.ts` | Page: views | Feature view | Seeding and torrent speed caps; use `form-field`, `dialog` (F3, F4) |
| `wanted.ts` | Page: views | Feature view | Done (F4): the framework trial; stays on the components |

### `src/page/views/peers/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `peers-view.ts` | Page: views | Feature view | Use `data-table` sort header, `context-menu`, `state-chip`, `alert-strip`; escape all numbers |

### `src/page/views/settings/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `api-keys.ts` | Page: views | Feature view | Use `empty-state`; first candidate for a framework trial |
| `desktop.ts` | Page: views | Feature view (Feature-Sliced "widget") | Use the shared components; no hand-built menus, chips, tables or dialogs (F3, F4) |
| `engines.ts` | Page: views | Feature view (Feature-Sliced "widget") | Use the shared components; no hand-built menus, chips, tables or dialogs (F3, F4) |
| `path-pickers.ts` | Page: views | Feature view (Feature-Sliced "widget") | Use the shared components; no hand-built menus, chips, tables or dialogs (F3, F4) |
| `payments.ts` | Page: views | Feature view | Use `confirm-dialog` (F3) |
| `setting-readers.ts` | Page: views | Feature view (Feature-Sliced "widget") | Use the shared components; no hand-built menus, chips, tables or dialogs (F3, F4) |
| `settings-form.ts` | Page: views | Feature view (Feature-Sliced "widget") | Use the shared components; no hand-built menus, chips, tables or dialogs (F3, F4) |

### `src/page/views/shell/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `dialogs.ts` | Page: views | Dialog (modal) | Becomes `components/dialog.ts` + `confirm-dialog.ts` (APG Dialog); `aria-labelledby` |
| `node-state.ts` | Page: views | Page renderer (composes the views) | Keep |
| `sidebar.ts` | Page: views | Navigation landmark | Escape nav labels |
| `status-bar.ts` | Page: views | Status bar (live region) | Text labels, not only `title` (F5) |
| `theme.ts` | Page: views | Theme switch | Keep (the theme is read by `styles/tokens.css`) |

### `src/page/views/welcome/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `welcome-screen.ts` | Page: views | Feature view (onboarding) | Keep (its palette is in `styles/tokens.css`) |

### `src/server/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `app.ts` | Composition root | Composition root | Takes an injectable logger (done, B4) |
| `cli.ts` | Driving adapter | Entry point | Keep |

### `src/server/core/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `error-codes.ts` | Shared kernel | Error code registry (mirrored by `ErrorCode` in `openapi.yaml`) | Keep |
| `logger.ts` | Shared kernel | Structured logging (levels, text or JSON lines, one logger per node) | Keep |
| `request-id.ts` | Shared kernel | Correlation id | Keep |
| `uswarm-error.ts` | Shared kernel | Typed error hierarchy (base) | Keep |

### `src/server/cli/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `banner.ts` | Driving adapter | Presentation helper | Keep |
| `cli-command.ts` | Driving adapter | Command (the interface every command implements, shared options) | Keep |
| `cli-commands.ts` | Driving adapter | Command (one object per CLI command) | Keep |
| `commands/config-command.ts` | Driving adapter | Command (`uswarm config`) | Keep |
| `commands/doctor-command.ts` | Driving adapter | Command (`uswarm doctor`) | Keep |
| `commands/keys-command.ts` | Driving adapter | Command (`uswarm keys`) | Keep |
| `commands/models-command.ts` | Driving adapter | Command (`uswarm models`) | Keep |
| `node-client.ts` | Driving adapter | Gateway (API client) | Calls through the shared typed client and words its failures for the command line (done, SDK-2) |
| `start-options.ts` | Driving adapter | Command (one object per CLI command) | Keep |
| `terminal-style.ts` | Driving adapter | Presentation helper | Keep |

### `src/server/cluster/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `cluster-engine.ts` | Driven adapter | Adapter (llama.cpp RPC) / Process supervisor | Keep |
| `cluster-lending.ts` | Driven adapter | Adapter (llama.cpp RPC) / Process supervisor | Keep |
| `cluster-error.ts` | Driven adapter | Typed error | Extends `UswarmError` (done, B2) |
| `cluster-programs.ts` | Driven adapter | Program lookup | Keep |
| `cluster-tunnel.ts` | Driven adapter | Adapter (llama.cpp RPC) / Process supervisor | Keep |
| `cluster.ts` | Driven adapter | Adapter (llama.cpp RPC) / Process supervisor | Keep |

### `src/server/config/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `secret-box.ts` | Driven adapter | Adapter (OS keychain) | Keep |
| `settings-store.ts` | Driven adapter | Repository | Keep |

### `src/server/economy/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `accounting.ts` | Domain | Domain service | Keep |
| `ledger.ts` | Domain + driven adapter | Repository | Keep |
| `receipt-gossip.ts` | Driven adapter | Protocol handler with a rate limiter | Keep |
| `receipt-store.ts` | Driven adapter | Repository (append-only log) | Keep |
| `spot-checks.ts` | Domain | Domain service / Repository | Keep |

### `src/server/engines/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `engine-detection.ts` | Driven adapter | Adapter (to inference servers) | Keep |
| `engine-paths.ts` | Driven adapter | Adapter (to inference servers) | Keep |
| `engine-registry.ts` | Driven adapter | Registry | Keep |
| `engine.ts` | Driven adapter | Adapter (to inference servers) | Keep |
| `loaded-models.ts` | Driven adapter | Adapter (to inference servers) | Keep |
| `managed-engine.ts` | Driven adapter | Adapter (managed llama-server) / Process supervisor | Keep |
| `starter-data.ts` | Driven adapter | Configuration data | Keep |
| `starter.ts` | Driven adapter | Adapter (Ollama) | Keep |

### `src/server/facade/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `chat-error.ts` | Application layer | Typed error | Extends `UswarmError` (done, B2) |
| `feature-unavailable-error.ts` | Application layer | Typed error | Extends `UswarmError` (done, B2) |
| `model-id-pattern.ts` | Application layer | Value object helper | Keep |
| `node-events.ts` | Application layer | Typed events (observer) | The facade's named events, passed on by `/api/events` and counted by `/metrics` (done, B5) |
| `node-facade.ts` | Application layer | Facade (the core's one door) | Errors extend a shared `UswarmError` (done, B2); typed parameters, and `state()` is `NodeState` (done, SDK-3) |

### `src/server/facade/services/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `activity-service.ts` | Application layer | Application service (one use case group each) | Typed parameters (SDK-3); no HTTP types |
| `api-key-service.ts` | Application layer | Application service (one use case group each) | Typed parameters (SDK-3); no HTTP types |
| `cluster-service.ts` | Application layer | Application service (one use case group each) | Typed parameters (SDK-3); no HTTP types |
| `desktop-shell-service.ts` | Application layer | Application service (one use case group each) | Typed parameters (SDK-3); no HTTP types |
| `engine-service.ts` | Application layer | Application service (one use case group each) | Typed parameters (SDK-3); no HTTP types |
| `external-link-service.ts` | Application layer | Application service (one use case group each) | Typed parameters (SDK-3); no HTTP types |
| `inference-service.ts` | Application layer | Application service (one use case group each) | Typed parameters (SDK-3); no HTTP types |
| `managed-engine-service.ts` | Application layer | Application service (one use case group each) | Typed parameters (SDK-3); no HTTP types |
| `model-discovery-service.ts` | Application layer | Application service (one use case group each) | Typed parameters (SDK-3); no HTTP types |
| `model-library-service.ts` | Application layer | Application service | Typed parameters (SDK-3); no HTTP types |
| `seeding-service.ts` | Application layer | Application service (one use case group each) | Typed parameters (SDK-3); no HTTP types |
| `settings-service.ts` | Application layer | Application service (one use case group each) | Typed parameters (SDK-3); no HTTP types |
| `starter-service.ts` | Application layer | Application service (one use case group each) | Typed parameters (SDK-3); no HTTP types |
| `state-assembler.ts` | Application layer | Application service (one use case group each) | `state()` builds a `NodeState` (done, SDK-3); no HTTP types |

### `src/server/http/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `anthropic-api.ts` | Driving adapter | Translator (anti-corruption layer) | Keep |
| `api-keys.ts` | Driving adapter | Repository + rate limiter (token bucket) | Keep |
| `control-access.ts` | Driving adapter | Guard (authentication) | Keep |
| `answer-inference.ts` | Driving adapter | Inference route runner (streamed or whole) | Keep |
| `health-routes.ts` | Driving adapter | Health endpoints (liveness, readiness) | Keep |
| `http-error.ts` | Driving adapter | Typed error (the HTTP layer's own refusals) | Keep |
| `http-server.ts` | Driving adapter | HTTP adapter: guards, router, error mapper | Problem Details for `/api/*` (done, B2); `/healthz`, `/readyz` (done, B3); request ids (done, B4) |
| `problem-details.ts` | Driving adapter | RFC 9457 Problem Details | Keep |
| `read-json.ts` | Driving adapter | Guard (JSON bodies only) | Keep |
| `routes/<tag>-routes.ts` | Driving adapter | Routes of one OpenAPI tag (`route.ts`: their type) | Keep |
| `send-json.ts` | Driving adapter | Response writer | Keep |
| `state-stream.ts` | Driving adapter | Observer (SSE broadcaster) | Passes the typed events on by name (done, B5) |
| `node-metrics.ts` | Driving adapter | Metrics exposition | Prometheus text, OpenTelemetry names (done, B5) |
| `static-files.ts` | Driving adapter | Static file server (`STATIC_FILES`) | Keep |
| `key-listener.ts` | Driving adapter | Adapter (second listener) | Keep |
| `openai-api.ts` | Driving adapter | Translator (anti-corruption layer) | Keep |
| `read-page-file.ts` | Driving adapter | Static file server | Serves `src/page/styles/` too (F2) |

### `src/server/models/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `gguf-header.ts` | Domain | Parser | Keep |
| `hf-download.ts` | Driven adapter | Gateway (Hugging Face) | Keep |
| `hf-hub.ts` | Driven adapter | Gateway (Hugging Face) | Keep |
| `hf-snapshot.ts` | Domain + driven adapter | Parser / Repository | Keep |
| `is-unseeded.ts` | Domain | Policy | Keep |
| `license-terms.ts` | Domain | Reference data | Keep |
| `licenses.ts` | Domain | Policy | Keep |
| `local-models.ts` | Driven adapter | Scanner (local model files) | Keep |
| `model-facts.ts` | Domain + driven adapter | Repository + cache | Keep |
| `model-library.ts` | Domain + driven adapter | Parser / Repository | Keep |
| `rad-header.ts` | Domain | Parser | Keep |

### `src/server/network/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `dht.ts` | Driven adapter + domain | Adapter / Mediator | Keep |
| `discovery.ts` | Driven adapter + domain | Adapter / Mediator | Keep |
| `groups.ts` | Domain + driven adapter | Repository + domain rules | Keep |
| `load-or-create-identity.ts` | Driven adapter | Repository | Keep |
| `model-offers.ts` | Driven adapter + domain | Adapter / Mediator | Keep |
| `network-catalog.ts` | Driven adapter + domain | Adapter / Mediator | Keep |
| `network-memory.ts` | Driven adapter | Repository | Keep |
| `party-of.ts` | Driven adapter + domain | Adapter / Mediator | Keep |
| `peer-asker.ts` | Driven adapter + domain | Adapter / Mediator | Keep |
| `peer-errors.ts` | Domain | Typed errors | Extend `UswarmError` (done, B2) |
| `peer-network.ts` | Application layer | Mediator (peers, offers, requests) | Keep |
| `peer-payments.ts` | Driven adapter + domain | Adapter / Mediator | Keep |
| `peer-requests.ts` | Driven adapter + domain | Adapter / Mediator | Keep |
| `peer-server.ts` | Driven adapter + domain | Adapter / Mediator | Keep |
| `peer-session.ts` | Domain | Interface (port) | Keep |
| `remembered-peers.ts` | Driven adapter | Repository | Keep |
| `sharing-gate.ts` | Domain | Policy | Keep |
| `swarm-seeds.ts` | Driven adapter + domain | Adapter / Mediator | Keep |
| `swarm.ts` | Driven adapter | Transport adapter (iroh) | Keep |
| `wanted-list.ts` | Driven adapter + domain | Adapter / Mediator | Keep |

### `src/server/payments/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `cashier.ts` | Application layer | Application service | Keep |
| `chain.ts` | Driven adapter | Gateway (chain, through an RPC server) | Keep |
| `denylist.ts` | Domain + driven adapter | Policy + Gateway | Keep |
| `ofac-snapshot.txt` | Domain | Reference data | Keep |
| `payment-buyer.ts` | Domain + driven adapter | Adapter (x402) / Policy (the owner's limits) | Keep |
| `payment-disclosure.ts` | Domain | Reference data | Keep |
| `payment-error.ts` | Domain | Typed error | Extends `UswarmError` (done, B2) |
| `payment-journal.ts` | Driven adapter | Repository (append-only log) | Keep |
| `payment-networks.ts` | Domain + driven adapter | Adapter (x402, chain) / Policy | Keep |
| `payment-provider.ts` | Domain + driven adapter | Adapter (x402, facilitator) | Keep |
| `payment-requirements.ts` | Domain | Value objects (x402 requirements, resource) | Keep |
| `wallet.ts` | Domain + driven adapter | Adapter (x402, chain) / Policy | Keep |

### `src/server/pipeline/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `ephemeral-tls.ts` | Driven adapter | TLS for GPU workers | Keep |
| `pipeline-cluster.ts` | Driven adapter | Orchestrator | Keep |
| `pipeline-env.ts` | Driven adapter | Adapter (Python runtime installer) | Keep |
| `pipeline-shards.ts` | Driven adapter | Adapter (GPU workers) / Orchestrator | Keep |
| `pipeline-tuner.ts` | Driven adapter | Planner | Keep |
| `pipeline-wire.ts` | Driven adapter | Wire format (binary frames) | Keep |

### `src/server/pipeline/cluster/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `collect-auto-helpers.ts` | Driven adapter | Orchestrator parts (pipeline stages) | Keep; split `head-coordinator` if it keeps growing |
| `coop-access.ts` | Driven adapter | Orchestrator parts (pipeline stages) | Keep; split `head-coordinator` if it keeps growing |
| `decode-batcher.ts` | Driven adapter | Orchestrator parts (pipeline stages) | Keep; split `head-coordinator` if it keeps growing |
| `decode-loop.ts` | Driven adapter | Orchestrator parts (pipeline stages) | Keep; split `head-coordinator` if it keeps growing |
| `direct-hosts.ts` | Driven adapter | Orchestrator parts (pipeline stages) | Keep; split `head-coordinator` if it keeps growing |
| `failover.ts` | Driven adapter | Orchestrator parts (pipeline stages) | Keep; split `head-coordinator` if it keeps growing |
| `generation-state.ts` | Driven adapter | Orchestrator parts (pipeline stages) | Keep; split `head-coordinator` if it keeps growing |
| `head-coordinator.ts` | Driven adapter | Orchestrator parts (pipeline stages) | Keep; split `head-coordinator` if it keeps growing |
| `helper-host.ts` | Driven adapter | Orchestrator parts (pipeline stages) | Keep; split `head-coordinator` if it keeps growing |
| `layer-plan.ts` | Domain | Planner (pure layer and payout maths) | Keep |
| `model-dir.ts` | Driven adapter | Orchestrator parts (pipeline stages) | Keep; split `head-coordinator` if it keeps growing |
| `openai-bridge.ts` | Driven adapter | Orchestrator parts (pipeline stages) | Keep; split `head-coordinator` if it keeps growing |
| `pipeline-replica.ts` | Driven adapter | Orchestrator parts (pipeline stages) | Keep; split `head-coordinator` if it keeps growing |
| `prefill.ts` | Driven adapter | Orchestrator parts (pipeline stages) | Keep; split `head-coordinator` if it keeps growing |
| `prefix-cache.ts` | Driven adapter | Orchestrator parts (pipeline stages) | Keep; split `head-coordinator` if it keeps growing |
| `privacy-shield.ts` | Driven adapter | Orchestrator parts (pipeline stages) | Keep; split `head-coordinator` if it keeps growing |
| `remote-shard-paths.ts` | Driven adapter | Orchestrator parts (pipeline stages) | Keep; split `head-coordinator` if it keeps growing |
| `remote-stage-client.ts` | Driven adapter | Orchestrator parts (pipeline stages) | Keep; split `head-coordinator` if it keeps growing |
| `remote-stage-opener.ts` | Driven adapter | Orchestrator parts (pipeline stages) | Keep; split `head-coordinator` if it keeps growing |
| `resolve-start-options.ts` | Driven adapter | Orchestrator parts (pipeline stages) | Keep; split `head-coordinator` if it keeps growing |
| `speculative-decoding.ts` | Driven adapter | Orchestrator parts (pipeline stages) | Keep; split `head-coordinator` if it keeps growing |
| `stage-assembly.ts` | Driven adapter | Orchestrator parts (pipeline stages) | Keep; split `head-coordinator` if it keeps growing |
| `stage-forwarder.ts` | Driven adapter | Orchestrator parts (pipeline stages) | Keep; split `head-coordinator` if it keeps growing |
| `stage-worker.ts` | Driven adapter | Orchestrator parts (pipeline stages) | Keep; split `head-coordinator` if it keeps growing |
| `start-progress.ts` | Driven adapter | Orchestrator parts (pipeline stages) | Keep; split `head-coordinator` if it keeps growing |
| `thinking-stream-parser.ts` | Driven adapter | Orchestrator parts (pipeline stages) | Keep; split `head-coordinator` if it keeps growing |

### `src/server/safety/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `moderation-terms.ts` | Domain | Reference data | Keep |
| `moderation.ts` | Domain | Policy / Strategy | Keep |

### `src/server/system/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `app-version.ts` | Infrastructure | Configuration | Keep |
| `find-binary.ts` | Infrastructure | Program lookup | Keep |
| `is-loopback-address.ts` | Infrastructure | Guard helper (the one loopback check) | Keep |
| `node-shell.ts` | Domain | Interface (port) for the desktop shell | Keep |
| `owned-program.ts` | Infrastructure | Process supervisor | Keep |
| `pick-native-path.ts` | Infrastructure | Adapter (native file picker) | Keep |
| `release-download.ts` | Infrastructure | Gateway (GitHub releases) with integrity check | Keep |
| `user-agent.ts` | Infrastructure | Configuration | Keep |

### `src/server/transfer/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `file-safety.ts` | Driven adapter | Adapter (file transfer) | Keep |
| `model-transfers.ts` | Driven adapter | Adapter (file transfer) | Keep |
| `transfer-error.ts` | Domain | Typed error | Extends `UswarmError` (done, B2) |

### `src/server/transfer/peer/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `disk-access.ts` | Driven adapter | Adapter (iroh transfer streams) | Keep |
| `download-verification.ts` | Driven adapter | Adapter (iroh transfer streams) | Keep |
| `file-download.ts` | Driven adapter | Adapter (iroh transfer streams) | Keep |
| `manifest-builder.ts` | Driven adapter | Adapter (iroh transfer streams) | Keep |
| `peer-workers.ts` | Driven adapter | Adapter (iroh transfer streams) | Keep |
| `snapshot-transfer.ts` | Driven adapter | Adapter (iroh transfer streams) | Keep |
| `transfer-client.ts` | Driven adapter | Adapter (iroh transfer streams) | Keep |
| `transfer-manifests.ts` | Driven adapter | Adapter (iroh transfer streams) | Keep |
| `transfer-protocol.ts` | Driven adapter | Adapter (iroh transfer streams) | Keep |
| `transfer-server.ts` | Driven adapter | Adapter (iroh transfer streams) | Keep |

### `src/server/transfer/torrent/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `allows-live-dht.ts` | Domain | Policy | Keep |
| `bep33-bloom.ts` | Driven adapter | Adapter (BitTorrent) | Keep |
| `hub-verification.ts` | Driven adapter | Adapter (BitTorrent) | Keep |
| `magnet-index.ts` | Driven adapter | Adapter (BitTorrent) | Keep |
| `magnet-links.ts` | Driven adapter | Adapter (BitTorrent) | Keep |
| `swarm-scrape.ts` | Driven adapter | Adapter (BitTorrent) | Keep |
| `torrent-client.ts` | Driven adapter | Adapter (BitTorrent) | Keep |
| `torrent-downloads.ts` | Driven adapter | Adapter (BitTorrent) | Keep |
| `torrent-index.ts` | Driven adapter | Facade over `torrent/` | Keep |
| `torrent-seeds.ts` | Driven adapter | Adapter (BitTorrent) | Keep |
| `torrent-throttles.ts` | Driven adapter | Adapter (BitTorrent) | Keep |
| `udp-tracker-scraper.ts` | Driven adapter | Adapter (BitTorrent) | Keep |
| `web-seed.ts` | Driven adapter | Adapter (BitTorrent) | Keep |

### `src/shared/economy/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `activity.ts` | Shared domain | Functional core (pure functions) | Keep |
| `credits.ts` | Shared domain | Functional core (billing) | Keep |
| `money.ts` | Shared domain | Functional core (pure functions) | Keep |
| `pricing.ts` | Shared domain | Functional core (pure functions) | Keep |
| `provider-score.ts` | Shared domain | Functional core (pure functions) | Keep |
| `receipts.ts` | Shared domain | Functional core (pure functions) | Keep |
| `spot-check.ts` | Shared domain | Functional core (pure functions) | Keep |
| `standing.ts` | Shared domain | Functional core (pure functions) | Keep |

### `src/shared/models/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `listings.ts` | Shared domain | Functional core (pure functions) | Keep |
| `model-name.ts` | Shared domain | Functional core (pure functions) | Keep |
| `model-status.ts` | Shared domain | Functional core (pure functions) | Keep |
| `quantization.ts` | Shared domain | Functional core (pure functions) | Keep |
| `standard-copy.ts` | Shared domain | Functional core (pure functions) | Keep |

### `src/shared/protocol/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `api-client.ts` | Shared contract | Generated client (Gateway), from `docs/openapi.yaml` | New (SDK-2): regenerate with `npm run api:client`, never edit |
| `identity.ts` | Shared contract | Cryptographic identity | Keep |
| `inference-request.ts` | Shared contract | Wire contract: the inference request and routing (DTOs + validators) | Keep |
| `node-state.ts` | Shared contract | DTO (the node's state) | New (SDK-3) |
| `payment-wire.ts` | Shared contract | Wire contract: DTOs + validators ("parse, don't validate") | Keep |
| `protocol.ts` | Shared contract | Wire contract: DTOs + validators | Keep; the inference request and routing are in `inference-request.ts` (done) |
| `sse-events.ts` | Shared contract | Stream parser | Keep |
| `wire-session.ts` | Shared contract | Session protocol (signed frames) | Keep |

### `src/shared/ui/`

| File | Layer | Pattern | Change |
|---|---|---|---|
| `conversations.ts` | Shared presentation | Pure view helpers | Keep |
| `escape-html.ts` | Shared presentation | Output encoding (escaping) | Becomes the Trusted Types policy (F6) |
| `explore.ts` | Shared presentation | Pure view helpers | Keep |
| `markdown.ts` | Shared presentation | Sanitizing renderer | Keep |
| `model-view.ts` | Shared presentation | Pure view helpers | Keep |
| `table-sort.ts` | Shared presentation | Pure view helpers | Keep |

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [Development](21-development.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [TypeScript migration: findings and plan](23-typescript-migration.md) →
