# CLAUDE.md

Read [AGENTS.md](AGENTS.md) first: it holds the invariants of this codebase (billing, receipts, routing, licenses, privacy, wire strings). This file adds one standing rule.

## Keep everything in step with the code, in the same change

A change is not done until every place that describes it says the same thing. Update them **in the same commit** as the code, never "later".

| When you change… | Also update |
|---|---|
| **An HTTP route, request or response field, status, error or limit** (`src/server/http/`, `src/shared/protocol/protocol.ts`) | `docs/openapi.yaml` (then `npm run docs:api:lint`), `docs/api.md`, the page's client if it calls it (`src/page/node-api/`), its tests (`tests/server/http/`), `CHANGELOG.md` |
| **A CLI command, flag, setting or environment variable** (`src/server/cli/`, `src/server/config/settings-store.ts`) | the command's help text, `docs/cli.md`, `docs/settings.md`, `docs/server.md` / `docs/install.md` where they show it, `scripts/install.sh` and `docker-compose.yml` if they pass it, `CHANGELOG.md` |
| **Exported API** (`startApp`, `NodeFacade`, `src/shared/**` exports, types) | its doc comment, `skills/uswarm/SKILL.md` and `llms.txt` if they describe it, `docs/api.md` samples, the tests that cover it |
| **A file's place or name** | every import, test, `STATIC_FILES` (for page files), `AGENTS.md`, `docs/` (including the trees in `docs/development.md` and `docs/typescript-migration.md`), `llms.txt`, `src/page/README.md` |
| **What a user, operator or agent sees** (UI, install, behaviour) | `README.md`, the matching page in `docs/`, `CHANGELOG.md` (Unreleased), `llms.txt` |
| **The page's served files** | `STATIC_FILES` in `src/server/http/http-server.ts`; keep `src/page/robots.txt`, `src/page/manifest.webmanifest` and the icons in `src/page/icons/` consistent with the page |
| **A peer message, frame or one of their fields** (`MESSAGES`/`FRAMES` in `src/shared/protocol/protocol.ts`) | `docs/protocol.md` (its test lists every type), and nothing else: `PeerMessage` is typed from the normalizer. Never rename a `type` or field that crosses the wire |
| **A rule or invariant** | `AGENTS.md`, and `CONTRIBUTING.md` if contributors must follow it |

Never change a string that crosses the wire or derives keys (`sidecar_v9`, `'sidecar iroh key'`, refusal texts, signing contexts) as part of a rename.

## Structure and naming (keep them)

- **Layout:** all code is in `src/`:
  - `src/server/<domain>/`
  - `src/shared/{protocol,economy,models,ui}/`
  - `src/page/` (layers `node-api/`, `store/`, `views/`: see `src/page/README.md`)
  - `src/desktop/`

  Python GPU workers are in `workers/`. A new file goes in the folder of its domain; no loose files at a folder's top.
- **Tests mirror `src/`:**
  - `tests/shared/`, `tests/server/<domain>/`, `tests/desktop/`, `tests/regressions/`, `tests/fuzz/`, `tests/packaging/`;
  - shared helpers in `tests/support/`, Docker suites in `tests/docker/`.

  A test file is named after the module it tests.
- **Names:**
  - A file is named after its main export, in kebab-case.
  - Classes are named for what they are.
  - Every error class ends in `Error`.
  - Exports are named, never default.
- **TypeScript only** (except `workers/` and the launchers in `tests/support/cluster/bin/`):
  - Use erasable syntax only, `import type` for types, and `.ts` import extensions.
  - `npm run typecheck` must stay at **0 errors**.

## Before you call a change done

1. `npm run typecheck` reports 0 errors.
2. The tests for what you touched pass (`node --test <file>`), or fail exactly as on `main`, with the reason stated.
3. `npm run docs:api:lint` passes if you touched the API.
4. `git grep` finds no old path, name or `.js` reference to what you renamed or moved.
5. The pull request's title and its "Status (kept current)" checklist describe what is now in it. Keep one PR per effort, and check it is still open before pushing.
