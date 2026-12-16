# Contributing

Bug reports and pull requests are welcome. For a security problem, read [SECURITY.md](SECURITY.md) first and do not open a public issue.

## Before you start

- [AGENTS.md](AGENTS.md) is the one guide for every contributor, person or agent: the commands, what to keep in step with each change, the structure and naming rules, and the codebase notes for the part you are changing. `CLAUDE.md` and `GEMINI.md` only load it.
- [Development](docs/20-development.md) has the project layout and how to run each test suite. `npm test` needs Node.js 22.18 or newer; tests that need more (llama.cpp's programs, which `npm run test:setup` downloads, Python, Hardhat's binary...) are skipped with the reason where it is missing, and `npm run test:doctor` lists what is.
- For anything larger than a fix, open an issue first, so we can agree on the approach.

## What a change needs

- **A test that fails without it.** Tests use real pieces: a real `llama-server` with the small model in `tests/fixtures`, real nodes, a local Nostr relay and DHT, and the real desktop app through Playwright. Tests that need real models are skipped without `SIDECAR_TOOL_MODEL`, `SIDECAR_THINKING_MODEL`, `SIDECAR_VISION_MODEL` and `SIDECAR_VISION_MMPROJ`; `node tests/models/fetch-models.ts <dir>` downloads them all.
- **No test that reaches a public server.** Every test node names its relays and DHT entry points.
- **Rules in one place.** Change a rule where it lives (`billedRequest` in `src/shared/economy/credits.ts`, `cost` in `src/shared/economy/pricing.ts`, credit lines in `src/shared/economy/standing.ts`), never at a call site.
- **The layout and naming rules** of AGENTS.md, Structure and naming. Tests check file names (`tests/packaging/file-names.test.ts`), that every page module is served (`tests/packaging/page-modules.test.ts`) and the page's stylesheet order (`tests/packaging/page-styles.test.ts`).
- **No renamed wire strings.** A string that crosses the wire or derives keys (`uswarm_v1`, refusal texts, the `uswarm` fields of replies) never changes within a protocol name; such strings change only all together, with a new protocol name (AGENTS.md).
- **Docs that still match**, in the same change: the page in `docs/` that describes it, `docs/openapi.yaml` for an API change (then `npm run docs:api:lint`), a row in the [repository guide](docs/24-repository-guide.md) for every file added, moved or deleted, and a line in [CHANGELOG.md](CHANGELOG.md) under Unreleased for anything a user or operator would notice.
- **Checks passing:** `npm test`, `npm run typecheck` at 0 errors, and `npm run test:install` for a change to `scripts/install.sh`.
- **One pull request per effort**, with its "Status (kept current)" checklist describing what is in it now.

## Commits

Commit messages use the imperative mood ("Retry a capability check that failed"), with a subject under 72 characters and a body that says why. `.editorconfig` and `.gitattributes` keep formatting and line endings the same on every platform.

Everyone taking part follows the [code of conduct](CODE_OF_CONDUCT.md). By contributing you agree that your work is released under the [MIT license](LICENSE).
