# Contributing

Bug reports and pull requests are welcome. For a security problem, read [SECURITY.md](SECURITY.md) first and do not open a public issue.

## Before you start

- [Development](docs/21-development.md) has the project layout and how to run each test suite. `npm test` needs Node.js 22.18 or newer and llama.cpp's `llama-server` and `llama-gguf-split` on `PATH`.
- [AGENTS.md](AGENTS.md) holds the commands, what to keep in step with each change, the structure and naming rules, and how the code fits together: read the notes for the part you are changing. `CLAUDE.md` and `GEMINI.md` load it for Claude Code and Gemini CLI.
- For anything larger than a fix, open an issue first, so we can agree on the approach before you write it.

## What a change needs

- **A test that fails without it.** A bug fix starts with a test that reproduces the bug. Tests use real pieces: a real `llama-server` with the small model in `tests/fixtures`, real nodes, a local Nostr relay and DHT, and the real desktop app through Playwright. Nothing is mocked. Some tests also run real models named by environment variables (`SIDECAR_TOOL_MODEL`, `SIDECAR_THINKING_MODEL`, `SIDECAR_VISION_MODEL`); they are skipped without them.
- **No tests that reach public servers.** Every test node names its relays and DHT entry points, as the existing tests do.
- **Rules in one place.** What a request is billed for is `billedRequest` in `src/shared/economy/credits.ts`, prices and what tokens cost at one (`cost`) are `src/shared/economy/pricing.ts`, credit lines are `src/shared/economy/standing.ts`, and so on. Change a rule there, not at a call site.
- **Docs that still match.** A change to how someone installs, runs or configures a node updates the page in `docs/` that describes it.
- **`npm test` passing**, plus `npm run test:install` for a change to `scripts/install.sh`, and `npm run typecheck` reporting 0 errors (CI's `typecheck` job fails otherwise).
- **A row in the [repository guide](docs/25-repository-guide.md)** for every file you add, move, rename or delete, saying what it is for (`tests/packaging/repository-guide.test.ts` checks).
- **A line in [CHANGELOG.md](CHANGELOG.md)** under Unreleased for anything a user or operator would notice.
- **The repository's layout and naming**: a file goes in the folder of its domain (in the page, the folder of its screen) and is named after its main export, in kebab-case, never `utils`, `helpers` or the like (`tests/packaging/file-names.test.ts` checks); error classes end in `Error` (see section 3 of [docs/23-typescript-migration.md](docs/23-typescript-migration.md)); the server's core imports no adapter (HTTP, CLI, Electron), and the other backend rules are under Structure and naming in AGENTS.md. `.editorconfig` and `.gitattributes` keep formatting and line endings the same on every platform.
- **The page's rules** (`src/page/`): build a new button, chip, menu, dialog or table from the shared component for it rather than by hand; pass every value you write into HTML through `esc()`; put looks in the stylesheets under `src/page/styles/` as classes, never in a `style` attribute; use the color tokens of `tokens.css` instead of writing a color; and name new classes in BEM (`block__element--modifier`). AGENTS.md has the full list.

Everyone taking part follows the [code of conduct](CODE_OF_CONDUCT.md).

Commit messages use the imperative mood ("Retry a capability check that failed"), with a subject under 72 characters and a body that says why.

By contributing you agree that your work is released under the [MIT license](LICENSE).
