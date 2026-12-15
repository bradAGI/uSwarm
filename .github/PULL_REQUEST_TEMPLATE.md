## What and why

<!-- What this changes, and the problem it solves. Link an issue if there is one. -->

## Status (kept current)

<!-- One line per part of the effort, ticked when it is in this pull request. Keep it true as commits are added. -->

- [ ] ...

## How it was checked

<!-- Tests run (npm test, npm run typecheck, ...), and anything checked by hand. Say what was not run and why. -->

## Checklist

- [ ] `AGENTS.md` invariants still hold (billing, receipts, routing, licenses, privacy), and it is updated if a rule or a path changed
- [ ] No string that crosses the wire or derives keys changed (`sidecar_v9`, `'sidecar iroh key'`, refusal texts...)
- [ ] `npm run typecheck` reports 0 errors
- [ ] Tests added or updated for what changed
- [ ] For an API change: `docs/openapi.yaml` updated and `npm run docs:api:lint` passes
- [ ] For a rename or move: `git grep` finds no old path or name
- [ ] Docs and `CHANGELOG.md` (Unreleased) updated for anything a user or operator would notice
