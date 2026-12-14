## What and why

<!-- What this changes, and the problem it solves. Link an issue if there is one. -->

## How it was checked

<!-- Tests run (npm test, npm run typecheck, ...), and anything checked by hand. Say what was not run and why. -->

## Checklist

- [ ] `AGENTS.md` invariants still hold (billing, receipts, routing, licenses, privacy), and it is updated if a rule or a path changed
- [ ] No string that crosses the wire or derives keys changed (`sidecar_v9`, `'sidecar iroh key'`, refusal texts...)
- [ ] `npm run typecheck` reports no more errors than before
- [ ] Tests added or updated for what changed
- [ ] Docs and `CHANGELOG.md` (Unreleased) updated for anything a user or operator would notice
