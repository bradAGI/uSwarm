# TypeScript version and references

Status: **adopted.** The decision record for the TypeScript migration ([22-typescript-migration.md](22-typescript-migration.md)), applied in the same change. Checked on 2026-12-14.

## Decision

| What | Choice | Why |
|---|---|---|
| Compiler | **TypeScript 7.0** (`typescript@~7.0.2`, the `latest` tag on npm on 2026-12-14) | First stable release of the native (Go) compiler, out since 2026-07-08. About twice as fast on this repository, with the same findings (below) |
| Version range | `~7.0.2` (patch updates only) | 7.1 was at release candidate (`7.1.1-rc`) on 2026-12-14. Move to it deliberately once it is stable, not through a caret range |
| Node types | `@types/node@22` | `engines.node` is `>=22.18`, and the types should not offer APIs the oldest supported Node lacks. Electron 45 runs Node 24, a superset |
| Fallback | `@typescript/typescript6` | The compatibility package Microsoft publishes for tools that need the old JavaScript API. Only if a tool we adopt cannot use 7.0 |

**Not chosen:**
- **TypeScript 5.9.** Phase 1 of the migration first pinned `^5.9.3`. That was the wrong default: it is two majors behind.
- **TypeScript 6.0.** It is the last JavaScript-based compiler and a bridge release. Its deprecations are hard errors in 7.0, so there is no reason to land on it.
- **The `7.2.0-dev` nightlies**, which are not for a project dependency.

## Measured on this repository

Measured with phase 1's `tsconfig.json`, when the code was still JavaScript (`allowJs`, `checkJs`, `noEmit`, `module: nodenext`, over the folders then called `lib/`, `server/` and `desktop/`). Today's `tsconfig.json` checks `src/`, `tests/` and `scripts/`, all TypeScript, and no longer sets `allowJs` or `checkJs`.

| | TypeScript 5.9.3 | TypeScript 7.0.2 |
|---|---|---|
| Errors, default settings | 210 | **190** |
| Errors, `--strict` | 4,683 | **4,682** |
| Wall time, `tsc -p .` (2 runs, Windows) | 4.0 s / 6.1 s | **1.8 s / 2.2 s** |

What changed between the two:
- **20 fewer errors**, mostly TS2339 (property does not exist on the inferred type). 7.0's rewritten JavaScript checker infers more of these objects correctly.
- **18 new TS2810 errors**, in 10 files (6 in `server/pirateface.js`, now `src/server/transfer/torrent-index.ts` and `src/server/transfer/torrent/`). An untyped `new Promise(...)` whose `resolve` is called with no argument now needs a hint: `/** @type {Promise<void>} */`. This is one of 7.0's documented JavaScript-checking changes, and the fix is a one-line comment each.
- **Our `tsconfig.json` sets every option it relies on explicitly** (`strict`, `types`, `module`, `target`), so the new defaults 7.0 inherits from 6.0 change nothing for us. None of 6.0's deprecated flags are used.

## Runtimes the migration targets

| Runtime | Node | Runs `.ts` by type stripping? |
|---|---|---|
| CLI node (`engines.node: >=22.18`) | 22.18 and up | Yes from Node **22.18**, by default; earlier 22.x needs a flag |
| Desktop app (Electron 45; `^45.7.0` in `package.json`) | 24.23.0 in Electron 45.7.0 (checked with `ELECTRON_RUN_AS_NODE` on 2026-12-15) | Yes (`process.features.typescript` is `strip`) |

So `.ts` files run with **no build step** in both. To allow that, the project:
- requires Node 22.18 or newer (`engines.node: >=22.18`);
- writes only erasable syntax, enforced by `erasableSyntaxOnly: true` (no `enum`, no `namespace`, no constructor parameter properties);
- imports with `.ts` extensions (`tsconfig.json` sets both `allowImportingTsExtensions` and `rewriteRelativeImportExtensions`).

The page (`src/page/`, and the `src/shared/` files it loads) needs no build either: the node strips the types of the `.ts` files it serves to the browser, with Node's `stripTypeScriptTypes` (`src/server/http/read-page-file.ts`).

## Caveats

- **No stable programmatic API until 7.1.** Tools that load TypeScript as a library rather than running `tsc` cannot use 7.0 yet; typescript-eslint is the main example. This repository uses none of them today. Adopting one before 7.1 means pairing it with `@typescript/typescript6`.
- **Less JSDoc support.** 7.0 dropped some little-used JSDoc patterns, including the `@enum` and `@constructor` tags. Neither appears in this repository.
- **Editors** need the TypeScript 7 language service to show the same errors as `npm run typecheck`. VS Code: set "TypeScript: Select TypeScript Version" to the workspace version.

## Reference documents

These are the sources the migration follows. Prefer them over blog posts and third-party guides.

**Release notes**
- [Announcing TypeScript 7.0](https://devblogs.microsoft.com/typescript/announcing-typescript-7-0/) (2026-07-08)
- [Announcing TypeScript 7.0 RC](https://devblogs.microsoft.com/typescript/announcing-typescript-7-0-rc/) (2026-06-18)
- [Progress on TypeScript 7, December 2025](https://devblogs.microsoft.com/typescript/progress-on-typescript-7-december-2025): the JavaScript and JSDoc checking rewrite and what it dropped

**Language and configuration**
- [TSConfig reference](https://www.typescriptlang.org/tsconfig): every option in `tsconfig.json`
- [Modules reference](https://www.typescriptlang.org/docs/handbook/modules/reference.html): `module`/`moduleResolution: nodenext`, ESM in Node
- [Type checking JavaScript files](https://www.typescriptlang.org/docs/handbook/type-checking-javascript-files.html): how `checkJs` reads plain JavaScript (phase 1 only; no file is JavaScript now)
- [JSDoc reference](https://www.typescriptlang.org/docs/handbook/jsdoc-supported-types.html): the annotations used while files were still JavaScript (phase 1 only)

**Runtimes**
- [Node.js: Modules: TypeScript](https://nodejs.org/api/typescript.html): type stripping, erasable syntax, import extensions
- [Electron release timelines](https://www.electronjs.org/docs/latest/tutorial/electron-timelines): the Node version each Electron major bundles
- [`@types/node` on DefinitelyTyped](https://github.com/DefinitelyTyped/DefinitelyTyped/tree/master/types/node)

## Applied

`typescript` moved from `^5.9.3` to `~7.0.2`, the 18 TS2810 hints were added, and the migration went on to make every file TypeScript with `npm run typecheck` at zero errors ([22-typescript-migration.md](22-typescript-migration.md)).

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [TypeScript migration: findings and plan](22-typescript-migration.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [Repository guide](24-repository-guide.md) →
