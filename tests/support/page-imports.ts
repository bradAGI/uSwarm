// Lets a test import the page's modules as Node files. The page imports src/shared/ at its URL
// (`/shared/...`, or `../shared/...` from src/page/components/), which tsconfig's rootDirs and the
// node's STATIC_FILES resolve to src/shared/; on disk that is no file under src/page/. This hook
// resolves such an import to the file the browser would get. Import this module first, then the
// page module with `await import(...)`, since static imports are resolved before any code runs.
import { registerHooks } from 'node:module';
import { fileURLToPath, pathToFileURL } from 'node:url';

// The repository's root (not taken from helpers.ts, which loads the whole node).
const ROOT = fileURLToPath(new URL('../..', import.meta.url)).replace(/[\\/]$/, '');

const PAGE_SHARED = pathToFileURL(`${ROOT}/src/page/shared/`).href;
const SHARED = pathToFileURL(`${ROOT}/src/shared/`).href;

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier.startsWith('/shared/')) return nextResolve(SHARED + specifier.slice('/shared/'.length), context);
    if (context.parentURL && /^\.{1,2}\//.test(specifier)) {
      const url = new URL(specifier, context.parentURL).href;
      if (url.startsWith(PAGE_SHARED)) return nextResolve(SHARED + url.slice(PAGE_SHARED.length), context);
    }
    return nextResolve(specifier, context);
  },
});

// The page module at `path` under src/page/ (such as `components/button.ts`).
export const pageModule = (path: string) => import(pathToFileURL(`${ROOT}/src/page/${path}`).href);
