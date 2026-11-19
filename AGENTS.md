# AGENTS.md - Operational Guidance for Ralph Workers

This file is loaded by every Ralph iteration. Update it with learnings.

## Project Commands

```bash
test_cmd="npm test && uv run pytest"
lint_cmd="uv run ruff check ."
run_cmd="uv run serve.py"
```

## Patterns That Work

## Patterns to Avoid

## Codebase Notes
 - The app is a static browser SPA: `index.html` holds the UI and wiring, `lib/*.js` the pure logic (ES modules, no build step).
 - `serve.py` (stdlib only) serves the app on http://localhost:8000 with COOP/COEP headers and bridges `/v1/chat/completions` to the open browser tab through `/api/pending` (long poll) and `/api/result`.
 - Inference runs in the browser with wllama 3.13.0, vendored in `vendor/wllama/`. Models live in OPFS, metadata and the peer key pair in IndexedDB, settings and chat history in localStorage.
 - Peers find each other through a WebTorrent beacon swarm and talk over the `sidecar_v2` wire extension: one unsigned `hello`, then signed frames (`lib/protocol.js`, `lib/identity.js`).
 - Every script and wasm file the page loads must be listed in `sw.js` PRECACHE and under a path `serve.py` allows; `tests/js/precache.test.js` and `tests/test_server.py` check both.
 - Browser tests (`tests/test_ui.py`) drive the real app with `tests/fixtures/stories260K.gguf`; the P2P test starts a local tracker from `tests/tracker.js` (needs `npm install`).
 - Model files travel as one torrent per model (`lib/model-swarm.js`). Pieces are read from and written to the model's own OPFS file through `lib/chunk-stores.js`; in-place writes need the worker in `lib/model-file-worker.js`. A download is kept only if its SHA-1 equals the model id.
 - A peer advertises each stored model as running (`can_infer`) or loadable on request (`can_load`), plus its free memory. `lib/capacity.js` decides what fits and what to unload; `loadForPeer` in `index.html` serializes those loads. The memory figure is the browser's coarse `navigator.deviceMemory`, not a measurement.
 - `server/node.js` is a headless peer (Node 22+) that serves one model from an OpenAI-compatible engine; it shares `lib/` with the browser. `--seed` offers GGUF files from disk. `tests/test_node.py` needs `llama-server` on PATH and, on Apple Silicon, runs `mlx_lm.server` too.
 - `desktop/main.js` is an Electron shell that serves the same files as `serve.py` over the `sidecar://` scheme (`npm run desktop`); the two allowlists are kept equal by `tests/js/desktop.test.js`. It has no API bridge. Do not use top-level await in it: Playwright's Electron loader deadlocks on it.
 - `wllama/` is the old 2.3.7 fork and is no longer loaded by the app.
