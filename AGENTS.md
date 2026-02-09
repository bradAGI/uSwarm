# AGENTS.md - Operational Guidance for Ralph Workers

This file is loaded by every Ralph iteration. Update it with learnings.

## Project Commands

```bash
test_cmd="uv run pytest tests/ -v"
lint_cmd="ruff check ."
run_cmd="uv run modeltorrent.py"
```

## Patterns That Work

## Patterns to Avoid

## Codebase Notes
 - App requires qBittorrent with Web API enabled (default http://172.29.96.1:8080) and a llama.cpp binary for inference.
 - Web UI served via FastAPI at http://127.0.0.1:8001 with dark-themed SPA in static/index.html.
 - REST API at /api/* for UI operations; peer inference API at /infer/* on port 8002.
 - Business logic is in modeltorrent.py (SettingsStore, ModelDB, QbClient, etc).
 - Tests use FastAPI TestClient via conftest.py app_client fixture.
 - PEP 723 single-file format; use `uv run` to auto-install deps.
 - wllama Memory64: when constructing WebAssembly.Memory in worker code, use BigInt page counts and `address: 'i64'` to avoid BigInt conversion errors.
 - wllama Memory64: pass BigInt pointers into `_wllama_action`; `_malloc` wrappers return Number in JS, so wrap `sPtr` with `toBig()` before calling.
