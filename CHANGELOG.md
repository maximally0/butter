# Changelog

## fix/install-packages (this PR)

### Packaging — fresh-clone install works
- `pyproject.toml`: ship `butter`, `butter.providers`, and `butter.data`
  (was: stale `butter.audit` entry, installed package missing JSON fixtures).
- Package data now included: `butter.data/*.json` (crawler/platform fixtures)
  and `butter/report_templates/*`.
- Verified: `pip install -e .` from a fresh clone, plus `python -m build`
  wheel contains the data files.

### Audit fixes (all with regression tests in `tests/test_regressions.py`)
- SoV is mention-level (brand mentions / company mentions), not mixed units.
- Path traversal confined to project dir (`ExecutionError` on escape).
- Entity alias matching treats hyphen/space/underscore equally.
- Provider retries with backoff; `--retries`/`--workers` CLI flags (workers
  clamped, threading model documented).
- Gemini default model updated to one that works for new accounts.
- Strict `--provider` validation (unknown names raise `ValueError`).
- `rollback` requires applied status; honest message when nothing to do.
- All 7 per-module fetch caps replaced by one shared `crawl.read_capped()`.
- `measure noise` baselines are tagged and never surface as `latest_batch`.
- `ax audit` survives homepage fetch failure (no more `NameError`).
- MCP `tools/call` always replies, including a JSON-RPC error frame.
- Failed experiment runs restore `preregistered` instead of sticking `running`.
- `export` reports bad config cleanly instead of a traceback.
- Provider API bodies capped at 10 MiB (`read_json_capped`).
- `measure confidence` validates `0 <= successes <= n`, `n > 0`, `z > 0`.
- `classify_intent` dead fallback removed; `init` strips userinfo/port/path.
- Corrupt stored JSON raises `StoreError` with context instead of a raw
  `JSONDecodeError`.
