# Engineering audit

Audit date 2026-12-03, repository state before the changes listed in `UPGRADE_REPORT.md`. Every finding below was
reproduced in the code or by a test before it was changed; claims that did not hold are listed separately.

## Baseline (before any change)

| Check | Result |
|---|---|
| `python -m compileall -q src benchmarks tests` | OK |
| `pytest -q` | 351 passed, 1 failed, 0 skipped |
| failing test | `test_ui.py::test_delete_all_resets_dynamic_weights_and_on_close_cleans_up`: the test stub for `tkinter.messagebox` had no `askyesno` (environment has no tkinter), so `monkeypatch.setattr` raised |
| order dependence | `test_pipeline.py::test_fast_mode_uses_jpeg_5s_timeout_and_async_solve` failed when `test_storage.py` ran first (see F6) |
| `ruff check .` / `mypy` | clean / clean (53 files) |
| `python -m benchmarks.runner --help` | works with `PYTHONPATH=src` (package not installed in the sandbox) |
| mock benchmark, all strategies, `--include-image` | runs, exit 0 |
| `pytest --cov`, `bandit`, `pip-audit` | not runnable here: modules not installed, no network (environment issue, not a project issue; CI installs them from the `dev` extra) |

## Findings

| # | Severity | Finding | Files | Root cause | Status |
|---|---|---|---|---|---|
| F1 | High | `has_ocr=False` did not switch OCR off. The text-model path called `ocr_reader` directly and the hybrid fast-path triage used the global Tesseract flag. `FullPipelineStrategy` (which passes `has_ocr=False`) therefore called Tesseract when installed. Verified: reverting the fix makes 8 of the 9 new tests fail, including a fake Tesseract that counts calls | `engine/pipeline.py` | OCR gate lived in the callers, not in the one function that reads | Fixed: all OCR goes through `Solver._screen_text` (honours `has_ocr`, one read per screenshot, lock, narrow exception handling) and `Solver._triage` |
| F2 | High | Any `OLLAMA_HOST` was treated as local: the screenshot went to a LAN or internet host without a prompt | `core/config.py`, `engine/pipeline.py`, `ui/app.py` | Ollama was exempt from the cloud consent flow because it was assumed to be localhost | Fixed: `classify_endpoint` (urlsplit + `ipaddress`), `Solver.ollama_permitted` gate in the only function that selects Ollama, per-address consent dialog |
| F3 | Medium | A 307/308 redirect from an Ollama endpoint would re-send the request body (the screenshot) to another host | `providers/base.py`, `providers/ollama.py` | `requests` follows redirects by default | Fixed for Ollama (`follow_redirects = False`); cloud providers unchanged |
| F4 | Medium | `redact()` did not mask `user:password@` inside URLs | `core/logger.py` | pattern list only covered keys and bearer tokens | Fixed |
| F5 | Medium | Perceptual cache returned answers on pHash similarity alone (measured: `5 + 3` vs `5 + 8` = 98.4 % similar) | `storage/cache.py` | similarity treated as equivalence | Fixed earlier in this series (OCR text fingerprint + layout check) |
| F6 | Medium | Tests leaked `os.environ` between each other: `monkeypatch` restored a value that `load_dotenv` had written | `tests/conftest.py` | the restore fixture was torn down before monkeypatch's own undo | Fixed: autouse `_restore_environ`, requested by `_isolate_user_data` so it is set up first and torn down last |
| F7 | Low | `HistoryStore.append` swallows `OSError` silently: a full disk loses history without a message | `storage/history_store.py` | storage layer has no logger | Open |
| F8 | Low | `engine/pipeline.py` is 826 lines and `Solver` mixes orchestration, caches, bank, OCR and consent | `engine/pipeline.py` | grown feature by feature | Assessed, not split (see below) |
| F9 | Medium | All 211 benchmark rows say `verified: true` but no row records who verified it or how; 181 are author-curated, 30 are generated | `benchmarks/datasets/v2`, `benchmarks/dataset.py` | one boolean used as evidence | Partly fixed: `provenance_level()` reports what is actually known; the flag is no longer evidence. Independent review of labels cannot be produced here |
| F10 | Low | Image files were not covered by the manifest checksum | `benchmarks/loader.py` | only the two JSONL files were hashed | Fixed: optional `images_sha256`, verified when present |
| F11 | Low | CI had no compile step, no job timeouts, no pip cache, no mock-benchmark smoke test, no artifacts | `.github/workflows/ci.yml` | | Fixed |

## Claims checked and found not (or only partly) true

- "UI depends directly on engine and provider internals": `ui/` imports `engine.pipeline.Solver`, `engine.stats`, `providers.registry` and reads `solver.cache/metrics/bank/last/running` (30 `self.solver.` accesses). It does not import individual providers. Coupling is real but shallow; not changed.
- "Circular imports": none found (`import autoquiz.engine.pipeline`, `benchmarks.*` and the UI module import cleanly; mypy clean).
- Broad exception handling: 11 `except Exception` in `src`. The ones in `triage.py`, `ollama_models.py` and `transcription.py` deliberately mean "fall back"; those in `ui/` guard Tk callbacks. Only the OCR path was narrowed because the spec asked for it.
- "Removing OCR speeds the benchmark up": measured and false for the mock benchmark (3.8-4.1 s with and without the fix, 2 runs each) because the mock executor transcribes, so Tesseract is rarely reached. The fix is a correctness and isolation fix, not a speed-up.

## `engine/pipeline.py` split: assessment

Possible seams are OCR/screen proof (`_screen_text`, `_verify_screen`, `_triage`), cache orchestration (exact, pHash, bank) and the consent gate. They were not extracted: tests and the benchmark assign `app.has_ocr`, `app.ocr_reader`, `app.ollama_target` and monkeypatch names in `engine.pipeline` after construction, so a split would change observable behaviour or force broad test rewrites, and the module is covered by 150+ tests that currently pass. Recommended first step if it is done later: move the cache lookups behind one `AnswerCaches` object with the same three calls (`lookup`, `store`, `invalidate`).
