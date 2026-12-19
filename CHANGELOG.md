# Changelog
Format: Keep a Changelog; versions follow Semantic Versioning.

## [2.0.0] - unreleased
### Changed (breaking)
- Start with `py run.py` (was `py autoquiz.py`); code is the `autoquiz` package under `src/`.
- Cloud providers receive nothing until you agree.
- Default hotkey is F9 (a saved hotkey is kept) and the hotkey is no longer swallowed from other programs.
- "Caps Lock" removed from the hotkey presets.
- Repositioned as a transparent study tool.
### Security
- Benchmark artifacts no longer hold credentials (V6 P2 Phase A hardening): endpoints are stored through `sanitize_endpoint` (no username, password, query, fragment), and the checkpoint-header and manifest writers refuse a credential (`benchmarks/artifact_guard.py`). Artifacts written earlier may hold a `user:password@` URL: see `docs/BENCHMARK_METHODOLOGY.md`.
### Added
- Latency program (LAT-0..LAT-5, see `docs/LATENCY_BASELINE.md` and `docs/LATENCY_REPORT.md`):
  - Per-turn numeric `Timeline` (`engine/timing.py`), `on_first_byte` hook, `Metrics` p50/p95 `latency_samples` (schema 2 compatible, bounded 200 samples/model), and opt-in `benchmarks.latency_live` (`--plan-only`, explicit `"yes"` confirmation, cold vs warm `HEAD` probe).
  - Async post-answer publish (`AUTOQUIZ_ASYNC_PUBLISH=1`, flushed in `Solver.close()`), faster active UI polling (`AUTOQUIZ_POLL_MS=30` active / `100` idle), `next_wakeup` in `iter_done` (capped 0.15 s for Stop), and opt-in `WDA_EXCLUDEFROMCAPTURE` helper (`AUTOQUIZ_CAPTURE_EXCLUDE_SELF=0`, Windows-only fallback).
  - Unified OCR config (`preprocess_for_ocr`, `tesseract_read`) shared between triage and `ocr_fallback`; `CACHE_SCHEMA` bumped to `3`; OCR triage result reused by `Solver._screen_text`.
  - Removed 80 ms OCR cliff (`AUTOQUIZ_OCR_BUDGET=0.45`, `AUTOQUIZ_OCR_HEAD_START=0.08`), lowered `FAST_PATH_TIMEOUT` to `0.7`, added `openai/gpt-oss-120b` backup fast target, added `effort` override on `GenerateRequest` (default `None` preserves existing bodies), leaned `FAST_TEXT_PROMPT`, and stopped fast-path SSE stream on closing quote of `"answer"` (`AUTOQUIZ_STREAM_EARLY_STOP=1`).
  - Content-free `HEAD` keep-warm (`registry.warm_allowed_providers`) every ~25 s and on hotkey press, restricted to `allowed` providers with keys and stopped on `Solver.close()`.
  - Parallel preliminary voter in Accurate mode (`AUTOQUIZ_PRELIM_ENABLED=1`, `AUTOQUIZ_PRELIM_EARLY_STOP=0`) emitting `("prelim", ...)` and `("prelim_changed", True)` with `"change"` sound; preliminary answers are never cached or added to `history.answers`.
  - Domain-aware effort and latency-based target ranking (`engine/routing.py`) for fast/prelim paths; `qwen/qwen3.8-27b` excluded from the fast vision race by default (`AUTOQUIZ_FAST_EXCLUDE_QWEN=1`).
- Phase A hardening: config schema 3. The source fingerprint covers every `.py` file of `autoquiz` and `benchmarks` (it missed `pipeline.py`, `triage.py`, `image_utils.py` and `capture/`); `provider_identity` records which account a key belongs to (label or keyed HMAC, never the key) and a resume under an unidentified account is refused unless `--allow-unknown-identity`. Schema 2 checkpoints are refused. Tests: `tests/test_secret_redaction.py`, `tests/test_provider_identity.py`, `tests/test_resume_mutations.py`.
- Benchmark resume integrity (V6 P2 Phase A): config schema 2 (now 3) records the strategy -> models -> parameters mapping, a hash of every source file that can change a result, Python/dependency versions, provider endpoints and the bytes of every scored image; serialisation is strict. A checkpoint needs one header on its first line (schema, created_at, full config, fingerprints, source revision, strategy map) and every row carries a hash bound to the fingerprint. Schema 1 checkpoints are refused (left untouched). Mutation tests: `tests/test_resume_mutations.py`.
- Benchmark evidence (V6 P1): ground truth records with verification status and method (a model's answer is never a label); split manifest with per-split hashes and a duplicate/near-duplicate check; test-set lock with versioned history; fitted-state fingerprints that reject a strategy that learns while it is scored; `--live` shows a plan and needs confirmation (`--plan-only`, `--confirm-plan`); `Verify experiment artifacts` workflow (no secrets, no live calls); per-attempt provider ledger, including rate limits, timeouts, cancellation and resume.
- Fastest mode: local OCR triage, text-only fast path and async vision race with early cancellation (`triage.py`, `image_utils.py`, `pipeline.py`); Fast-mode images are now 720 px / JPEG 78 (was 1024 px / 82).
- Flowchart/diagram vision prompt, flowchart benchmark (`benchmarks/flowchart_evaluator.py`, 5 generated images) and `tests/test_pipeline_latency.py`.
- API keys in the system credential store; history opt-out, retention and delete.
- Retry with backoff, concurrency limit, cancel, request counters.
- Benchmark runner and dataset; architecture and threat-model documents; CI and release workflows.
- Streaming answers on the overlay (SSE, Fastest + Auto); cancel closes the connection.
- Offline question bank (`storage/question_bank.py`, opt-in, SQLite + in-memory trigram index) for answers you confirmed.
- Multi-monitor regions (`{"box", "monitor"}`) and named region presets.
- llama.cpp / vLLM through `OLLAMA_HOST` (model discovery falls back to `/v1/models`).
### Security
- Settings lists the remote Ollama addresses you allowed, each with a Revoke button (effective on the next request; the next Start asks again).
- Ollama at a non-loopback address (LAN or internet) needs explicit per-address consent before it receives the screen; Ollama requests never follow redirects; URL credentials are masked in logs.
### Fixed
- The image benchmark no longer falls back to train/validation images when the dataset has no test images.
- `HistoryStore` and `Metrics` no longer swallow write errors: they are logged with the original traceback, shown in the log panel and returned (`append()` -> bool); a result that could not be saved stays ungraded. Startup purge and reads no longer raise on a permission error.
- A failing cache or question bank is logged and treated as a miss instead of aborting the answer.
- The validation pass of the `dynamic` benchmark strategy used weights fitted on validation; it now uses train-only weights.
- Flaky tests: model calls left running by one test no longer reach the next test's fakes.
- `has_ocr=False` now disables every local OCR path (text-model path and hybrid triage); OCR is read once per screenshot.
- Tests no longer leak environment variables between each other.
- The perceptual cache no longer returns an answer on pHash similarity alone: a hit needs the same OCR text fingerprint and an unchanged screen layout, expires after `AUTOQUIZ_PHASH_TTL`, and figure questions are never cached by pHash.
- Ollama cloud-hosted models are no longer treated as local.
### Benchmark
- Adaptive per-question weighting (`engine/adaptive.py`, `engine/domain.py`) with strategies `adaptive_base`, `domain`, `confidence`, `complementarity`, `adaptive`; `--strategy research`, `--share-responses`, `--domain-source`; bootstrap interval per strategy, paired comparisons and per-category differences; `ModelResponseRecord.confidence`.
- `engine/judge.py` (`pick_judge`) extracted from `Solver._decide_winner`.
- `benchmarks.leakage` (near-duplicate and duplicate-image audit), provenance levels, image checksum in the manifest, accuracy by language and question type, `benchmarks.perf_profile` (simulated providers).
