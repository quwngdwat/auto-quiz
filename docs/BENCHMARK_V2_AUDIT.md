# Auto-Quiz Benchmark V2 Audit Report

> **Status update 2026-12-03.** Sections 1-4 below describe the repository *before* Benchmark V2 was built (the 2026-12-01 baseline) and are kept as history. Current state:
>
> - Dataset `v2` version 2.0.0: **211 questions** = 181 text (train 109 / validation 37 / test 35) + 30 rendered image questions (train 18 / validation 6 / test 6). Test split used for scoring: 35 text questions (34 multiple choice, 1 open), **all English**; the 6 Vietnamese questions are in train/validation. 35 questions give a wide confidence interval: differences of a few points between strategies are not statistically meaningful.
> - Provenance (`benchmarks/dataset.py: provenance_level`): 181 `author_curated` (no record of an independent reviewer), 30 `automatically_generated` (answers come from the image generator). `metadata.verified: true` on every row is a claim, not evidence. Nothing is "independently reviewed" or "human verified" in a documented way. The dataset was **not** grown to 500: no verified material exists and labels were not invented.
> - Leakage (`python -m benchmarks.leakage benchmarks/datasets/v2`): 0 near-duplicate pairs (char-trigram Jaccard >= 0.85), 0 duplicate images, 0 cross-split pairs. Manifest checks: SHA-256 of both JSONL files and (new) of all image files.
> - Reports now also break accuracy down by language and question type, and record the provenance counts in `benchmark_metadata.json`. Mock runs are labelled `execution_mode: mock` and their accuracy says nothing about real models. **No real (live) benchmark has been run for this document.**
> - Simulated-provider orchestration profile: `python -m benchmarks.perf_profile` (not a model-speed or accuracy measurement).
> - Test suite at this date: 416 passed, 0 failed, 0 skipped (it was 223 in section 1).
> - **2026-12-04 (V5):** adaptive strategies, bootstrap interval per strategy, paired comparisons and a fix for in-sample validation weights in `dynamic` (see `UPGRADE_V5_BASELINE.md`, `UPGRADE_V5_REPORT.md`). The dataset is unchanged.

**Date:** 2026-12-01  
**Target Repository:** `quwngdwat/auto-quiz` (`auto-solve` v2.0.0)

---

## 1. Current Architecture Overview

The existing repository follows a layered desktop package layout under `src/autoquiz/` with an initial offline evaluation module:

- `src/autoquiz/core/`: configuration constants (`MODELS`, `WEIGHTS`, `PROVIDERS`, `MODES`), custom exceptions (`RateLimited`, `Cancelled`), secret redaction (`redact`), and Windows audio cues.
- `src/autoquiz/capture/`: screen capture (`mss`), margin cropping and PNG/JPEG encoding (`image_processor.py`), and optional local Tesseract OCR fallback (`ocr.py`).
- `src/autoquiz/providers/`: `AIProvider` / `ChatProvider` abstraction (`base.py`) with concrete adapters (`groq.py`, `gemini.py`, `openrouter.py`, `cohere.py`, `ollama.py`), model discovery (`ollama_models.py`), and provider registry (`registry.py`). Bounded concurrency uses separate semaphores for cloud providers (`8` slots) and local Ollama (`2` slots).
- `src/autoquiz/engine/`:
  - `mathtext.py` & `normalization.py`: Unicode/LaTeX canonicalization (`math_key`, `signature`), answer extraction (`parse_answer`), option parsing (`parse_options`), and fuzzy option alignment (`resolve_answer`, `vote_key`).
  - `voting.py`: weighted tally (`tally`, `wt`), early stopping (`early_stop`), and live confidence heuristic (`confidence_score`).
  - `stats.py`: dynamic weight adjustment (`load_dynamic_weights`) from `quiz_history.jsonl` and human-readable accuracy summaries (`stats_text`).
  - `transcription.py`: hedged multi-model transcription with double-read agreement checking (`readings_agree`, `transcribe`).
  - `pipeline.py`: `Solver` orchestrating capture, TTL cache, parallel requests, transcription, voting, close-vote `#verify`, and history/metrics persistence.
  - `evaluation.py`: offline comparison math (`brier`, `ece`, `reliability`, `fit_binning`, `apply_binning`, `macro_prf`, `mcnemar_p`, `compare`, `to_markdown`).
- `src/autoquiz/storage/`: in-memory `TTLCache`, atomic JSON config store, JSONL `HistoryStore`, per-model request `Metrics`, and `SecretStore` (`keyring`).
- `src/autoquiz/benchmark.py`: simple CLI (`collect`, `report`) running against `benchmarks/dataset.jsonl`.
- `benchmarks/dataset.jsonl`: 60 self-written text multiple-choice questions (`30` `validation`, `30` `test`) across `math`, `cs`, `science`, `geography`, `history`, `vietnamese`, `logic`.
- `tests/`: 223 passing offline unit/integration tests (`~93.6%` coverage on `src/autoquiz/`), plus CI checks (`ruff`, `mypy`, `pytest --cov`, `bandit`, `pip-audit`, `gitleaks`).

---

## 2. Existing Reusable Benchmark Components

The following production components should be reused directly rather than reimplemented:

| Component | Location | Reuse in Benchmark V2 |
| --- | --- | --- |
| Answer parsing & alignment | `autoquiz.engine.normalization` | `parse_answer`, `parse_options`, `resolve_answer`, `vote_key`, `answer_key` |
| Weighted voting & confidence | `autoquiz.engine.voting` | `tally`, `wt`, `confidence_score`, `DYN_MULT` |
| Dynamic weight adaptation | `autoquiz.engine.stats` | `load_dynamic_weights`, `agrees` |
| Full production solver | `autoquiz.engine.pipeline` | `Solver` (`FullPipelineStrategy`) |
| Transcription & OCR | `autoquiz.engine.transcription`, `autoquiz.capture` | `transcribe`, `readings_agree`, `to_data_url`, `ocr_fallback` |
| Calibration & significance | `autoquiz.engine.evaluation` | `brier`, `ece`, `reliability`, `fit_binning`, `apply_binning`, `macro_prf`, `mcnemar_p` |
| Provider registry & redaction | `autoquiz.providers.registry`, `autoquiz.core.logger` | `get`, `GenerateRequest`, `GenerateResult`, `redact` |

---

## 3. Missing Capabilities & Limitations Identified

1. **No strategy comparison runner across all 5 methods:** `src/autoquiz/benchmark.py` only supports `collect` (flat per-model prompting) and offline `report` on stored JSONL files; it does not execute or compare `Single Model`, `Majority Voting`, `Weighted Voting`, `Dynamic Weighting`, and `Full Auto-Quiz Pipeline` under identical conditions.
2. **Dataset limitations:** `benchmarks/dataset.jsonl` has only 60 easy text questions, no `train` split (only `validation` and `test`), no difficulty labels, no explanations, no structured `options` map, no checksum/manifest versioning, and zero image questions.
3. **No token usage or cost tracking:** `GenerateResult` in `src/autoquiz/providers/base.py` returns `(name, text, seconds)` and discards the API `usage` payload (`prompt_tokens` / `completion_tokens`). `evaluation.py` expects flat user-supplied per-request prices and defaults missing prices to `0.0` (treating unknown cost as zero).
4. **Incomplete metrics:** `evaluation.py` lacks micro-F1, explicit coverage vs all-question accuracy separation in a unified strategy table, latency percentiles (`median`, `p95`, `min`, `max`), timeout/error rates, confidence distribution histograms, and bootstrap confidence intervals for accuracy differences.
5. **No test leakage isolation for dynamic weights:** `DYN_MULT` in `autoquiz.engine.voting` is module-global mutable state. Running `load_dynamic_weights` without isolating splits and freezing weights risks leaking test labels into subsequent runs.
6. **No separate Image Benchmark:** Transcription accuracy, character/token error rates, option extraction success, and image-to-answer end-to-end latency/accuracy are unmeasured.
7. **Limited CLI & reporting:** No `--strategy`, `--seed`, `--mock`, checkpoint resume, graceful Ctrl+C partial saves, or multi-format (`JSON`, `Markdown`, `CSV`, `metadata JSON`) report output.

---

## 4. Backward Compatibility & Architectural Notes

- `registry.call_llm(...)` returns a 3-tuple `(name, text, seconds)` used throughout `pipeline.py`, `benchmark.py`, and existing tests. Adding optional `input_tokens: int | None = None` and `output_tokens: int | None = None` fields to `GenerateResult` preserves `call_llm` while letting `registry.get(provider).generate(...)` expose token usage.
- Existing `src/autoquiz/benchmark.py` and `benchmarks/dataset.jsonl` must remain functional so `tests/test_evaluation.py` and existing CLI invocations do not break.
- `pyproject.toml` tracks package coverage under `src/autoquiz/` (`fail_under = 90`). Adding `benchmarks` to `pythonpath` in `pyproject.toml` enables testing `benchmarks/*` cleanly alongside `tests/`.

---

## 5. Files Requiring Modification vs Creation

### Modified Files
- `src/autoquiz/providers/base.py` & `src/autoquiz/providers/cohere.py`: extract optional `usage` (`input_tokens`, `output_tokens`) into `GenerateResult` without breaking `call_llm`.
- `pyproject.toml`: add `"."` to `pytest` `pythonpath` and include `benchmarks` in `mypy` checks.
- `README.md`: add Benchmark V2 overview, CLI commands, strategy descriptions, metrics, dataset breakdown, and mock vs live disclaimers.

### New Files
- `docs/BENCHMARK_V2_AUDIT.md`, `docs/BENCHMARK_V2.md`, `docs/BENCHMARK_METHODOLOGY.md`
- `benchmarks/` package:
  - `schemas/question.py`, `schemas/result.py`
  - `dataset.py`, `loader.py`, `pricing.json`
  - `cost_tracker.py`, `latency_tracker.py`, `metrics.py`, `evaluator.py`, `reporter.py`
  - `strategies/` (`base.py`, `single_model.py`, `majority_voting.py`, `weighted_voting.py`, `dynamic_weighting.py`, `full_pipeline.py`)
  - `image_benchmark.py`, `runner.py`
  - `datasets/v2/` (`manifest.json`, `questions.jsonl`, `image_questions.jsonl`, `images/*.png`)
- `tests/test_benchmark_v2.py` (unit, integration, image benchmark, and leakage-prevention tests).

---

## 6. Minimal Implementation Plan

1. Extend `GenerateResult` / `ChatProvider` / `CohereProvider` with optional token usage extraction and verify existing tests stay green.
2. Define Benchmark V2 schemas (`Question`, `StratifiedSplit`, `StrategyRunResult`) and build dataset validator/loader with duplicate detection, split overlap prevention, and manifest verification.
3. Build versioned `benchmarks/datasets/v2/` migrating all 60 legacy questions plus verified multi-category text questions and rendered synthetic image questions with ground-truth transcripts.
4. Implement the 5 strategies reusing `autoquiz.engine.*` and `autoquiz.providers.*` with deterministic mock providers and strict `DYN_MULT` leakage isolation.
5. Implement `metrics.py`, `latency_tracker.py`, `cost_tracker.py`, `evaluator.py`, `image_benchmark.py`, `reporter.py`, and `runner.py` CLI.
6. Add comprehensive unit, integration, and leakage tests; run `pytest --cov`, `ruff`, `mypy`, `bandit`; run real `--mock` end-to-end benchmark to generate verified mock reports; update documentation.
