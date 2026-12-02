# Changelog
Format: Keep a Changelog; versions follow Semantic Versioning.

## [2.0.0] - unreleased
### Changed (breaking)
- Start with `py run.py` (was `py autoquiz.py`); code is the `autoquiz` package under `src/`.
- Cloud providers receive nothing until you agree.
- Default hotkey is F9 (a saved hotkey is kept) and the hotkey is no longer swallowed from other programs.
- "Caps Lock" removed from the hotkey presets.
- Repositioned as a transparent study tool.
### Added
- Fastest mode: local OCR triage, text-only fast path and async vision race with early cancellation (`triage.py`, `image_utils.py`, `pipeline.py`); Fast-mode images are now 720 px / JPEG 78 (was 1024 px / 82).
- Flowchart/diagram vision prompt, flowchart benchmark (`benchmarks/flowchart_evaluator.py`, 5 generated images) and `tests/test_pipeline_latency.py`.
- API keys in the system credential store; history opt-out, retention and delete.
- Retry with backoff, concurrency limit, cancel, request counters.
- Benchmark runner and dataset; architecture and threat-model documents; CI and release workflows.
### Fixed
- Ollama cloud-hosted models are no longer treated as local.
