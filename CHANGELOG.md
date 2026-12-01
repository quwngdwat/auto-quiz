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
- API keys in the system credential store; history opt-out, retention and delete.
- Retry with backoff, concurrency limit, cancel, request counters.
- Benchmark runner and dataset; architecture and threat-model documents; CI and release workflows.
### Fixed
- Ollama cloud-hosted models are no longer treated as local.
