# Upgrade report (2026-12-03)

Scope: the engineering-upgrade brief (audit, OCR, remote Ollama, testing, benchmark, refactor, performance, docs, CI). Nothing was committed, pushed or released.

## 1. Executive summary

- **Fixed:** `has_ocr=False` really disables OCR (it did not); a non-loopback Ollama no longer receives screenshots without per-address consent; Ollama requests refuse redirects; URL credentials are masked in logs; tests no longer leak environment between each other.
- **Added:** `docs/ENGINEERING_AUDIT.md`, `SECURITY.md`, `TESTING.md`; dataset leakage audit, provenance levels and image checksum; accuracy by language and question type; a simulated-provider performance profile; CI compile step, job timeouts, pip cache, mock-benchmark and leakage steps, coverage/mock-report artifacts.
- **Still open:** no live benchmark has been run; the benchmark has 211 questions (not 500) of which 35 text questions score the test split, all English; no label has a documented independent review; coverage and `bandit`/`pip-audit` could not be run here; `pipeline.py` was not split; `HistoryStore` still swallows `OSError` silently.

## 2. Files changed

| File | Change | Why / impact |
|---|---|---|
| `src/autoquiz/engine/pipeline.py` | `_screen_text`, `_triage`, `ollama_permitted`, consent hook; OCR keyed by screenshot | F1, F2. Behaviour with `has_ocr=True` unchanged |
| `src/autoquiz/core/config.py` | `classify_endpoint`, `is_local_endpoint`, `endpoint_origin` | F2 |
| `src/autoquiz/core/logger.py` | mask `user:pass@` in URLs | F4 |
| `src/autoquiz/providers/base.py`, `ollama.py` | `follow_redirects` flag (False for Ollama) | F3. Cloud providers unchanged |
| `src/autoquiz/ui/app.py` | per-address consent dialog before Start | F2 |
| `benchmarks/leakage.py` (new), `dataset.py`, `loader.py`, `evaluator.py`, `reporter.py`, `schemas/result.py`, `perf_profile.py` (new), `datasets/v2/manifest.json` | leakage audit, provenance, `images_sha256`, language/type breakdowns, perf profile | F9, F10. Old result files still load (new fields have defaults); manifest gained two keys, text checksum unchanged |
| `tests/conftest.py`, `test_ui.py` | environment restore ordering; stub `askyesno`; fake solver `bank` | F6 and the pre-existing failure |
| `tests/test_ocr_policy.py`, `test_ollama_consent.py`, `test_concurrency.py`, `test_benchmark_integrity.py` (new), `test_providers.py` | 9 + 38 + 4 + 11 tests; fakes accept `allow_redirects`, 2 redirect tests | regression protection |
| `pyproject.toml` | `faulthandler_timeout = 300` | hung tests dump stacks |
| `.github/workflows/ci.yml` | compile, timeouts, pip cache, mock benchmark, leakage, artifacts | F11 |
| `docs/*`, `README.md`, `CHANGELOG.md` | as listed in section 1 | consistency |

## 3. Bugs fixed

| Bug | Previous behaviour | New behaviour | Regression test |
|---|---|---|---|
| OCR ran with `has_ocr=False` | `Once(lambda: self.ocr_reader(img))` and a global-flag triage: Tesseract called by `FullPipelineStrategy` | no OCR call at all; one read per screenshot when enabled; empty text or OCR exception does not crash | `tests/test_ocr_policy.py` (reverting the fix fails 8 of 9) |
| Remote Ollama trusted | screenshot sent to any `OLLAMA_HOST` | nothing sent (not even the model list) until the address is approved | `tests/test_ollama_consent.py` (removing the gate fails 7) |
| Redirect carried the body | 3xx followed | 3xx is an error for Ollama | `test_providers.py::test_only_ollama_refuses_redirects`, `..._redirect_response_...` |
| Env leak between tests | `test_pipeline` failed after `test_storage` | order independent | full suite run twice and with files reversed |

## 4. Security improvements

See `docs/SECURITY.md`: endpoint classification (loopback / private / public / hostname / invalid, 26 cases tested including look-alike hosts), per-address consent with plain-`http` warning, no redirects, credential masking. Limits: no revoke button; hostnames are not resolved.

## 5. Testing results

| Metric | Before | After |
|---|---|---|
| Tests passed | 351 | 416 |
| Tests failed | 1 | 0 |
| Tests skipped | 0 | 0 |
| Coverage | not run (`pytest-cov` not installed here) | not run. A stdlib line trace of the new cache/consent/OCR tests showed every line of `classify_endpoint` and all but `PerceptualCache.clear` and the `TTLCache` helpers (covered by other test files) executed; this is not a coverage figure |
| Compilation | OK | OK |
| Lint (ruff) | clean | clean |
| Type checking (mypy) | clean, 53 files | clean, 55 files |
| Security scan | not run (bandit / pip-audit not installed, no network) | not run, same reason; both run in CI |

Test order: the suite was run twice in default order and `test_storage.py` before `test_pipeline.py`.

## 6. Benchmark results

- Mock only: `python -m benchmarks.runner --dataset benchmarks/datasets/v2 --strategy all --seed 42 --mock --include-image` completes (exit 0), `execution_mode: mock`, dataset 2.0.0, test split 35 text questions + 6 images. **Mock accuracy says nothing about real models and is not quoted here.**
- Real benchmark: **none run** (needs provider keys and cost).
- Statistical limits: n = 35 on the test split, all English, 34 multiple choice; confidence intervals are wide and no strategy ranking should be drawn from it.
- Dataset integrity: 211 questions; 0 near-duplicates, 0 duplicate images, 0 cross-split pairs; provenance 181 author-curated, 30 automatically generated.

## 7. Performance results

- No before/after speed-up is claimed. The OCR fix changed mock `--strategy full` wall time from 3.8-4.1 s to 3.8-4.1 s (2 runs each).
- `python -m benchmarks.perf_profile --runs 10` (simulated providers, 30 ms per call, 1280x720 blank image; orchestration only): cold all-providers mean 113 ms / median 110 / p95 141 (8.8 solves/s); warm exact cache mean 3.2 ms (100 % hit); one provider failing 112 ms; stopping after 50 ms returned in 228 ms mean (cancellation does not hang). Peak traced memory about 5.4-6.0 MiB. One run on one machine; no before measurement exists for these scenarios.
- Cache costs measured earlier in this series (1920x1080): exact key ~5 ms, pHash 7.6 ms, OCR ~230 ms.

## 8. Remaining issues

1. No live benchmark; dataset is 211 questions, not 500; labels lack documented independent review; Vietnamese appears only in train/validation (6 questions).
2. Coverage, `bandit`, `pip-audit` not run in this environment.
3. `engine/pipeline.py` (826 lines) not split; see the assessment in `ENGINEERING_AUDIT.md`.
4. `HistoryStore.append` ignores `OSError` silently.
5. No revoke control for remote-Ollama consent.
6. Hypothesis not added; no per-topic breakdown beyond the existing category table.
7. Windows-only paths (`keyboard`, DPI, tkinter UI) are untested here (no display, no Windows).

## 9. Self-assessment

| Category | Score | Basis |
|---|---|---|
| Architecture | 6.5 | clear package layout and no import cycles; `Solver` still large and the UI reads solver internals |
| Code quality | 7.5 | ruff and mypy clean, narrow handlers on changed paths; 11 broad handlers remain |
| Core functionality | 7.5 | two real defects fixed with failing-first tests; nothing re-verified against live providers |
| Reliability | 7.5 | order-independent suite, concurrency tests; silent history write failures remain |
| Testing | 8 | 416 tests, mutation-checked safety tests; no measured coverage here |
| Performance | 5.5 | profiled with simulated providers only; no real-provider measurements |
| Security | 7.5 | consent, classification, redirects, masking tested; no revoke UI, no scanner run here |
| Benchmark | 5.5 | integrity tooling good; data small, English-only test split, no live run |
| Documentation | 7.5 | audit/security/testing/upgrade docs match the code; no user-facing troubleshooting page added |
| CI/CD | 7 | timeouts, compile, mock benchmark, artifacts added; workflow not executed here |

The 9.0-9.2 target is not reached: benchmark, performance and architecture evidence is missing, and it would take live runs and independent label review rather than more code.
