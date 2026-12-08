# Testing

```bash
pip install -e ".[dev,ocr]"
python -m compileall -q src benchmarks tests
ruff check . && mypy
pytest --cov --cov-report=term-missing      # CI fails under 90 % (UI, main and screen capture are omitted from the measure)
python -m benchmarks.runner --dataset benchmarks/datasets/v2 --strategy all --seed 42 --mock --include-image
python -m benchmarks.leakage benchmarks/datasets/v2
python -m benchmarks.splits check --dataset benchmarks/datasets/v2        # split manifest, hashes, duplicates between splits
python -m benchmarks.ground_truth check --dataset benchmarks/datasets/v2  # label records, statuses and methods
python -m benchmarks.testlock check --dataset benchmarks/datasets/v2      # test set is the locked one
python -m evaluation.verify_experiment --experiment experiments/sample_mock_experiment --strict
python -m benchmarks.runner --dataset benchmarks/datasets/v2 --strategy research --seed 42 --mock   # baselines + adaptive ablation
python -m benchmarks.perf_profile --runs 20                       # simulated providers: orchestration cost only
```

- No test needs the network, an API key, Tesseract or a display (`tkinter` and `keyboard` are stubbed in `tests/test_ui.py`).
- Isolation: `tests/conftest.py` points `APPDATA`/`HOME` at a temp dir and restores `os.environ` after every test, so tests do not depend on order.
- Hangs: `faulthandler_timeout = 300` dumps all thread stacks if a test stalls; CI jobs have `timeout-minutes`.
- Concurrency: `test_concurrency.py` (history writes, TTL cache, one provider down, stop and pool shutdown), `test_cache_safety.py::test_m_*` (perceptual cache), `test_pipeline.py::test_concurrent_solvers`, `test_providers.py` (bounded concurrency, cancel), `test_streaming.py` (cancel closes the stream).
- Straggler isolation: a Solver leaves model calls running after the winner is known. They used to outlive their test and hit the next test's fake `SESSION.post` (`test_cancel_sends_nothing_and_interrupts_backoff` saw 3 calls instead of 1; reproduced with 4 busy CPU loops on 2 cores, and 1 of 3 full runs of the V4 suite failed that way). `tests/conftest.py` now waits for the Solver's pool futures before a test's patches are undone, and tests that count calls across two solves call `helpers.settle()`. Under the same load the suite then passed 3 of 3 runs; 3 runs is a small sample.
- V6 P1: `test_ground_truth.py`, `test_splits.py`, `test_test_lock.py` (lock, history, leaking strategy, evaluator), `test_live_cli.py` (plan, confirmation, no request before it), `test_workflow.py` (the verification workflow has no secret and no live call, and its commands pass here). Each was mutation-checked: reverting the guard makes the matching test fail.
- Adaptive weighting: `test_adaptive.py` (algorithm, on SIMULATED votes), `test_adaptive_benchmark.py` (strategies, leakage guards, paired reports; mock provider), `test_judge.py`.
- Storage and consent: `test_storage_failures.py` (permission, disk full mid-write, directory as file, unserialisable row, listener behaviour, broken caches), `test_ollama_revoke.py`.
- Mutation check used for the new safety tests: temporarily reverting the fix (OCR gate, consent gate, cache verification) must make the matching tests fail; it did.
- Property-based testing (Hypothesis) was not added: parametrized tests cover the normalization, cache-key and dataset cases, and a new dependency was not justified.
