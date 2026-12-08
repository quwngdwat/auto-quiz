# Upgrade V5 Report

Date: 2026-12-04. Scope: `docs/UPGRADE_V5_BASELINE.md` (start) to this file (end). No commit, push, release or deploy was made.

**Read this first.** Every benchmark number in this repository comes from the deterministic MOCK providers. No live model was called. Mock results show that the code runs and that its statistics are wired correctly. They say nothing about how well any real LLM, or the adaptive weighting, performs.

## A. Summary

| Phase | Result |
|---|---|
| 1 Audit | `UPGRADE_V5_BASELINE.md`: 416 tests green at start, 8 claims checked (all confirmed), 6 extra findings (N1-N6). |
| 2 Adaptive weighting | `engine/adaptive.py`, `engine/domain.py`: per-question softmax weights from domain skill, calibrated confidence and complementarity; fallbacks; explanations; hyperparameters chosen on validation only. |
| 3 Benchmark | Five adaptive variants next to the four old baselines, on shared model answers; bootstrap CI, paired deltas, McNemar, per-domain deltas; `--strategy research`. Dataset unchanged (211 questions). |
| 4 Storage and consent | History and metrics write errors are reported, not swallowed; caches degrade to a miss; remote Ollama consents can be listed and revoked in Settings. |
| 5 Refactor | Only `pick_judge` was extracted (`engine/judge.py`). `pipeline.py` was NOT split (reason in `ARCHITECTURE.md`). |
| 6 Quality | 504 tests pass, ruff and mypy clean, compileall ok. Coverage, bandit, pip-audit could not run here. |
| 7 Performance | Orchestration overhead measured on simulated providers; one regression found and fixed. |
| 8 Docs | New `ADAPTIVE_ENSEMBLE_DESIGN.md`; ARCHITECTURE, SECURITY, TESTING, BENCHMARK_V2, BENCHMARK_V2_AUDIT, README, CHANGELOG, CI updated. |

Not done: the adaptive weights are not used by the live `Solver` (library and benchmark only). No live benchmark.

## B. Before / After

Only measured values. "Before" is the V4 zip delivered earlier.

| Item | Before (V4) | After (V5) | How measured |
|---|---|---|---|
| Tests | 416 pass | 504 pass | `pytest -q`, this sandbox |
| Flaky test, full-suite run under 4 busy CPU loops on 2 cores | 1 of 3 runs failed | 3 of 3 runs passed | small sample; cause fixed in `conftest.py` |
| ruff / mypy | clean | clean | `ruff check .`, `mypy` (60 source files) |
| Strategies in benchmark | 5 | 10 (5 legacy rows incl. full pipeline, 5 adaptive) | `benchmark_summary.md` |
| `engine/pipeline.py` | 826 lines | 822 lines | `wc -l`. Almost no change in size: failure wiring was added, `pick_judge` removed. |
| History/metrics write error | swallowed | logged once per message, shown in the log, `append()` returns bool | `test_storage_failures.py` |
| Ollama consent | no way to revoke | list and revoke in Settings | `test_ollama_revoke.py` |
| `dynamic` strategy validation | scored with weights fitted on validation (in-sample) | scored with train-only weights | regression test |
| Cold solve, simulated 30 ms providers | mean about 118-120 ms | mean 110.9 ms (median 108.9, p95 119.1) | `perf_profile --runs 20` |
| Warm exact cache | about 2.5-3.2 ms | 2.8 ms | same |
| Peak memory, cold | about 6043-6061 KiB | 6056 KiB | same; +320 KiB seen after the first V5 change, traced to a reference cycle and fixed |
| Adaptive fit / decision (181 questions, 4 models) | n/a | 1.96 ms / 0.029 ms median | same |

The cold-latency differences between V4 and V5 are inside run-to-run noise on a shared machine. I claim no speed-up and no slow-down.

## C. Dynamic Weighting

Formula: `w_i(q) = softmax(z_i)`, `z_i = alpha*R_i(d_q) + beta*C_i(q) + gamma*D_i(q)`, then 10% uniform mix and a 0.6 share cap (relaxed to 1/N when N is small). Full definitions, pseudocode, fallback table and leakage rules are in `ADAPTIVE_ENSEMBLE_DESIGN.md`.

- **R (domain skill):** log-odds of the model's accuracy in the question's domain, shrunk toward its global accuracy; falls back to global when the domain has fewer than 3 training questions or is `unknown`.
- **C (confidence):** per-model temperature scaling; needs at least 10 confidence reports, otherwise 0. **The current providers return no confidence and the prompts do not ask for it, so C is inactive in every run here.** The report says so when it is inactive.
- **D (complementarity):** shrunk net rescue rate (plurality with the model versus without it).
- **Hyperparameters:** grid over alpha, beta, gamma fitted on train, scored on validation, simplest setting within one standard error; refit on train+validation for test. Fit, select and prepare raise on test data.

What the evidence supports:
- On SIMULATED votes with built-in domain skill, domain-aware weights beat global weights by more than 3 points on held-out simulated data (unit test). This shows the code can exploit domain skill if it exists. It does not show that real models have it.
- On the MOCK benchmark (35 test questions) the full adaptive variant scored 94.3% against 97.1% for majority, weighted and dynamic: one question fewer, with a paired interval that includes 0 (`[-8.6%, +0.0%]`). The mock providers have no domain structure, so no gain was expected, and none is claimed.
- Complementarity and the validation choice are noisy at 37 validation questions.

## D. Benchmark

- Dataset: 211 questions (181 curated, 30 generated, 30 with images); train 109, validation 37, test 35. Checksum `8dd0e13a...`. Leakage check: 0 near-duplicate pairs, 0 duplicate images, 0 cross-split. The V5 task did not add questions: none were invented.
- Metrics: accuracy with bootstrap 95% CI, macro F1, ECE, latency, cost per question (`unknown` when pricing is missing), paired delta with bootstrap CI, exact McNemar, difference per domain. Brier, median/p95 latency and token counts are in each strategy's own section and in the CSV, not in the comparison table; Brier is empty when a strategy has no confidence to score.
- Mode: every table in this repository is `MOCK SIMULATION`; the summary header says so.
- Power: with 35 test questions, McNemar detects a +10 point edge about 13% of the time. About 150 test questions would be needed for roughly 80%. A run on this dataset is a sanity check, not evidence.
- Domain classifier: keyword rules, 31% of questions end up `unknown`, which triggers the global fallback.
- Not done: live provider run, a larger and domain-balanced dataset, a confidence-reporting prompt. The proposed dataset structure is in `BENCHMARK_V2.md`.

## E. Testing

| Check | Result |
|---|---|
| `pytest -q` | 504 passed (44.8 s) |
| `ruff check .` | All checks passed |
| `mypy` | no issues in 60 source files (one note: untyped body at `pipeline.py:379` is not checked) |
| `python -m compileall -q src benchmarks tests` | ok |
| `benchmarks.runner --strategy all` and `--strategy research`, mock, seed 42 | ran; outputs written |
| `benchmarks.leakage` | 0 findings |
| `benchmarks.perf_profile --runs 20` | ran (section B) |
| Coverage | NOT RUN: `coverage` is not installed and the sandbox has no network. CI runs `pytest --cov`. A stdlib trace earlier showed 95-100% line coverage on the new modules only; that is not a project-wide figure. |
| bandit, pip-audit | NOT RUN: not installed. Run them before relying on any security claim. |
| CI workflow | edited (adds the research mock run) but never executed here |

Mutation checks (change the code, expect a test to fail): rescue formula, judge choice, weakref listener. Where a mutant first survived (rescue, judge), a test was added until it failed. The `dynamic` validation fix has a regression test; I did not mutation-check it separately.

## F. Remaining Issues

1. No live benchmark. No claim about real accuracy, cost or latency of any strategy.
2. Test split is 35 questions; statistical power is too low to confirm a 10-point gain.
3. Confidence is not collected by the providers, so the confidence term never activates.
4. Adaptive weights are not wired into the running `Solver`; wiring needs a live result first.
5. `pipeline.py` is still 822 lines (`Solver` about 750). Next candidate: the tie/ranking and note-building part of `_decide_winner`, with characterisation tests first.
6. `HistoryStore.clear()` (user "delete all") can still raise on a permission error; `Metrics.__init__` loading still swallows read errors.
7. `select_config` is noisy at 37 validation questions; the one-SE rule reduces but does not remove this.
8. Domain classifier is keyword-based; 31% of questions are `unknown`.
9. Coverage, bandit and pip-audit results are unknown. CI/CD file has not run.
10. The flaky-test fix was checked with 3 loaded runs. That is evidence, not proof.

## G. Self-assessment

Scores are for what I can show today. Doing many tasks does not raise a score; evidence does. Scores are mine, not an external review.

| Category | Score /10 | Evidence for | Evidence against |
|---|---:|---|---|
| Architecture | 6.5 | New pure modules (`adaptive`, `domain`, `judge`, `failures`) with narrow interfaces; weakref fix for a cycle | `pipeline.py` 822 lines, essentially unchanged |
| Code quality | 7 | ruff/mypy clean, `Solver` behaviour preserved by 504 tests | Large methods remain (`solve_once` 138 lines) |
| Security | 7 | Revocable consent; storage errors go through `redact()`; existing redaction tests pass | bandit and pip-audit not run; `clear()` unwrapped; a request already sent cannot be recalled |
| Reliability | 7 | Write failures reported, caches degrade to a miss, straggler flake fixed and load-tested | Only 3 loaded runs; no live soak test |
| Testing | 7.5 | 504 tests, mutation checks, leakage guards | Coverage not measured here; CI not executed |
| Benchmark | 5.5 | Shared answers, CIs, paired tests, leakage check, honest mock labelling | 35 test questions, no live run, no domain-balanced set |
| Dynamic weighting | 5 | Formula, fallbacks, explanations, split discipline, unit tests on simulated data | No real-data evidence; confidence term inactive; not in the live app; mock result is slightly negative |
| Performance | 6 | Reproducible orchestration numbers, one regression found and fixed | Simulated providers only; ~200 ms cancel-poll latency unchanged |
| Documentation | 7.5 | Design doc with formulas, limits and hypotheses; updated architecture, security, testing, benchmark docs | Some metric columns (Brier, tokens) are not shown in tables; docs not reviewed by a second person |
| CI/CD | 6 | Workflow runs lint, types, tests, coverage, benchmark mock and leakage | Never run in this session; no dependency audit step |

The 9/10 target is not reached in any category. The nearest gap is evidence: a live run on a larger dataset would move Benchmark and Dynamic weighting the most.
