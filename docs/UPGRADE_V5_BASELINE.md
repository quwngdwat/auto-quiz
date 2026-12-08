# Upgrade V5 - baseline (2026-12-03)

Measured on the repository as delivered in `auto-quiz-upgraded-v4.zip`, before any V5 change.

## 1. Baseline results

| Check | Result |
|---|---|
| `pytest -q` | 416 passed, 0 failed, 0 skipped (33 s) |
| `ruff check .` | clean |
| `mypy` (55 files) | no issues |
| `compileall src benchmarks tests` | OK |
| Coverage, `bandit`, `pip-audit` | not run: packages not installed and the sandbox has no network. They run in CI |
| Live benchmark | none exists; `benchmarks/reports/` is absent |

## 2. The eight claims in the brief, checked against the code

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Dynamic weighting rests on overall model performance | **Confirmed** | `engine/stats.py::load_dynamic_weights` keeps one multiplier per model name in `voting.DYN_MULT` (`0.4 + 1.2 * smoothed accuracy`, clamped to 0.5-1.6, min 8 graded rows). `benchmarks/strategies/dynamic_weighting.py` feeds it train + validation answers |
| 2 | Weights do not adapt per question | **Confirmed** | `voting.wt(name)` takes only the model name. Nothing in the question (domain, confidence, who else agrees) reaches the weight |
| 3 | Text test split is 35 English questions | **Confirmed** | test: 35 text (34 multiple choice, 1 open), all `en`; 7 per category. Image test: 6, all `en` |
| 4 | Very little Vietnamese | **Confirmed** | 6 of 181 text questions are `vi` (4 train, 2 validation, **0 test**); 0 of 30 image questions |
| 5 | `HistoryStore.append()` may ignore `OSError` | **Confirmed** | `history_store.py` `except OSError: pass`. Callers (`Solver._publish`, `Solver.label`) cannot tell that nothing was written. `Metrics.save()` has the same pattern |
| 6 | No convenient way to revoke remote-Ollama consent | **Confirmed** | consent lives in `quiz_config.json` (`ollama_remote_consent`); the only writer is `App._ensure_ollama_consent`. Settings has no list or revoke control, and a "no" answer is remembered forever through `ollama_remote_asked` |
| 7 | `pipeline.py` has too many responsibilities | **Confirmed, with a nuance** | 826 lines: OCR gating, cache lookup/store, question bank, consent gate, Ollama target discovery, provider fan-out, voting, history. Tests mostly use the public `Solver` API; five private members are touched (`_decide_winner`, `_submit_requests`, `_triage`, `_ol_names`, `_bank_id`) |
| 8 | No live benchmark strong enough to prove dynamic weighting helps | **Confirmed** | no live run exists; the mock executor uses fixed per-model accuracies with no domain structure, so even the mock cannot show a domain effect |

## 3. Problems found that the brief did not list

| ID | Finding | Severity |
|---|---|---|
| N1 | `DynamicWeightingStrategy.prepare()` fits on train **and validation**, then the runner scores validation to fit the confidence calibration table. Calibration is therefore fitted on data the weights have already seen (in-sample), which makes validation confidence look better than it is. Test is not touched | Medium (methodology) |
| N2 | `voting.confidence_score` shares the global multiplier with the weight, so "confidence" is a function of the weights rather than an independent signal | Low |
| N3 | Providers return text only (`GenerateResult` has no confidence), and the prompts never ask for one. A confidence-aware method has nothing to read in production today | High for Phase 2 scope |
| N4 | Per-domain sample sizes are small: train 21-23, validation 7-8, test 7 per category. A per-domain accuracy is very noisy without shrinkage toward the global rate | High for Phase 2 design |
| N5 | `Metrics.save()` swallows `OSError` silently | Low |
| N6 | Each benchmark strategy re-calls the providers, so two strategies compared on the same question can see different model answers. Paired tests then include LLM sampling noise | Medium (methodology) |

Not reproduced: nothing in the brief turned out to be false.

## 4. Plan

| Priority | Work |
|---|---|
| P0 | `engine/adaptive.py`: per-question weights from domain skill, calibrated confidence and complementarity; fitted on train/validation only; fallbacks and per-vote explanation; tests including a simulated ensemble where domain skill exists |
| P0 | Benchmark strategies for each baseline and ablation; response sharing so variants see identical model answers (N6); fit and validation separated (N1) |
| P1 | `HistoryStore` and `Metrics` report failures (log, return value, UI callback) without crashing |
| P1 | Consent list and revoke in Settings, effective immediately |
| P1 | Bootstrap confidence interval per strategy and per-domain deltas; reuse the existing Brier, ECE, McNemar, cost and latency code |
| P2 | `pipeline.py`: split only what the analysis supports |
| P2 | Performance measured before and after, docs, CI |

## 5. Constraints that shape the design

- Providers give no confidence, so the confidence term is optional input that is calibrated when present and contributes nothing, with the fallback recorded, when absent. No confidence is invented.
- With 7 to 8 validation questions per domain, domain skill is shrunk toward the model's global accuracy and used only above a minimum sample count.
- Dataset size stays at 211 questions; nothing is added without verified answers.
