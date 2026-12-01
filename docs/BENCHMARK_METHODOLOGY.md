# Benchmark V2 Methodology

## 1. Train / Validation / Test Isolation & Leakage Prevention

- **Zero ID overlap:** `validate_dataset()` enforces globally unique question IDs across `train`, `validation`, `test`, and between text and image files.
- **Dynamic weights:** `DynamicWeightingStrategy.prepare()` accepts only `train` and `validation` questions (raising `ValueError` if any `test` item is passed), fits `DYN_MULT` via `autoquiz.engine.stats.load_dynamic_weights()`, freezes a local snapshot, and clears `DYN_MULT` before/after evaluating `test`.
- **Confidence calibration:** `calibration_metrics()` fits histogram binning (`autoquiz.engine.evaluation.fit_binning`) strictly on `validation` decisions and evaluates raw + calibrated Brier Score and ECE on `test`.

## 2. Classification & Failure Accounting

- **All-question accuracy:** `correct / total_questions`. Timeouts, HTTP errors, refusals (`CANNOT`), and unmappable replies stay in the denominator (`correct=False, answered=False`).
- **Answered accuracy & coverage:** `correct / answered_questions` and `answered_questions / total_questions`.
- **Macro & Micro F1:** Computed across all ground-truth labels; missing/invalid answers count as false negatives for their true class.

## 3. Confidence Normalization

- Raw strategy confidences are normalized to `[0, 1]` before Brier/ECE computation.
- Live `FullPipelineStrategy` and `WeightedVotingStrategy` convert `voting.confidence_score` (`5..99%`) via `conf / 100.0`, while `MajorityVotingStrategy` uses `top_votes / valid_votes`.
- Raw confidences are never claimed to be calibrated probabilities; calibrated probabilities come solely from validation-fitted histogram binning.

## 4. Latency & Cost Accounting

- **Latency:** Measured with `time.monotonic()`; reports `mean`, `median`, `p95` (linear interpolation), `min`, `max`, `requests_per_question`, `timeout_rate`, and `error_rate`.
- **Cost:** Driven by `benchmarks/pricing.json` (`version: 1.0.0`). If token usage (`input_tokens`/`output_tokens`) or numeric USD rates are unavailable (`null`), request and question costs are reported as `None` (`unknown`)—never coerced to `0.0`.

## 5. Statistical Comparison

- All strategies evaluate the exact same `test` question set (`paired_n`).
- Significance vs `Single Model` is measured using:
  - Exact two-sided **McNemar's test** (`mcnemar_p`)
  - **95% Bootstrap Confidence Interval** (`n_boot=1000`, seeded) on paired accuracy differences.

## 6. Image Benchmark Separation

Image recognition is evaluated separately on `benchmarks/datasets/v2/image_questions.jsonl` across four modes (`text_only`, `transcription`, `image_direct`, `full_pipeline`), reporting `transcription_accuracy`, `mean_cer` (Levenshtein character error rate), `mean_ter` (token error rate), `option_extraction_rate`, `accuracy`, `mean_latency_s`, and `failure_rate`.
