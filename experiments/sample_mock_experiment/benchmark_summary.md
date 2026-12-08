# Benchmark V2 Summary

> **Execution Mode:** MOCK SIMULATION (deterministic offline fakes — NOT real provider accuracy)

- **Timestamp (UTC):** `2026-12-06T14:35:42Z`
- **Software Version:** `2.0.0`
- **Dataset Version / SHA-256:** `2.0.0` (`c66b04faad63...`)
- **Splits Evaluated:** train `109`, validation `37`, test `35`
- **Seed:** `42`

## Strategy Comparison (Test Split)

| Strategy | Evaluated | Answered | Failed | Accuracy (All) | Accuracy (Answered) | Macro F1 | ECE | Mean Latency (s) | Cost/Question |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Single Model | 35 | 34 | 1 | 85.7% [71%, 97%] | 88.2% | 0.8685 | N/A | 0.2706 | unknown |
| Majority Voting | 35 | 35 | 0 | 97.1% [91%, 100%] | 97.1% | 0.9702 | 0.0679 | 0.3365 | unknown |
| Weighted Voting | 35 | 35 | 0 | 97.1% [91%, 100%] | 97.1% | 0.9702 | 0.0497 | 0.3365 | unknown |
| Dynamic Weighting | 35 | 35 | 0 | 97.1% [91%, 100%] | 97.1% | 0.9702 | 0.0577 | 0.3365 | unknown |
| Full Pipeline | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| Adaptive: global only (ablation base) | 35 | 35 | 0 | 97.1% [91%, 100%] | 97.1% | 0.9702 | 0.0780 | 0.3365 | unknown |
| Adaptive: + domain | 35 | 35 | 0 | 94.3% [86%, 100%] | 94.3% | 0.9436 | 0.0838 | 0.3365 | unknown |
| Adaptive: + confidence | 35 | 35 | 0 | 97.1% [91%, 100%] | 97.1% | 0.9702 | 0.0780 | 0.3365 | unknown |
| Adaptive: + complementarity | 35 | 35 | 0 | 97.1% [91%, 100%] | 97.1% | 0.9702 | 0.0780 | 0.3365 | unknown |
| Adaptive: full (proposed) | 35 | 35 | 0 | 94.3% [86%, 100%] | 94.3% | 0.9436 | 0.0838 | 0.3365 | unknown |

## Baseline Comparison (vs Single Model)

| Strategy | Paired N | Accuracy Delta | 95% Bootstrap CI | McNemar p-value |
|---|---:|---:|---|---:|
| Single Model | N/A | N/A | N/A | N/A |
| Majority Voting | 35 | +11.4% | [+2.9%, +22.9%] | 0.1250 |
| Weighted Voting | 35 | +11.4% | [+2.9%, +22.9%] | 0.1250 |
| Dynamic Weighting | 35 | +11.4% | [+2.9%, +22.9%] | 0.1250 |
| Full Pipeline | N/A | N/A | N/A | N/A |
| Adaptive: global only (ablation base) | 35 | +11.4% | [+2.9%, +22.9%] | 0.1250 |
| Adaptive: + domain | 35 | +8.6% | [+0.0%, +20.0%] | 0.2500 |
| Adaptive: + confidence | 35 | +11.4% | [+2.9%, +22.9%] | 0.1250 |
| Adaptive: + complementarity | 35 | +11.4% | [+2.9%, +22.9%] | 0.1250 |
| Adaptive: full (proposed) | 35 | +8.6% | [+0.0%, +20.0%] | 0.2500 |

## Paired comparisons (test split)

| Comparison | Paired N | Accuracy delta | 95% bootstrap CI | McNemar p |
|---|---:|---:|---|---:|
| domain vs adaptive_base | 35 | -2.9% | [-8.6%, +0.0%] | 1.0000 |
| confidence vs adaptive_base | 35 | +0.0% | [+0.0%, +0.0%] | 1.0000 |
| complementarity vs adaptive_base | 35 | +0.0% | [+0.0%, +0.0%] | 1.0000 |
| adaptive vs adaptive_base | 35 | -2.9% | [-8.6%, +0.0%] | 1.0000 |
| adaptive vs single | 35 | +8.6% | [+0.0%, +20.0%] | 0.2500 |
| adaptive vs majority | 35 | -2.9% | [-8.6%, +0.0%] | 1.0000 |
| adaptive vs weighted | 35 | -2.9% | [-8.6%, +0.0%] | 1.0000 |
| adaptive vs dynamic | 35 | -2.9% | [-8.6%, +0.0%] | 1.0000 |
| adaptive vs domain | 35 | +0.0% | [+0.0%, +0.0%] | 1.0000 |

### Difference by domain (category sizes are tiny: treat as descriptive, not evidence)

| Comparison | Category | N | Delta |
|---|---|---:|---:|
| domain vs adaptive_base | database | 7 | +0.0% |
| domain vs adaptive_base | general_knowledge | 7 | +0.0% |
| domain vs adaptive_base | mathematics | 7 | +0.0% |
| domain vs adaptive_base | networking | 7 | -14.3% |
| domain vs adaptive_base | programming | 7 | +0.0% |
| confidence vs adaptive_base | database | 7 | +0.0% |
| confidence vs adaptive_base | general_knowledge | 7 | +0.0% |
| confidence vs adaptive_base | mathematics | 7 | +0.0% |
| confidence vs adaptive_base | networking | 7 | +0.0% |
| confidence vs adaptive_base | programming | 7 | +0.0% |
| complementarity vs adaptive_base | database | 7 | +0.0% |
| complementarity vs adaptive_base | general_knowledge | 7 | +0.0% |
| complementarity vs adaptive_base | mathematics | 7 | +0.0% |
| complementarity vs adaptive_base | networking | 7 | +0.0% |
| complementarity vs adaptive_base | programming | 7 | +0.0% |
| adaptive vs adaptive_base | database | 7 | +0.0% |
| adaptive vs adaptive_base | general_knowledge | 7 | +0.0% |
| adaptive vs adaptive_base | mathematics | 7 | +0.0% |
| adaptive vs adaptive_base | networking | 7 | -14.3% |
| adaptive vs adaptive_base | programming | 7 | +0.0% |
| adaptive vs single | database | 7 | +14.3% |
| adaptive vs single | general_knowledge | 7 | +14.3% |
| adaptive vs single | mathematics | 7 | +0.0% |
| adaptive vs single | networking | 7 | +14.3% |
| adaptive vs single | programming | 7 | +0.0% |
| adaptive vs majority | database | 7 | +0.0% |
| adaptive vs majority | general_knowledge | 7 | +0.0% |
| adaptive vs majority | mathematics | 7 | +0.0% |
| adaptive vs majority | networking | 7 | -14.3% |
| adaptive vs majority | programming | 7 | +0.0% |
| adaptive vs weighted | database | 7 | +0.0% |
| adaptive vs weighted | general_knowledge | 7 | +0.0% |
| adaptive vs weighted | mathematics | 7 | +0.0% |
| adaptive vs weighted | networking | 7 | -14.3% |
| adaptive vs weighted | programming | 7 | +0.0% |
| adaptive vs dynamic | database | 7 | +0.0% |
| adaptive vs dynamic | general_knowledge | 7 | +0.0% |
| adaptive vs dynamic | mathematics | 7 | +0.0% |
| adaptive vs dynamic | networking | 7 | -14.3% |
| adaptive vs dynamic | programming | 7 | +0.0% |
| adaptive vs domain | database | 7 | +0.0% |
| adaptive vs domain | general_knowledge | 7 | +0.0% |
| adaptive vs domain | mathematics | 7 | +0.0% |
| adaptive vs domain | networking | 7 | +0.0% |
| adaptive vs domain | programming | 7 | +0.0% |

## Details: Single Model

- **Latency (s):** mean `0.2706`, median `0.2868`, p95 `0.3227`, min `0.0`, max `0.3251` | requests/q `1.0`, timeout rate `0.00%`, error rate `2.86%`
- **Calibration:** Brier `N/A`, ECE `N/A`, Calibrated Brier `N/A`, Calibrated ECE `N/A` (unavailable (strategy does not output confidence))
- **Cost & Tokens:** total cost `unknown`, unknown cost questions `35`, tokens `(in=None, out=None)`

| Category | N | Accuracy (All) | Macro F1 |
|---|---:|---:|---:|
| database | 7 | 71.4% | 0.6667 |
| general_knowledge | 7 | 85.7% | 0.9167 |
| mathematics | 7 | 100.0% | 1.0000 |
| networking | 7 | 71.4% | 0.5893 |
| programming | 7 | 100.0% | 1.0000 |

| Difficulty | N | Accuracy (All) | Macro F1 |
|---|---:|---:|---:|
| easy | 16 | 93.8% | 0.9722 |
| hard | 6 | 50.0% | 0.4333 |
| medium | 13 | 92.3% | 0.9365 |

| Question type | N | Accuracy (All) | Macro F1 |
|---|---:|---:|---:|
| multiple_choice | 34 | 85.3% | 0.8685 |
| open | 1 | 100.0% | 1.0000 |

| Model | Calls | Errors | Timeouts | Mean Latency (s) |
|---|---:|---:|---:|---:|
| groq/openai/gpt-oss-120b | 35 | 1 | 0 | 0.2706 |

## Details: Majority Voting

- **Latency (s):** mean `0.3365`, median `0.3396`, p95 `0.4003`, min `0.2764`, max `0.4051` | requests/q `5.0`, timeout rate `0.00%`, error rate `3.43%`
- **Calibration:** Brier `0.0714`, ECE `0.2081`, Calibrated Brier `0.0162`, Calibrated ECE `0.0679` (histogram_binning_fitted_on_validation (n=37))
- **Cost & Tokens:** total cost `unknown`, unknown cost questions `35`, tokens `(in=None, out=None)`

| Category | N | Accuracy (All) | Macro F1 |
|---|---:|---:|---:|
| database | 7 | 85.7% | 0.8667 |
| general_knowledge | 7 | 100.0% | 1.0000 |
| mathematics | 7 | 100.0% | 1.0000 |
| networking | 7 | 100.0% | 1.0000 |
| programming | 7 | 100.0% | 1.0000 |

| Difficulty | N | Accuracy (All) | Macro F1 |
|---|---:|---:|---:|
| easy | 16 | 100.0% | 1.0000 |
| hard | 6 | 83.3% | 0.6667 |
| medium | 13 | 100.0% | 1.0000 |

| Question type | N | Accuracy (All) | Macro F1 |
|---|---:|---:|---:|
| multiple_choice | 34 | 97.1% | 0.9702 |
| open | 1 | 100.0% | 1.0000 |

| Model | Calls | Errors | Timeouts | Mean Latency (s) |
|---|---:|---:|---:|---:|
| gemini/gemini-3.1-flash-lite | 35 | 1 | 0 | 0.1974 |
| gemini/gemini-3.5-flash-lite | 35 | 2 | 0 | 0.2018 |
| groq/openai/gpt-oss-120b | 35 | 1 | 0 | 0.2707 |
| groq/openai/gpt-oss-20b | 35 | 2 | 0 | 0.1315 |
| groq/qwen/qwen3.8-27b | 35 | 0 | 0 | 0.3342 |

## Details: Weighted Voting

- **Latency (s):** mean `0.3365`, median `0.3396`, p95 `0.4003`, min `0.2764`, max `0.4051` | requests/q `5.0`, timeout rate `0.00%`, error rate `3.43%`
- **Calibration:** Brier `0.0971`, ECE `0.2500`, Calibrated Brier `0.0220`, Calibrated ECE `0.0497` (histogram_binning_fitted_on_validation (n=37))
- **Cost & Tokens:** total cost `unknown`, unknown cost questions `35`, tokens `(in=None, out=None)`

| Category | N | Accuracy (All) | Macro F1 |
|---|---:|---:|---:|
| database | 7 | 85.7% | 0.8667 |
| general_knowledge | 7 | 100.0% | 1.0000 |
| mathematics | 7 | 100.0% | 1.0000 |
| networking | 7 | 100.0% | 1.0000 |
| programming | 7 | 100.0% | 1.0000 |

| Difficulty | N | Accuracy (All) | Macro F1 |
|---|---:|---:|---:|
| easy | 16 | 100.0% | 1.0000 |
| hard | 6 | 83.3% | 0.6000 |
| medium | 13 | 100.0% | 1.0000 |

| Question type | N | Accuracy (All) | Macro F1 |
|---|---:|---:|---:|
| multiple_choice | 34 | 97.1% | 0.9702 |
| open | 1 | 100.0% | 1.0000 |

| Model | Calls | Errors | Timeouts | Mean Latency (s) |
|---|---:|---:|---:|---:|
| gemini/gemini-3.1-flash-lite | 35 | 1 | 0 | 0.1974 |
| gemini/gemini-3.5-flash-lite | 35 | 2 | 0 | 0.2018 |
| groq/openai/gpt-oss-120b | 35 | 1 | 0 | 0.2706 |
| groq/openai/gpt-oss-20b | 35 | 2 | 0 | 0.1315 |
| groq/qwen/qwen3.8-27b | 35 | 0 | 0 | 0.3342 |

## Details: Dynamic Weighting

- **Latency (s):** mean `0.3365`, median `0.3396`, p95 `0.4003`, min `0.2764`, max `0.4051` | requests/q `5.0`, timeout rate `0.00%`, error rate `3.43%`
- **Calibration:** Brier `0.0753`, ECE `0.1911`, Calibrated Brier `0.0413`, Calibrated ECE `0.0577` (histogram_binning_fitted_on_validation (n=37))
- **Cost & Tokens:** total cost `unknown`, unknown cost questions `35`, tokens `(in=None, out=None)`
- **Note:** Frozen weight version: dyn_n146_min5

| Category | N | Accuracy (All) | Macro F1 |
|---|---:|---:|---:|
| database | 7 | 85.7% | 0.8667 |
| general_knowledge | 7 | 100.0% | 1.0000 |
| mathematics | 7 | 100.0% | 1.0000 |
| networking | 7 | 100.0% | 1.0000 |
| programming | 7 | 100.0% | 1.0000 |

| Difficulty | N | Accuracy (All) | Macro F1 |
|---|---:|---:|---:|
| easy | 16 | 100.0% | 1.0000 |
| hard | 6 | 83.3% | 0.6000 |
| medium | 13 | 100.0% | 1.0000 |

| Question type | N | Accuracy (All) | Macro F1 |
|---|---:|---:|---:|
| multiple_choice | 34 | 97.1% | 0.9702 |
| open | 1 | 100.0% | 1.0000 |

| Model | Calls | Errors | Timeouts | Mean Latency (s) |
|---|---:|---:|---:|---:|
| gemini/gemini-3.1-flash-lite | 35 | 1 | 0 | 0.1974 |
| gemini/gemini-3.5-flash-lite | 35 | 2 | 0 | 0.2018 |
| groq/openai/gpt-oss-120b | 35 | 1 | 0 | 0.2706 |
| groq/openai/gpt-oss-20b | 35 | 2 | 0 | 0.1315 |
| groq/qwen/qwen3.8-27b | 35 | 0 | 0 | 0.3342 |

## Details: Adaptive: global only (ablation base)

- **Latency (s):** mean `0.3365`, median `0.3396`, p95 `0.4003`, min `0.2764`, max `0.4051` | requests/q `5.0`, timeout rate `0.00%`, error rate `3.43%`
- **Calibration:** Brier `0.0723`, ECE `0.1725`, Calibrated Brier `0.0489`, Calibrated ECE `0.0780` (histogram_binning_fitted_on_validation (n=37))
- **Cost & Tokens:** total cost `unknown`, unknown cost questions `35`, tokens `(in=None, out=None)`

| Category | N | Accuracy (All) | Macro F1 |
|---|---:|---:|---:|
| database | 7 | 85.7% | 0.8667 |
| general_knowledge | 7 | 100.0% | 1.0000 |
| mathematics | 7 | 100.0% | 1.0000 |
| networking | 7 | 100.0% | 1.0000 |
| programming | 7 | 100.0% | 1.0000 |

| Difficulty | N | Accuracy (All) | Macro F1 |
|---|---:|---:|---:|
| easy | 16 | 100.0% | 1.0000 |
| hard | 6 | 83.3% | 0.6000 |
| medium | 13 | 100.0% | 1.0000 |

| Question type | N | Accuracy (All) | Macro F1 |
|---|---:|---:|---:|
| multiple_choice | 34 | 97.1% | 0.9702 |
| open | 1 | 100.0% | 1.0000 |

| Model | Calls | Errors | Timeouts | Mean Latency (s) |
|---|---:|---:|---:|---:|
| gemini/gemini-3.1-flash-lite | 35 | 1 | 0 | 0.1974 |
| gemini/gemini-3.5-flash-lite | 35 | 2 | 0 | 0.2018 |
| groq/openai/gpt-oss-120b | 35 | 1 | 0 | 0.2706 |
| groq/openai/gpt-oss-20b | 35 | 2 | 0 | 0.1315 |
| groq/qwen/qwen3.8-27b | 35 | 0 | 0 | 0.3342 |

## Details: Adaptive: + domain

- **Latency (s):** mean `0.3365`, median `0.3396`, p95 `0.4003`, min `0.2764`, max `0.4051` | requests/q `5.0`, timeout rate `0.00%`, error rate `3.43%`
- **Calibration:** Brier `0.0675`, ECE `0.1540`, Calibrated Brier `0.0452`, Calibrated ECE `0.0838` (histogram_binning_fitted_on_validation (n=37))
- **Cost & Tokens:** total cost `unknown`, unknown cost questions `35`, tokens `(in=None, out=None)`

| Category | N | Accuracy (All) | Macro F1 |
|---|---:|---:|---:|
| database | 7 | 85.7% | 0.8667 |
| general_knowledge | 7 | 100.0% | 1.0000 |
| mathematics | 7 | 100.0% | 1.0000 |
| networking | 7 | 85.7% | 0.8810 |
| programming | 7 | 100.0% | 1.0000 |

| Difficulty | N | Accuracy (All) | Macro F1 |
|---|---:|---:|---:|
| easy | 16 | 100.0% | 1.0000 |
| hard | 6 | 83.3% | 0.6000 |
| medium | 13 | 92.3% | 0.9365 |

| Question type | N | Accuracy (All) | Macro F1 |
|---|---:|---:|---:|
| multiple_choice | 34 | 94.1% | 0.9436 |
| open | 1 | 100.0% | 1.0000 |

| Model | Calls | Errors | Timeouts | Mean Latency (s) |
|---|---:|---:|---:|---:|
| gemini/gemini-3.1-flash-lite | 35 | 1 | 0 | 0.1974 |
| gemini/gemini-3.5-flash-lite | 35 | 2 | 0 | 0.2018 |
| groq/openai/gpt-oss-120b | 35 | 1 | 0 | 0.2706 |
| groq/openai/gpt-oss-20b | 35 | 2 | 0 | 0.1315 |
| groq/qwen/qwen3.8-27b | 35 | 0 | 0 | 0.3342 |

## Details: Adaptive: + confidence

- **Latency (s):** mean `0.3365`, median `0.3396`, p95 `0.4003`, min `0.2764`, max `0.4051` | requests/q `5.0`, timeout rate `0.00%`, error rate `3.43%`
- **Calibration:** Brier `0.0723`, ECE `0.1725`, Calibrated Brier `0.0489`, Calibrated ECE `0.0780` (histogram_binning_fitted_on_validation (n=37))
- **Cost & Tokens:** total cost `unknown`, unknown cost questions `35`, tokens `(in=None, out=None)`
- **Note:** No model reported a confidence, so the confidence term was inactive (fallback 'no_confidence').

| Category | N | Accuracy (All) | Macro F1 |
|---|---:|---:|---:|
| database | 7 | 85.7% | 0.8667 |
| general_knowledge | 7 | 100.0% | 1.0000 |
| mathematics | 7 | 100.0% | 1.0000 |
| networking | 7 | 100.0% | 1.0000 |
| programming | 7 | 100.0% | 1.0000 |

| Difficulty | N | Accuracy (All) | Macro F1 |
|---|---:|---:|---:|
| easy | 16 | 100.0% | 1.0000 |
| hard | 6 | 83.3% | 0.6000 |
| medium | 13 | 100.0% | 1.0000 |

| Question type | N | Accuracy (All) | Macro F1 |
|---|---:|---:|---:|
| multiple_choice | 34 | 97.1% | 0.9702 |
| open | 1 | 100.0% | 1.0000 |

| Model | Calls | Errors | Timeouts | Mean Latency (s) |
|---|---:|---:|---:|---:|
| gemini/gemini-3.1-flash-lite | 35 | 1 | 0 | 0.1974 |
| gemini/gemini-3.5-flash-lite | 35 | 2 | 0 | 0.2018 |
| groq/openai/gpt-oss-120b | 35 | 1 | 0 | 0.2706 |
| groq/openai/gpt-oss-20b | 35 | 2 | 0 | 0.1315 |
| groq/qwen/qwen3.8-27b | 35 | 0 | 0 | 0.3342 |

## Details: Adaptive: + complementarity

- **Latency (s):** mean `0.3365`, median `0.3396`, p95 `0.4003`, min `0.2764`, max `0.4051` | requests/q `5.0`, timeout rate `0.00%`, error rate `3.43%`
- **Calibration:** Brier `0.0723`, ECE `0.1725`, Calibrated Brier `0.0489`, Calibrated ECE `0.0780` (histogram_binning_fitted_on_validation (n=37))
- **Cost & Tokens:** total cost `unknown`, unknown cost questions `35`, tokens `(in=None, out=None)`

| Category | N | Accuracy (All) | Macro F1 |
|---|---:|---:|---:|
| database | 7 | 85.7% | 0.8667 |
| general_knowledge | 7 | 100.0% | 1.0000 |
| mathematics | 7 | 100.0% | 1.0000 |
| networking | 7 | 100.0% | 1.0000 |
| programming | 7 | 100.0% | 1.0000 |

| Difficulty | N | Accuracy (All) | Macro F1 |
|---|---:|---:|---:|
| easy | 16 | 100.0% | 1.0000 |
| hard | 6 | 83.3% | 0.6000 |
| medium | 13 | 100.0% | 1.0000 |

| Question type | N | Accuracy (All) | Macro F1 |
|---|---:|---:|---:|
| multiple_choice | 34 | 97.1% | 0.9702 |
| open | 1 | 100.0% | 1.0000 |

| Model | Calls | Errors | Timeouts | Mean Latency (s) |
|---|---:|---:|---:|---:|
| gemini/gemini-3.1-flash-lite | 35 | 1 | 0 | 0.1974 |
| gemini/gemini-3.5-flash-lite | 35 | 2 | 0 | 0.2018 |
| groq/openai/gpt-oss-120b | 35 | 1 | 0 | 0.2706 |
| groq/openai/gpt-oss-20b | 35 | 2 | 0 | 0.1315 |
| groq/qwen/qwen3.8-27b | 35 | 0 | 0 | 0.3342 |

## Details: Adaptive: full (proposed)

- **Latency (s):** mean `0.3365`, median `0.3396`, p95 `0.4003`, min `0.2764`, max `0.4051` | requests/q `5.0`, timeout rate `0.00%`, error rate `3.43%`
- **Calibration:** Brier `0.0677`, ECE `0.1539`, Calibrated Brier `0.0452`, Calibrated ECE `0.0838` (histogram_binning_fitted_on_validation (n=37))
- **Cost & Tokens:** total cost `unknown`, unknown cost questions `35`, tokens `(in=None, out=None)`
- **Note:** No model reported a confidence, so the confidence term was inactive (fallback 'no_confidence').

| Category | N | Accuracy (All) | Macro F1 |
|---|---:|---:|---:|
| database | 7 | 85.7% | 0.8667 |
| general_knowledge | 7 | 100.0% | 1.0000 |
| mathematics | 7 | 100.0% | 1.0000 |
| networking | 7 | 85.7% | 0.8810 |
| programming | 7 | 100.0% | 1.0000 |

| Difficulty | N | Accuracy (All) | Macro F1 |
|---|---:|---:|---:|
| easy | 16 | 100.0% | 1.0000 |
| hard | 6 | 83.3% | 0.6000 |
| medium | 13 | 92.3% | 0.9365 |

| Question type | N | Accuracy (All) | Macro F1 |
|---|---:|---:|---:|
| multiple_choice | 34 | 94.1% | 0.9436 |
| open | 1 | 100.0% | 1.0000 |

| Model | Calls | Errors | Timeouts | Mean Latency (s) |
|---|---:|---:|---:|---:|
| gemini/gemini-3.1-flash-lite | 35 | 1 | 0 | 0.1974 |
| gemini/gemini-3.5-flash-lite | 35 | 2 | 0 | 0.2018 |
| groq/openai/gpt-oss-120b | 35 | 1 | 0 | 0.2707 |
| groq/openai/gpt-oss-20b | 35 | 2 | 0 | 0.1315 |
| groq/qwen/qwen3.8-27b | 35 | 0 | 0 | 0.3342 |

## Limitations

- Text and image datasets are separated; image recognition errors do not distort text-reasoning metrics.
- Unpriced or free-tier requests with missing token counts or null rates are marked `unknown`, never coerced to `0.0`.
- Mock runs validate pipeline determinism and metric arithmetic only and must not be cited as real model accuracy.
