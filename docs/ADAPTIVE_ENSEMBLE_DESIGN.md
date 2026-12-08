# Adaptive ensemble weighting: design and open hypotheses

Code: `src/autoquiz/engine/adaptive.py` (algorithm), `engine/domain.py` (domain classifier),
`benchmarks/strategies/adaptive_weighting.py` (benchmark strategies). Status: **implemented and unit-tested; not shown
to be better than the baselines.** Everything below marked *hypothesis* is untested on real model output.

## 1. The problem with static voting

A static vote gives each model the same weight, or a fixed weight from a table. The majority is wrong whenever
several models share the same blind spot, and equal weights ignore that a model can be reliable on one kind of
question and poor on another.

## 2. Limits of global weighting

The existing `dynamic` strategy (`engine/stats.py`, `engine/voting.py`) keeps one number per model name: a smoothed
overall accuracy mapped to a multiplier in [0.5, 1.6]. It cannot say "trust model A on SQL, model B on maths".
Related defects found in the V4 audit (`UPGRADE_V5_BASELINE.md`): the weight depends only on the model name (claim 2),
and the validation pass of the benchmark used weights fitted on validation (N1, now fixed: validation is scored with
train-only weights).

## 3. Proposed method

For question `q` in domain `d`, models `i = 1..N` that returned a valid answer:

```
z_i(q) = alpha * R_i(d) + beta * C_i(q) + gamma * D_i(d)
w_i(q) = (1 - m) * softmax(z)_i + m / N        then shares above `max_share` are clipped and the excess redistributed
score(k) = sum of w_i over models that answered k ; the answer is argmax, ties go to the heaviest voter, then the lowest key
```

Defaults: `alpha = beta = gamma = 1` before selection, `m = uniform_mix = 0.1`, `max_share = 0.6` (relaxed to `1/N`
when `N` models cannot satisfy it), `prior_strength = 8`, `min_samples = 5`, `min_domain_samples = 3`,
`min_conf_samples = 10`, `n_choices = 4`. Weights are non-negative and sum to 1 (tested).

## 4. The three components

**Domain skill `R_i(d)`.** `p_g` is the model's Laplace-smoothed global accuracy `(c+1)/(n+2)`. The domain accuracy is
shrunk toward it, `p = (c_d + s * p_g) / (n_d + s)` with `s = prior_strength`, so 3 questions in a domain move the
estimate only a little. `R = ln(p (K-1) / (1-p))` (log-odds against guessing among `K` choices, the weight that is
optimal for independent voters and the one `engine/evaluation.py` already uses), with `p` clamped to [0.02, 0.98].
The domain comes from `classify_domain` (keywords, returns `unknown` on no hit or a tie) or from dataset metadata
(`--domain-source metadata`, an oracle used only to bound what a perfect classifier could do).

**Confidence `C_i(q)`.** Only a confidence the model wrote itself is used (`extract_confidence`: `"confidence": 0.8`,
`CONFIDENCE: 80%`). Providers return text only and the prompts do not ask for a confidence, so in the current
benchmark and app this term is **inactive** (`no_confidence`). When present, it is calibrated per model by
temperature scaling (`T` on a log grid 2^-2..2^4 minimising the negative log-likelihood of correctness, needs 10 reports,
else `confidence_uncalibrated`), then `C = clip(logit(calibrated) - logit(p_g), -3, 3)`: evidence relative to the
model's usual reliability, bounded so "100% sure" cannot dominate.

**Complementarity `D_i(d)`.** Net rescue rate: over graded questions, `+1` when adding model `i` turns a wrong
plurality into the right one, `-1` when it turns a right plurality wrong, `0` otherwise, divided by the questions it
voted on, with the same shrinkage toward its global rate. Disagreeing with the majority earns nothing by itself; a
model that is always wrong while the others are right gets `D <= 0` (tested). The plurality is the one fixed rule
shared by all models, not the weighted vote, so `D` does not depend on the weights it feeds.

## 5. Where hyperparameters come from

`select_config` fits on **train only** for each `(alpha, beta, gamma)` in `{0.5,1,2} x {0.5,1} x {0.5,1,2}`
(coefficients of disabled components are fixed at 0), scores accuracy on **validation**, and applies the one-standard-error
rule: the simplest configuration within one SE of the best (fewer active terms first, then `alpha` nearest 1). Then the
final model is refit on train + validation and used for the test split. `max_share`, `uniform_mix`, `prior_strength`
and the minimum sample counts are fixed defaults, not tuned.

## 6. Pseudocode

```
fit(observations):                       # observations: (domain, truth, votes{model: key}, confidences{model: 0..1})
    refuse if any split == "test"
    for each model: accuracy, domain accuracy, rescue statistics, temperature (if >= 10 confidences)
weights(domain, votes, confidences):
    for each voting model i:
        p_g, note  <- global accuracy, or mean of other models if i has < min_samples ("new_model")
        p          <- shrink(domain accuracy, p_g) if use_domain and domain known and n_d >= min_domain_samples
        R          <- ln(p (K-1)/(1-p))
        C          <- calibrated, clipped confidence evidence, else 0 and a fallback note
        D          <- shrunk net rescue rate, else 0
    z <- alpha R + beta C + gamma D ; softmax ; mix with uniform ; cap shares ; return all terms + fallbacks
decide(...):  sum weights per answer key, pick the max
```

## 7. Fallbacks (each one is recorded in the explanation)

| Note | Cause | Behaviour |
|---|---|---|
| `unknown_domain` | classifier found no domain or a tie | domain terms use the global statistic |
| `thin_domain` | the model has < 3 graded answers in this domain | same |
| `new_model` | < 5 graded answers overall | the mean accuracy of the known models (or `1/K` if none) |
| `no_confidence` | the model reported none | `C = 0` |
| `confidence_uncalibrated` | fewer than 10 reports to calibrate | `C = 0` |
| `no_complementarity` | fewer than 5 questions to estimate it | `D = 0` |
| `no_votes` | no model returned a valid answer | the strategy abstains (question counted unanswered) |

Each decision carries `domain`, per-model `r, c, d, z, weight, fallbacks` and the coefficients used
(`Decision.explanation.to_dict()`, stored in the benchmark result as `metadata.explanation`). It contains no prompt,
answer text, key or path.

## 8. Avoiding leakage

- `fit`, `select_config` and `AdaptiveWeightingStrategy.prepare` raise on any test observation or test question (tested, and checked by mutation).
- The validation pass is scored by a model fitted on train only; test by train + validation.
- Test labels never update domain skill. The domain classifier's keywords were written from general knowledge after
  reading five **train** questions per category, and measured on train and validation only; the test texts were not read.
- Responses can be shared between strategies (`--share-responses`, always on for `--strategy research`), so the ablation
  compares aggregation rules on identical model answers instead of different samples of the same model.
- Not solved: questions from the same source or topic can sit in different splits; V2 splits are stratified by
  category and difficulty, not grouped by source.

## 9. Benchmark design

`python -m benchmarks.runner --strategy research --seed 42 --live --share-responses` runs, on the same answers:
`single`, `majority`, `weighted`, `dynamic` (the four baselines kept unchanged) and the ablation
`adaptive_base` (global log-odds only), `domain`, `confidence`, `complementarity`, `adaptive` (all three). Reports add a
bootstrap 95% interval for each accuracy, paired comparisons (`adaptive` vs `adaptive_base`, `single`, `majority`,
`weighted`, `dynamic`, `domain`; each variant vs `adaptive_base`) with a bootstrap interval of the difference and an exact
McNemar p, and the difference per category. Calibration (Brier, ECE), P50/P95 latency, cost and tokens per question and per
correct answer, and the per-model failure rate come from the existing evaluator.

**Statistical power.** The test split has 35 text questions. For two strategies that differ on 20% of the questions with
a true +10 point edge, the exact McNemar test has about 13% power at n = 35 (24% at 30% disagreement) and needs about 150
questions (computed from the binomial; at 10% disagreement about 300). A single run on V2 cannot confirm a +10 point
improvement; it can only reveal a large one or a regression. Per-category rows have 7 questions each and are descriptive.

## 10. Limits and hypotheses to test

1. *Domain skill differs between models and 20-25 train questions per domain are enough to see it.* Unknown; V2 has 5 domains with 21-23 train questions each.
2. *The keyword classifier is good enough.* Measured on train + validation (146 questions): 97 of the 100 decisions it made are right and 46 (31%) are `unknown` (12 of 37 on validation); for those the method equals global weighting. The Vietnamese keywords are untested (6 Vietnamese questions, none in test).
3. *Self-reported confidence can be calibrated.* Not measurable today: no response contains one. An experiment needs a prompt that asks for it, which changes the prompt every other strategy uses.
4. *Net rescue rate measures real complementarity.* With 4 models and a plurality rule it is a noisy statistic on 100-ish questions; it is shrunk, but the value of `gamma` is selected on 37 validation questions.
5. *Hyperparameter selection on 37 validation questions is stable.* The one-SE rule limits over-fitting but not noise; cross-validation over train + validation would be better and is not implemented.
6. Model skill drifts when providers update a model; fitted statistics are a snapshot.
7. The live `Solver` still uses `voting.wt`. Adaptive weights are a research path: wiring them into the app needs per-answer grading data by domain, which `history.jsonl` does not store, and evidence that they help.
8. Mock runs have no domain structure by construction (fixed global accuracy per model), so a mock ablation cannot show an effect; the simulated tests in `tests/test_adaptive.py` only show that the algorithm uses domain skill when it exists.
