# Benchmark V2 Guide

Benchmark V2 is the reproducible evaluation framework for Auto-Quiz (`benchmarks/`). It compares five solving strategies on paired, stratified `train`/`validation`/`test` splits and evaluates image recognition separately from text reasoning.

> [!NOTE]
> Running with `--mock` simulates deterministic offline model responses for testing and verification. Do **not** cite `--mock` outputs as real provider accuracy.

---

## Supported Strategies

| Key | Strategy | Description |
| --- | --- | --- |
| `single` | Single Model | Queries one model (`groq/openai/gpt-oss-120b` by default) per question. |
| `majority` | Majority Voting | Unweighted consensus across configured models; failed/invalid replies excluded from votes; seeded deterministic tie-breaking. |
| `weighted` | Weighted Voting | Reuses `autoquiz.engine.voting.tally` and `confidence_score` with a frozen weight snapshot (`DYN_MULT` empty). |
| `dynamic` | Dynamic Weighting | Fits `autoquiz.engine.stats.load_dynamic_weights` strictly on `train` + `validation` feedback, freezes weights, then evaluates `test`. |
| `adaptive_base` | Adaptive: global only | Ablation base of `engine/adaptive.py`: softmax of global log-odds, with the same regularisation as the others. |
| `domain` | Adaptive: + domain | Adds domain-specific skill (`docs/ADAPTIVE_ENSEMBLE_DESIGN.md`). |
| `confidence` | Adaptive: + confidence | Adds calibrated self-reported confidence; inactive (reported as such) when no model gives one. |
| `complementarity` | Adaptive: + complementarity | Adds the net rescue rate. |
| `adaptive` | Adaptive: full (proposed) | All three terms; hyperparameters chosen on validation. |
| `full` | Full Pipeline | Executes the production `autoquiz.engine.pipeline.Solver` (image encoding, hedged double-read transcription, option alignment, early stop, `#verify`, confidence score). |

---

## Dataset (`benchmarks/datasets/v2`)

- **Version:** `2.0.0` (verified via `manifest.json` SHA-256 checksum)
- **Verified count:** **211 verified questions** (`181` text + `30` rendered PNG image questions)
  - Text splits (`60 / 20 / 20` stratified by category & difficulty): `109` train / `37` validation / `35` test
  - Image splits (`60 / 20 / 20` stratified): `18` train / `6` validation / `6` test
- **Categories:** `mathematics`, `programming`, `database`, `networking`, `general_knowledge`, `image_based`
- **Target note:** All 60 legacy questions from `benchmarks/dataset.jsonl` were migrated and verified alongside curated MC/open questions and deterministic Pillow-rendered image cards. No unverified or duplicate filler was added to artificially inflate the count to 500.

---

## CLI Usage

```bash
# Offline deterministic mock run (all 5 strategies + image benchmark)
python -m benchmarks.runner --dataset benchmarks/datasets/v2 --strategy all --seed 42 --mock --include-image

# Selected strategies with custom output directory
python -m benchmarks.runner --dataset benchmarks/datasets/v2 --strategy single,majority,weighted --seed 42 --mock --out-dir benchmarks/reports/run1

# Live provider benchmark (explicit opt-in; requires API keys in environment). Shows the plan, then asks for "yes"
python -m benchmarks.runner --dataset benchmarks/datasets/v2 --strategy weighted --seed 42 --live
python -m benchmarks.runner --dataset benchmarks/datasets/v2 --strategy weighted --seed 42 --live --plan-only          # plan only, nothing sent
python -m benchmarks.runner --dataset benchmarks/datasets/v2 --strategy weighted --seed 42 --live --confirm-plan <id>  # no terminal: approve that plan

# Resume an interrupted run
python -m benchmarks.runner --dataset benchmarks/datasets/v2 --strategy all --mock --resume
```

`--strategy all` keeps the original five. `--strategy research` runs `single, majority, weighted, dynamic` plus the five adaptive variants on identical model answers (`--share-responses` is implied; it can be added to any run). `--domain-source classifier|metadata` chooses the domain for adaptive strategies (default: the deployable keyword classifier).

### Method rules
- `train` fits skill, `validation` selects hyperparameters and calibration, `test` is scored once. Fitting and `prepare()` refuse test questions. The validation pass of `dynamic` and of the adaptive strategies is scored with weights fitted on train only.
- Reports give a bootstrap 95% interval for each accuracy, paired comparisons (difference interval and exact McNemar) and the per-category difference. With 35 test questions the McNemar test has about 13% power for a +10 point edge: treat a run as a sanity check, not as proof.
- Proposed dataset structure for growth (not populated): programming, database/SQL, mathematics, networking, general knowledge, image-based, plus a Vietnamese and an English slice per domain, each row with a source, an answer verifier (person or procedure) and group id for group splits. Rows whose answer cannot be verified must be marked, not added.

### Generated Reports
- `benchmark_results.json` — Full run metadata, per-strategy metrics, category/difficulty/model breakdowns, calibration bins, and per-question evaluations.
- `benchmark_summary.md` — Human-readable Markdown tables (`N/A` for unexecuted strategies, `unknown` for unpriced/missing costs).
- `benchmark_comparison.csv` — Flat tabular comparison across all five strategies.
- `benchmark_metadata.json` — Software version, dataset checksum, pricing version, random seed, timestamp, and provider config.
