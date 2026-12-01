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

# Live provider benchmark (explicit opt-in; requires API keys in environment)
python -m benchmarks.runner --dataset benchmarks/datasets/v2 --strategy weighted --seed 42 --live

# Resume an interrupted run
python -m benchmarks.runner --dataset benchmarks/datasets/v2 --strategy all --mock --resume
```

### Generated Reports
- `benchmark_results.json` — Full run metadata, per-strategy metrics, category/difficulty/model breakdowns, calibration bins, and per-question evaluations.
- `benchmark_summary.md` — Human-readable Markdown tables (`N/A` for unexecuted strategies, `unknown` for unpriced/missing costs).
- `benchmark_comparison.csv` — Flat tabular comparison across all five strategies.
- `benchmark_metadata.json` — Software version, dataset checksum, pricing version, random seed, timestamp, and provider config.
