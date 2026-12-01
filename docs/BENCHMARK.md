# Benchmark

**No results are published yet.** Nothing here claims that voting beats a single model until a real run says so.

## Run it

```bash
pip install -e .
set GROQ_API_KEY=...        # and GEMINI_API_KEY, etc.
python -m autoquiz.benchmark collect --out benchmarks/results/responses.jsonl
python -m autoquiz.benchmark report benchmarks/results/responses.jsonl
```

`collect` can be re-run: it skips recorded answers and stops a model at its rate limit. `--models
groq/openai/gpt-oss-120b gemini/gemini-3.5-flash-lite` limits the run. `report --prices prices.json`
adds cost (`{"provider/model": price_per_request}`; default 0).

## Methods
Single model, majority voting, weighted voting (the app's weights), weighted + calibration (log-odds
weights and histogram-binned confidence), weighted + abstention. Learned weights, binning, the abstention
threshold and the "best single model" come from the validation split; numbers are reported on test.

## Metrics
Accuracy (abstaining counts as not correct), accuracy when answered, abstention rate, macro precision,
recall and F1 over choice positions, agreement rate, top-label Brier score, ECE, reliability table,
latency (slowest member of an ensemble), cost, exact McNemar p-value against the best single model.

## Limits
- 60 self-written questions (30 validation, 30 test), mostly easy: strong models may all score near 100%,
  which cannot separate the methods. Add several hundred harder questions before drawing conclusions.
- Text only: screen reading (vision, OCR, transcription) is **not** measured.
- Latency and the live pipeline's early stop, verify step and dynamic weights are not simulated.
- Hosted models change; record the date of each run.
