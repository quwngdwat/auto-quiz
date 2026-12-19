# Architecture

```
ui  ->  engine  ->  providers
         |   \->  capture
         v
       storage          core is used by every layer
```

| Package | Responsibility |
| --- | --- |
| `core` | constants, exceptions, redaction, sounds |
| `capture` | screenshot, crop/encode, local OCR |
| `providers` | one `AIProvider` per service, retry, concurrency limit, cancel |
| `engine` | `Solver` pipeline, parsing, math normalisation, voting, transcription, evaluation |
| `storage` | config, secrets, history, cache, request counters |
| `ui` | Tkinter only; talks to `Solver` through a queue of `(kind, value)` events |

Top-level modules next to the packages (Fastest-mode hybrid pipeline): `image_utils.py` (in-memory JPEG, max 720 px),
`triage.py` (local OCR, never raises, `AUTOQUIZ_OCR_BUDGET` default 0.45 s), `pipeline.py` (`execute_hybrid_pipeline`:
no 80 ms OCR cliff — vision joins after `AUTOQUIZ_OCR_HEAD_START` (0.08 s) while OCR finishes, backup fast target on
failure/429, early stream stop when `"answer"` closes, `qwen/qwen3.8-27b` excluded from the fast race by default).
`engine/pipeline.py` calls it from `Solver` when `hybrid=True` and falls back to its own race.

## Latency program (LAT-0..LAT-5)
- `engine/timing.py`: per-turn numeric `Timeline` (`time.perf_counter()`), logged to `autoquiz.timing`, stored in history (`rec["timing"]`), and aggregated into `Metrics.latency_samples` (bounded 200 samples/model, p50/p95).
- `engine/routing.py`: domain-aware effort (`effort_for_question`) and latency-based target ranking (`rank_targets_by_latency`) for fast/prelim paths only; Accurate/Max final voting keeps its default effort and rules.
- Non-blocking `_publish`: pushes answer/status/sound to the UI queue before running `history.append`, `metrics.save()`, and pHash proof on a single background worker (`_post_pool`, flushed on `Solver.close()`).
- Accurate mode runs a parallel preliminary OCR -> fast text voter (`_run_prelim` -> `("prelim", ans)` / `("prelim_changed", True)`); preliminary answers are never cached or written to `history.answers`.
- Connection keep-warm: `registry.warm_allowed_providers` sends content-free `HEAD` requests only to allowed providers with keys every ~25 s and on hotkey press, stopping immediately on `Solver.close()`.
- See `docs/LATENCY_BASELINE.md`, `docs/LATENCY_REPORT.md`, and `benchmarks/latency_live.py`.

Rules: the UI never requests an answer from a provider directly (it only pings and warms them up, with no
content); storage imports nothing from the UI or engine; voting compares model *names* and holds no protocol code.

## Adding a provider

1. Subclass `AIProvider` (or `ChatProvider` for an OpenAI-style API) in `providers/`.
2. `register("name", instance)` in `providers/registry.py`.
3. Add its URL and key names to `PROVIDERS`, its models to `MODELS`, and for a cloud service its id to
   `CLOUD_PROVIDERS` (this is what puts it behind consent) in `core/config.py`.

`generate(GenerateRequest) -> GenerateResult` raises `RateLimited` (cool down), `Cancelled` (user stopped)
or `RuntimeError` (this attempt failed). `health_check(key)` must send no question content.

## Reliability

- At most 8 concurrent cloud HTTP requests; local Ollama uses a separate 2-slot limit so a stalled local model cannot block cloud APIs. Connection errors and 500/502/503/504 are retried twice with exponential backoff and jitter. Timeouts, 401, 404 and 429 are not retried.
- Stop cancels queued requests and backoff waits. A request already on the wire finishes in the background
  and its result is discarded.
- Early exit cancels the asyncio tasks at once and sets a stop flag so provider retries and backoff end too; an HTTP
  request already on the wire still finishes in its thread (bounded by the provider timeout) and is discarded.
- Cache: memory only, 10 minutes, 50 entries; keyed by image hash, size, model choice, prompt version and
  allowed providers. Grading an answer "wrong" removes it. Auto loop also skips identical consecutive captures.

## V5 additions
- `engine/adaptive.py`, `engine/domain.py`: per-question adaptive weights (research path, used by the benchmark, not by the live `Solver`). Design and hypotheses: `docs/ADAPTIVE_ENSEMBLE_DESIGN.md`.
- `engine/judge.py`: `pick_judge`, the choice of the model that re-checks a close vote (pure function, extracted from `Solver._decide_winner`; behaviour unchanged).
- `storage/failures.py`: `WriteFailures`. `HistoryStore` and `Metrics` never raise on a write error: they log it once (with the original traceback) until a write succeeds again, keep `last_error`, and call a listener. `Solver` wires the listener to the log panel through a weak reference (a strong one made a Solver <-> store cycle: +320 KiB peak memory per run in `perf_profile`, measured and fixed). `append()` returns whether the row reached the disk, and grading a result keeps it ungraded when it did not.
- Caches and the question bank are best effort: `Solver._cache_op` turns an exception in a lookup or store into a logged miss, so a broken cache costs speed, never the answer.
- Settings lists the remote Ollama addresses you allowed and can revoke each (`App.revoke_ollama_consent`).

### Why `pipeline.py` is not split further
`engine/pipeline.py` is 822 lines, almost all in `Solver` (about 750). The largest methods are `solve_once` (138 lines), `_decide_winner` (about 80 after the extraction), `_submit_requests` (71) and `_collect_answers` (55). They share state through `self.q`, `self.log`, `self.running`, `self.last` and the caches, so splitting them means introducing a context object that has no second user. The OCR and consent gates are about 60 lines in total, and moving them would not change the shape of the file. Tests reach five private members (`_decide_winner`, `_submit_requests`, `_triage`, `_ol_names`, `_bank_id`), so each move needs those tests updated. One piece did have clear inputs and outputs and was extracted (`pick_judge`). The next candidate is the tie/ranking and note-building part of `_decide_winner`, which only needs `tally`, the options and the doubtful flag; it should come with characterisation tests of the returned 8-tuple first.

## Known debt

Weights and model lists are module-level constants. UI layout/rendering still runs manually on Windows; unit tests cover consent, key storage, answer formatting, and grading callbacks using fakes.

## Streaming, question bank, regions
- `ChatProvider.generate` streams (SSE) when `GenerateRequest.on_delta` is set; `partial_answer` extracts the `"answer"` text from the partial JSON and `Solver` shows the first provider's partial as `answer …`. Cohere is not streamed.
- `QuestionBank` sits after the pHash cache in `Solver.solve_once`; it only stores answers confirmed with `mark(True)` and never questions classified as figures/diagrams. Shortcut: linear scan over an in-memory index; move to embeddings/ANN beyond ~10k questions.
- Regions are fractions of one monitor (`capture/screen.py: split_region`, `pick_monitor`), so DPI/resolution changes need no conversion.

## Answer cache (correctness first)
1. **Exact** (`TTLCache`, 10 min, 50 entries): key = SHA-256 of the pixels + size + (model, prompt version, allowed providers). Identical pixels are the same question, so no further check.
2. **Perceptual candidates** (`PerceptualCache`, `storage/cache.py`): a 256-bit DCT pHash (> 98 % similar) only *nominates* entries. pHash is not proof of the same question: measured on two generated pages, `5 + 3 = ?` vs `5 + 8 = ?` scored 98.4 % similar.
3. **Verification** (`Solver._verify_screen`), run only when a candidate exists: one OCR read of the screen must give a text whose SHA-256 (`semantic_fingerprint`) equals the stored one, and a 16x16 grayscale thumbnail must show no area changed more than a cursor would change it (`thumbs_close`). The fingerprint normalizes only Unicode composition and whitespace (and U+2212 to "-"), so digits, signs, decimal points, exponents, operators, negations, case, options and their order all count.
4. **Fail closed** (cache miss, normal solving continues): no or failed OCR, text < 20 characters, an unreadable-glyph marker, text mentioning a figure/diagram/chart/flowchart (also never stored), a changed screen area, an expired entry, another schema version.
5. **Lifecycle**: entries live `AUTOQUIZ_PHASH_TTL` seconds (default 3600, clamped 10 s .. 24 h), are purged lazily before every get/put/len (so expired entries never push out valid ones), at most 100 entries, least recently used evicted first. Memory only: nothing is persisted, so there is nothing to migrate; entries carry a `CACHE_SCHEMA` and other versions are dropped. The injectable `clock` makes TTL testable.
6. **Cost**: the OCR proof (~230 ms for a 1920x1080 page with Tesseract here) is paid once per stored answer (after it is shown) and once per lookup that has a candidate. Exact hits and lookups without a candidate cost no OCR.

Known limits: Tesseract text carries no confidence, so a symbol misread the same way on both screens would match; a question whose answer depends on a picture that the text does not mention is only guarded by the thumbnail check (large changes, not a thin line), not proven; free-form questions with no text-only guarantee are treated like any other text.

