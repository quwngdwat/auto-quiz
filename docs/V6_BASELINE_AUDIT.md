# V6 Baseline Audit

Date: 2026-12-04. Scope: the V5 repository as delivered (`auto-quiz-upgraded-v5.zip`), read from source. No code was changed before this audit was finished. Where this document and the V5 report disagree, this document is newer and checked against the source.

Evidence labels used below: **[source]** read in the code, **[run]** reproduced by running code in the sandbox, **[docs]** read in the provider's official documentation, **[not verified]**.

## 1. Baseline test results

| Command | Result |
|---|---|
| `python -m pytest -q` | 504 passed, 0 failed, 0 skipped (45.6 s) |
| `ruff check .` (ruff 0.16.9) | All checks passed |
| `mypy` (mypy 2.3.1, 60 source files) | no issues |
| `python -m compileall -q src benchmarks tests` | ok (run during V5 validation, same tree) |
| `coverage`, `bandit`, `pip-audit` | NOT RUN: modules not installed, and the sandbox has no package-install network. CI runs coverage only; bandit and pip-audit are in no workflow. |
| Python | 3.13.18 |

## 2. Confirmed findings

| # | Finding | Evidence |
|---|---|---|
| C1 | `GenerateResult` has no request ID, response ID, usage object, model version, cost or timestamp. `ModelResponseRecord` has none of them either. No code reads a provider ID. | [source] `providers/base.py`, `benchmarks/schemas/result.py`; grep for `request_id` finds nothing |
| C2 | HTTP attempts are not recorded. `_post` retries 5xx and connection errors with backoff and returns only the last response. `benchmarks.strategies.base.invoke_model` adds a second, outer retry for short rate limits. A failed first attempt (status, latency) is lost. | [source] |
| C3 | Streaming replies (`on_delta`) always report `input_tokens = output_tokens = None`. The benchmark does not stream, so only the live UI is affected. | [source] `generate()` |
| C4 | `make_cached_executor` returns the same `GenerateResult` object to every strategy. Nothing marks a record as a cache hit, so `requests_count`, tokens and cost of the shared call are added once per strategy. | [source] `strategies/base.py`, `aggregate_tokens_and_cost` |
| C5 | `HistoryStore.clear()` handles only `FileNotFoundError`; a `PermissionError` escapes to the caller. `Metrics.clear()` has the same gap (new finding). | [source]; [run] with an injected `PermissionError` (the sandbox runs as root, so a real `chmod` would not trigger it) |
| C6 | `Metrics.__init__` swallows `OSError`/`ValueError` on load with `pass`. For a truncated file the next `save()` (called after each answer) replaces it with `{}`: the old statistics are lost with no backup and no message. | [run]: a truncated `metrics.json`, `Metrics(path).save()` returned `True` and left `{}`; no `.bak` |
| C7 | `--live` starts immediately. No dataset hash, provider list, call estimate, cost estimate or confirmation is shown, and no experiment ID exists. The only guard is that a Groq or Gemini key must be in the environment. | [source] `benchmarks/runner.py` |
| C8 | Ground truth has no `verification_method`, `verification_status` or reviewer field. `metadata.verified` is `true` on all 211 rows. The dataset manifest itself says it is "a claim, not evidence". Sources: 121 `curated_verified`, 60 `migrated_v1`, 30 `synthetic_rendered_pillow`. | [run] on `questions.jsonl`; manifest `provenance_note` |
| C9 | Language and domain coverage is thin: 205 English and 6 Vietnamese rows; the 35-question test split is all English and has exactly 7 questions in each of 5 domains. | [run] |
| C10 | The benchmark trusts its own numbers: nothing recomputes accuracy, McNemar or confidence intervals from raw predictions. `QuestionEvaluation.correct` is taken as given by every report. | [source] |
| C11 | The dataset hash covers the question files and the image folder, but there is no split manifest (the split of each question ID is only inside the JSONL), no test-set lock, and no group/source-aware splitting. The leakage tool checks exact images and trigram near-duplicates (Jaccard >= 0.85) only. | [source] `loader.py`, `leakage.py` |
| C12 | The Cohere usage path reads `usage.tokens.{input,output}_tokens`. That matches the v2 reference (`usage.billed_units` and `usage.tokens`). Billed units are discarded. | [docs] below, [source] |
| C13 | `pipeline.py` is 822 lines; `Solver` is about 750 of them. | [source] |
| C14 | The adaptive module is library and benchmark only; the running `Solver` does not use it. | [source] |
| C15 | CI has no experiment-verification workflow; `release.yml` exists and was not touched. | [source] |

## 3. Provider response schemas (official documentation)

Read on 2026-12-04. Only what the vendor documents is listed; "not documented" means the page did not show it.

| Provider (URL used by the project) | Response ID | Request ID | Usage | Notes |
|---|---|---|---|---|
| Groq `/openai/v1/chat/completions` | `id` (body) | `x_groq.id` (body, shown for non-streaming only) | `usage` (example shows prompt/completion/total tokens and timings; only `usage_breakdown` is formally listed) | No request-ID header documented. Streaming schema for `x_groq` not documented. |
| Cohere `/v2/chat` | `id` (body) | not documented | `usage.billed_units{input_tokens,output_tokens}`, `usage.tokens{input_tokens,output_tokens}` | No request-ID header documented. The narrative "Chat API" guide still shows a `meta` envelope in its sample; the v2 reference documents `usage`. |
| OpenRouter `/api/v1/chat/completions` | `id` (generation ID; can be looked up through `GET /api/v1/generation?id=`) | not documented | `usage` with token counts and `cost` | Dashboard/API lookup is supported for the generation ID. |
| Gemini OpenAI-compat `/v1beta/openai/chat/completions` | `id` (body) | not documented | `usage` (prompt/completion/total, as in Google's compat examples) | The native Gemini API has `responseId` and `usageMetadata`; the compat endpoint's `id` is not documented as a lookup key. |
| Ollama (local) | `id` in the OpenAI-compatible body, generated by the local server | none | `usage` when returned | No server-issued, externally searchable identifier is documented; only a local correlation ID is meaningful. |

Consequences for V6: do not assume a request-ID header exists; record a header only when it is present and say where it came from; Cohere usage in V5 was correct for v2 (C12), so the task is to add the billed units and a legacy-envelope fallback, not to rewrite it.

## 4. Unconfirmed findings

| # | Claim | Status |
|---|---|---|
| U1 | Real providers return `x-request-id` (or similar) response headers. | Not documented for Groq or Cohere; [not verified]. Code will record such a header only if present. |
| U2 | Gemini's compat `id` can be matched to anything in Google's console. | [not verified]. Treated as "lookup unknown". |
| U3 | OpenRouter `usage.cost` equals USD. | The docs describe it as the amount charged to the account (credits). Treated as "as reported by the provider", not independently converted. |
| U4 | A live run of the existing `--live` path works end to end with current model names. | [not verified]: no live run was made, and none will be made without approval. |
| U5 | Coverage figure for the project. | Unknown: coverage is not installed here. |
| U6 | No known security issue in dependencies. | Unknown: pip-audit was not run. |

## 5. Verified V5 claims that still hold

Train, validation and test separation for the adaptive module (`fit`, `select_config` and `prepare` raise on test data; tests cover it); shared model responses through `make_cached_executor` for `research`; mock label on every report; leakage check reports 0 cross-split pairs on 211 questions; confidence is inactive without a confidence-reporting prompt; the V5 mock result (adaptive full 94.3%, majority 97.1%) is a mock result with no domain structure.

## 6. Existing strengths

- Secrets: `redact()` masks known key values and common key shapes; Ollama does not follow redirects; remote Ollama needs consent and now can be revoked.
- Benchmark: deterministic seeds, checkpoint with a metadata header that refuses a mismatched resume, unknown cost stays `None`, `ModelResponseRecord` already has a nullable `confidence`.
- Honest reporting: every report carries an execution-mode header; unknown values are N/A rather than 0.
- 504 tests with mutation-checked cases for the adaptive and judge logic.

## 7. Technical debt

`pipeline.py` size (C13); `Metrics`/`History` clear paths (C5, C6); no experiment manifest or evaluator; the outer retry in `invoke_model` hides attempts (C2); cost attribution under shared responses (C4); metrics `.json` has no versioning; CI has no dependency or security scan step.

## 8. Research limitations

Dataset: 211 questions, 6 Vietnamese, all labels self-declared, no independent review (C8, C9). Statistics: the 35-question test split gives about 13% power for a +10 point gain (about 150 questions needed). Confidence term: unavailable until a confidence-reporting prompt is validated. Complementarity and `select_config` are noisy at this size. No real-provider run exists, so there is no evidence about any strategy on real LLMs. Hashes planned in V6 detect later changes to artifacts; they do not show that the original inputs were true.

## 9. Proposed changes and order (P0 first)

1. Provider traceability: optional `GenerateResult` fields, per-provider extraction, one record per HTTP attempt, no secrets, nulls for anything unavailable (addresses C1, C2, C3, C12).
2. Benchmark schema: carry the new fields through JSON, checkpoint, resume, CSV; mark cache hits (C4); write `provider_request_evidence.csv`.
3. Independent evaluator in a separate package that does not import the runner's metric code (C10), plus an experiment manifest with SHA-256 hashes.
4. Then P1: ground-truth fields and verification (C8), split manifest and test lock (C11), live-run confirmation (C7), verification workflow (C15). Then P2: confidence collection, domain classifier, adaptive changes, storage fixes (C5, C6), architecture (C13).

At the end of each stage the changed files, test results and remaining issues are reported, and work stops for review where a design decision is open.

## Status after P1 (2026-12-05)

The table above is the baseline and is left as it was found.

| # | Status | Where |
|---|---|---|
| C7 | Addressed: `--live` shows a plan and sends nothing until that exact plan is confirmed. Not run live. | `benchmarks/live_plan.py`, `docs/PROVIDER_EVIDENCE.md` |
| C8 | Addressed in structure, not in substance: every label now has a status and method; all 211 are `author_asserted`, 0 independently verified. | `benchmarks/ground_truth.py`, `docs/DATASET_CARD.md` |
| C11 | Addressed: split manifest with per-split hashes, duplicate checks, group-aware splitting, test-set lock with history. A hash is detection, not protection. | `benchmarks/splits.py`, `benchmarks/testlock.py` |
| C15 | Addressed: `verify-experiment.yml` (no secret, no provider call). It has not run on GitHub yet; its commands were run locally. | `.github/workflows/verify-experiment.yml` |
| C4, C5, C6 | Open (Phase 6 / P2). | |

