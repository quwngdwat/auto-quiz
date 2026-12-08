# Provider evidence

What a benchmark run records about each provider request, and what that does and does not prove.

## What is recorded

`provider_attempt_ledger.jsonl` has one line per provider call, written the moment the call ends and flushed at once. It is the complete
record: calls that failed, calls made while preparing a strategy or in the validation pass, and every call of a question the run was
stopped on, none of which become predictions. It sits below the response cache, so a cache hit is never counted as a request.
`provider_request_evidence.csv` is the same data as one row per HTTP attempt (a retry is a new attempt), with the columns `phase`,
`call_seq` and `call_final_state` added. A value the provider did not return is empty (`null` in JSON), never `0` and never invented.

How a call ended (`final_state`):

| State | Meaning |
|---|---|
| `succeeded` | The last attempt was HTTP 200. Only these calls carry a request ID, response ID, tokens or cost. |
| `rate_limited` | The call raised `RateLimited`: a 429 with a wait, a rejected key (401), a missing model (404), or a 5xx/overload after the retries. `wait_s` is the wait the provider asked for. |
| `timeout` | The last attempt got no reply within the read timeout. |
| `cancelled` | The call was cancelled (the user pressed Stop, or Ctrl+C). |
| `failed` | Any other error, including a missing API key (no attempt was sent). |

`retries_exhausted` is true when every allowed retry was used and the last answer was still a transient failure (5xx or no response).
If the run stops on a call, the question it belongs to is not a prediction: it is left out of the results and the checkpoint, and
`metadata.interruption` names the strategy, phase, question and cause. A resume (`--resume`) appends to the same ledger as a new
`session` and keeps the experiment ID; it never rewrites earlier lines.

Limit: a call interrupted by Ctrl+C while a request was in flight has no recorded attempt, because no reply was received. The request may
still have reached the provider, so check the provider's own usage page after an interrupted run.

| Field | Source |
|---|---|
| `request_id` | Issued by the provider only: response body `id` (OpenAI-style APIs, Cohere), `x_groq.id` (Groq), or a documented response header. |
| `response_id` | The body `id` when it differs from `request_id`. |
| `local_correlation_id` | A uuid4 made locally, one per call. It is **not** a provider ID and never appears as `request_id`. |
| `input_tokens`, `output_tokens` | The provider's own `usage` block. Cohere v2: `usage.tokens`. Missing means unknown. |
| `cost_usd` | Only where the provider reports it (OpenRouter `usage.cost`). Otherwise empty; the benchmark never estimates a cost into this column. |
| `http_status`, `latency_ms`, `retry_reason`, `error` | Measured locally. Authorization headers, keys and cookies are never stored. |

| Provider | Request / response ID | Usage | Lookup in the provider's own dashboard |
|---|---|---|---|
| Groq | body `id`, `x_groq.id` | `usage` | not confirmed in the docs |
| Cohere (v2 `/v2/chat`) | body `id` | `usage.billed_units`, `usage.tokens` | not confirmed in the docs |
| OpenRouter | body `id` (the generation id) | `usage`, `usage.cost` | `GET /api/v1/generation?id=` |
| Gemini (OpenAI-compatible) | body `id` | `usage` | not confirmed in the docs |
| Ollama (local, `/v1/chat/completions`) | none kept: the local server's `id` is not a provider ID | `usage.prompt_tokens`, `usage.completion_tokens` | not applicable; local only |

Cache hits are not requests. They are marked `cache_hit` in the predictions and have no row in the CSV.

## Verification status

The artifact can only ever say one of:

- `locally recorded only`: the call was logged here and the provider returned no ID.
- `provider metadata recorded`: the provider returned an ID. This says the field was present, nothing more.
- `unavailable`: the attempt got no HTTP response (connection error or timeout), so the provider has nothing to match. A call the user cancelled leaves no row at all.

`dashboard matched` and `independently confirmed` exist as names but are never written by the code. Setting one needs a person to compare a row
with the provider's own records, and `python -m evaluation.verify_experiment` fails a file that claims one.

## Evidence levels

Each CSV row also carries `evidence_level`, the plain name of what the row supports:

| `verification_status` | `evidence_level` | Meaning |
|---|---|---|
| `unavailable` | `not_verified` | no HTTP response; nothing to check |
| `locally recorded only` | `recorded_by_application` | this application logged the attempt; the provider gave no id |
| `provider metadata recorded` | `provider_id_available` | the provider returned an id; the id is present, not matched to anything |
| `dashboard matched`, `independently confirmed` | `externally_reconciled` | only with real reconciliation data against the provider's records; the code never writes it and the evaluator rejects it |

Five different identifiers are never merged: the **correlation id** (ours, one per logical call), the **provider request id**, the **provider
response id**, the **HTTP attempt** number inside a call, and the **call sequence** (the ledger's logical call). The evaluator compares the
ids in the CSV, the ledger and the predictions with each other and fails when they differ. An older CSV without `evidence_level` is accepted
with a warning.

## Live runs: plan and confirmation

`--live` first prints the plan and sends nothing: dataset path, version and SHA-256, question counts and label verification, strategies, every
provider and model with its calls and cache hits and its maximum retries, the estimated logical calls, estimated HTTP requests, **maximum HTTP
requests**, estimated token usage, estimated cost, retry budget, cache assumptions, the request cap, the stated assumptions, the output folder and a
plan id. The call counts come from an offline dry run of the same strategies with the mock providers, so they are an estimate. Cost is shown only
for models with a price in `benchmarks/pricing.json` and only for input tokens (an unpriced model is "UNKNOWN", never 0).

### Counting requests

| Term | Meaning |
|---|---|
| logical call | a strategy asks one model one question (`invoke_model`) |
| executor call | what is sent below the strategy: the first, plus one repeat after a RateLimited with a wait of at most 5 s |
| cache hit | an executor call answered from the shared-response cache: **no HTTP request** (and no ledger entry) |
| HTTP attempt | one real request: the first send, a transient-error retry (500/502/503/504, connect errors) or a parameter fallback |
| parameter fallback | `_generate` re-sends after an HTTP 400 it can repair (Groq qwen, Gemini minimal effort): a second `_post` with its own retries |
| failed logical call | a logical call that ended without an answer; it has attempts in the ledger but is never a prediction |

`max_http = Σ over models (calls + cache hits) × 2 executor calls × (2 if a fallback is possible) × (1 + max_retries)`. A cache hit is counted as a
miss in the maximum because a failed first call is never cached, so the "hit" would have sent real requests. The bound is deliberately
conservative: not every layer can reach its maximum together (a call that exhausts its retries has a 15 s wait and is not repeated). The retry
settings are read from the provider objects, not copied, and the tests check that the bound is never below the requests actually sent in
table-driven scenarios (no retry, one retry, retries exhausted, RateLimited repeat, both combined, fallback, fallback plus retries, cache hits).

**When no bound can be proven** the plan says `UNKNOWN, cannot be proven` with the cause and the live run is refused (exit 2, nothing sent). Causes:
the `full` strategy (the production Solver decides how many model calls a question needs), a provider that overrides `_post`, `_generate` or
`generate`, or a provider without a usable `max_retries`. `--max-http-requests N` makes such a run possible: the cap is checked before **every**
request under a lock (so it is exact with parallel models), the request number N+1 is never sent, and the run stops as a resumable interruption
(the call is filed as `cancelled`; a resume starts a new count). A cap below a *proven* maximum also refuses the run. The cap is part of the plan
id. Not covered by these numbers: the separate image benchmark.

An HTTP 400 that is answered by the fallback is recorded as `retry_reason = http_400_parameter_fallback` on that attempt, so the ledger, the CSV
and the evaluator see a non-final attempt with a reason like every other retry (`http_503`, `connect_timeout`, `connection_error`).

Requests start only after you confirm that exact plan: type `yes` at the prompt, or, without a terminal, pass `--confirm-plan <plan id>`. A changed
dataset, strategy list, seed, model list or output folder changes the id and invalidates an earlier approval. `--plan-only` shows the plan and exits.
Exit code 3 means "not confirmed, nothing was sent". The confirmed plan and how it was confirmed are stored in `experiment_manifest.json`, and the
evaluator checks that the plan id matches the plan, that the plan is for this dataset, strategies and seed, and warns when the ledger holds more HTTP
attempts than the confirmed maximum or cap (a resumed run repeats the interrupted question), and fails a v2 plan that has neither.

## Checks

`python -m evaluation.verify_experiment --experiment <dir>` checks, from the files alone: one CSV row per recorded attempt, attempt numbers 1..n,
a retry reason on every attempt but the last, no negative tokens or costs, no provider ID shared by two different calls, every cache hit having an
original, and for a mock run no provider ID and no evidence row.

It does not check that an ID exists at the provider. Hashes in `experiment_manifest.json` show that a file was not edited after it was written;
they do not show that what was written was true.

A mock run (`--mock`) makes no provider requests, so its CSV has a header and no rows, and every artifact it writes carries
`MOCK / NOT REAL PROVIDER EVIDENCE`.
