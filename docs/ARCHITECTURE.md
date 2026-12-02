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
`triage.py` (local OCR, never raises, 80 ms budget), `pipeline.py` (`execute_hybrid_pipeline`: async race, first valid JSON
wins, the rest is cancelled). `engine/pipeline.py` calls it from `Solver` when `hybrid=True` and falls back to its own race.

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

## Known debt

Weights and model lists are module-level constants. UI layout/rendering still runs manually on Windows; unit tests cover consent, key storage, answer formatting, and grading callbacks using fakes.
