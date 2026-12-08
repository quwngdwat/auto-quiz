# Security notes

## What leaves the computer

| Destination | What is sent | When |
|---|---|---|
| Cloud providers (Groq, Gemini, OpenRouter, Cohere) | captured screen area (JPEG) and OCR/transcribed text | only after the cloud consent dialog |
| Ollama on this computer (`localhost`, `127.0.0.0/8`, `::1`) | same | no prompt (never leaves the machine) |
| Ollama anywhere else (LAN, VPN, internet, any DNS name) | same | only after you approve that exact address |

## Remote Ollama policy

`core.config.classify_endpoint(url)` parses the URL (`urllib.parse`) and the host (`ipaddress`) and returns
`loopback`, `private`, `public`, `hostname` or `invalid`. Only `loopback` is local.

- `private` (192.168.x, 10.x, link-local) is not trusted: another machine still receives the screenshot.
- A DNS name is never resolved by the check (resolution can change and would leak a lookup), so it counts as remote, except the literal `localhost`.
- Look-alikes are remote: `localhost.evil.com`, `127.0.0.1.evil.com`, `http://127.0.0.1@evil.com` (the host is `evil.com`), `2130706433`.
- `Solver.ollama_permitted()` is checked first in `ollama_target()`, the only place that selects an Ollama model, so a refused endpoint gets no screenshot, no prompt and not even the model-list request.
- Consent is asked once per address (`scheme://host:port`) when you press Start, mentions when the address is plain `http`, and is stored as `ollama_remote_consent` in `quiz_config.json` (`ollama_remote_asked` remembers a "No"). Settings > Privacy lists every allowed address with a **Revoke** button. Revoking removes the address from `ollama_remote_consent` and from `ollama_remote_asked` (so the next Start asks again), saves the config, clears the answer caches and stops a running request. It applies to the next request because `ollama_permitted()` reads the list every time; a request already on the wire cannot be recalled.
- Ollama requests do not follow redirects, so a 3xx cannot carry the screenshot to another host.
- `user:password@host` in `OLLAMA_HOST` is masked in logs; the consent dialog and logs show only `scheme://host:port`.

## Benchmark artifacts

A benchmark never writes a credential to disk: endpoints are stored without username, password, query or fragment, API keys are never copied, and the account behind a key is recorded only as a label you chose or an HMAC keyed with `AUTOQUIZ_IDENTITY_HMAC_KEY`. A writer that would still write a `user:password@` URL or a known key stops instead. The real `OLLAMA_HOST` (credentials included) is still what the request is sent to. Details, limits and what to do with older artifacts: `docs/BENCHMARK_METHODOLOGY.md`, "Resume integrity".

## Storage failures

History and statistics write failures (permission, full disk, I/O error, unserialisable row) are logged once with the original traceback until a write succeeds again, shown in the log panel, and never crash the app. The message shown names the file, not its directory, and passes through `redact()`; the traceback in the log file can still contain the full path. Caches and the question bank degrade to a miss on error.

## Other behaviour

- API keys live in the OS keyring (or environment variables); `redact()` masks keys, bearer tokens, `?key=` query values and URL credentials in logs.
- Screenshots are not written to disk. The question bank (opt-in) stores question text locally; "Delete all" removes it.
- The Ollama endpoint comes from your own environment or config, not from remote input, so classic SSRF (a remote party choosing the URL) does not apply; the policy above protects against a wrong or hostile `OLLAMA_HOST` value.

## Not covered

HTTPS certificate handling is the `requests` default (verification on). Hostnames are not resolved, "Delete all" (`HistoryStore.clear`) still raises on a permission error and is not wrapped, so a DNS name that points at 127.0.0.1 is still asked about. `bandit` and `pip-audit` run in CI; they could not be run in the development sandbox.

`.github/workflows/verify-experiment.yml` runs with `contents: read`, uses no secret, refuses to run if a provider key is present, triggers on `pull_request` (never `pull_request_target`) and makes no provider request.
