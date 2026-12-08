# Phase A hardening report (P0.1 secret redaction, P0.2 source fingerprint, P0.3 provider identity)

## 1. Executive summary
- Issues found: 3 P0 (+1 consequence: schema 2 checkpoints may hold credentials). Fixed: 3/3. Not fixed: none of the three; limits below.
- Config schema is now 3. Schema 1 and 2 checkpoints are refused, never migrated.
- Behaviour change to know: a **live** `--resume` is refused unless the account is identified (`AUTOQUIZ_ACCOUNT_<PROVIDER>` or `AUTOQUIZ_IDENTITY_HMAC_KEY`) or `--allow-unknown-identity` is passed.

## 2. Root cause analysis
| Issue | Root cause | Fix |
|---|---|---|
| P0.1 credentials in artifacts | `_endpoints()` stored `provider.endpoint()` verbatim; `OLLAMA_HOST` may hold `user:pass@`; `normalize_ollama_base` keeps userinfo (needed for the request). Reproduced: password in `checkpoint.jsonl` and `experiment_manifest.json` (results/metadata were masked by `redact`) | `sanitize_endpoint` (core/config.py) used by `_endpoints()`; `benchmarks/artifact_guard.py` refuses to write a checkpoint header or manifest holding `user[:pw]@` URLs or known keys |
| P0.2 incomplete source fingerprint | `SOURCE_PACKAGE_DIRS` listed 4 sub-packages. A real mock run imports `pipeline.py`, `triage.py`, `image_utils.py`, `capture/*` which were not hashed | hash every `.py` under `src/autoquiz` and `benchmarks` (only the 2 dataset generators excluded, proven never imported); unclassified non-.py files fail a test; rejection summary groups changed files |
| P0.3 provider identity | `providers_with_key` was true/false only | `provider_identity` per provider: label and/or HMAC-SHA256 keyed by user secret, else `unknown`; strict policy refuses resume under `unknown` |

## 3. Changed files
- `src/autoquiz/core/config.py`: `sanitize_endpoint`, `INVALID_ENDPOINT`.
- `benchmarks/artifact_guard.py` (new); `manifest.py`, `evaluator.py`: guard at the writers, `identity_policy` passed to resume.
- `benchmarks/run_config.py`: sanitised endpoints, whole-tree `source_files()`, `unclassified_files()`, `provider_identity`, `check_resume(identity_policy)`, schema 3, clearer rejection messages.
- `benchmarks/runner.py`: reads identity env vars, `--allow-unknown-identity`.
- Tests: `test_secret_redaction.py`, `test_provider_identity.py` (new); `test_resume_mutations.py` extended; `test_rate_limit_evidence.py` live fixture now sets an HMAC key (needed because of the new strict policy; no assertion weakened).
- Docs: `BENCHMARK_METHODOLOGY.md`, `SECURITY.md`, `CHANGELOG.md`.

## 4. Security verification (all executed)
Canaries: username, password, API key, query token, authorization value, fragment, HMAC key. Checked: every file in the output dir, stdout/stderr, log records, the error of a refused resume, provider exceptions. Mock run, live run (fake HTTP) and live resume: clean. URL cases 1-6 of the task, IPv6 with credentials, no-scheme with credentials, malformed/non-http inputs: pass. The request URL is unchanged (asserted: still contains the credentials). Removing the sanitiser makes the tests fail.

## 5. Fingerprint verification
For each file: fingerprint changed, only that file in the diff, old checkpoint refused naming the file. Files: engine/pipeline, providers/base, core/config, storage/cache, capture/image_processor, capture/ocr, pipeline, triage, image_utils, engine/prompts, benchmarks/evaluator, benchmarks/metrics: all pass. End-to-end runner `--resume` on image_processor, triage, pipeline: exit 2, checkpoint byte-identical. Comment and whitespace change it (conservative); CRLF does not. Added/removed module changes it. `__pycache__`/reports do not. Independent of cwd, tree location, PYTHONHASHSEED. Every module a real benchmark run imports is in `source_files()`. With the old 4-directory list, 10 of the new tests fail.

## 6. Provider identity verification
Same key same identity; other key other identity; same provider+endpoint other account differs; same endpoint other key differs; other provider same key differs; HMAC is not plain SHA-256; HMAC key changed, missing: refused; unknown: refused (strict), warns (`warn`); unknown policy name: error; no credential / mock: nothing to check; credentials in the Ollama URL are part of the identity; malformed label or short HMAC key: error naming the variable, not the value; no key or HMAC key in any artifact.

## 7. Test results
| Suite | Passed | Failed | Skipped | Result |
|---|---|---|---|---|
| Baseline `pytest -q` (before) | 958 | 0 | 0 (1 xfailed) | PASS |
| `pytest -q` (after) | 1028 | 0 | 0 (1 xfailed) | PASS |
| Priority 7 files (re-run after last lint fix) | 207 | 0 | 0 (1 xfailed) | PASS |
| `mypy` / `mypy src benchmarks` | 76 / 88 files | | | no issues |
| `compileall -q src benchmarks tests` | | | | OK |
| CI mock runs (all+image, leakage, research, verify_experiment) | | | | OK (verifier: 247 passed, 1 pre-existing warning) |
| `ruff check .` | | 3 | | FAIL, pre-existing in `tests/fp_child.py`, not touched |

The one xfail is the existing forgery test (unkeyed hashes), documented.
One earlier run had 3 failures (live resume tests refused by the new strict identity policy); fixed in the shared fixture, then the full suite was re-run.

## 8. Remaining risks
- Fingerprint and row hashes are unkeyed: someone with write access can recompute them. HMAC identity does not change that.
- `unknown` identity cannot prove the same account; `--allow-unknown-identity` accepts that. A label is unverified (the user vouches).
- A secret placed in a URL path is not recognised. The guard only catches `user:pw@` URLs and keys it is told about.
- Source fingerprint is conservative (UI edits invalidate resumes); stdlib and non-result dependencies are not covered.
- Old artifacts may contain credentials; nothing rewrites them (see methodology doc). Rotate if real.
- Live HTTP was never exercised against a real provider; fakes only. `capture/` module list in the task matched the repo, `benchmarks/checkpoint.py` does not exist (checkpoint code is in `evaluator.py`/`run_config.py`).

## 9. Final assessment
Security: good (defence in depth, tested). Reproducibility: good. Resume integrity: good against mistakes, not against forgery. Provider identity: good when a label/HMAC key is set; fail-closed otherwise. Regression safety: full suite green; one deliberate behaviour change for live resumes.
