# Benchmark V2 Methodology

## 1. Train / Validation / Test Isolation & Leakage Prevention

- **Zero ID overlap:** `validate_dataset()` enforces globally unique question IDs across `train`, `validation`, `test`, and between text and image files.
- **Dynamic weights:** `DynamicWeightingStrategy.prepare()` accepts only `train` and `validation` questions (raising `ValueError` if any `test` item is passed), fits `DYN_MULT` via `autoquiz.engine.stats.load_dynamic_weights()`, freezes a local snapshot, and clears `DYN_MULT` before/after evaluating `test`.
- **Confidence calibration:** `calibration_metrics()` fits histogram binning (`autoquiz.engine.evaluation.fit_binning`) strictly on `validation` decisions and evaluates raw + calibrated Brier Score and ECE on `test`.

## 2. Classification & Failure Accounting

- **All-question accuracy:** `correct / total_questions`. Timeouts, HTTP errors, refusals (`CANNOT`), and unmappable replies stay in the denominator (`correct=False, answered=False`).
- **Answered accuracy & coverage:** `correct / answered_questions` and `answered_questions / total_questions`.
- **Macro & Micro F1:** Computed across all ground-truth labels; missing/invalid answers count as false negatives for their true class.

## 3. Confidence Normalization

- Raw strategy confidences are normalized to `[0, 1]` before Brier/ECE computation.
- Live `FullPipelineStrategy` and `WeightedVotingStrategy` convert `voting.confidence_score` (`5..99%`) via `conf / 100.0`, while `MajorityVotingStrategy` uses `top_votes / valid_votes`.
- Raw confidences are never claimed to be calibrated probabilities; calibrated probabilities come solely from validation-fitted histogram binning.

## 4. Latency & Cost Accounting

- **Latency:** Measured with `time.monotonic()`; reports `mean`, `median`, `p95` (linear interpolation), `min`, `max`, `requests_per_question`, `timeout_rate`, and `error_rate`.
- **Cost:** Driven by `benchmarks/pricing.json` (`version: 1.0.0`). If token usage (`input_tokens`/`output_tokens`) or numeric USD rates are unavailable (`null`), request and question costs are reported as `None` (`unknown`)—never coerced to `0.0`.

## 5. Statistical Comparison

- All strategies evaluate the exact same `test` question set (`paired_n`).
- Significance vs `Single Model` is measured using:
  - Exact two-sided **McNemar's test** (`mcnemar_p`)
  - **95% Bootstrap Confidence Interval** (`n_boot=1000`, seeded) on paired accuracy differences.

## 6. Image Benchmark Separation

Image recognition is evaluated separately on `benchmarks/datasets/v2/image_questions.jsonl` across four modes (`text_only`, `transcription`, `image_direct`, `full_pipeline`), reporting `transcription_accuracy`, `mean_cer` (Levenshtein character error rate), `mean_ter` (token error rate), `option_extraction_rate`, `accuracy`, `mean_latency_s`, and `failure_rate`.


## Resume integrity (V6 P2 Phase A)

A checkpoint is resumed only if the run proves the same configuration (`benchmarks/run_config.py`, schema 3). The fingerprint is SHA-256 over a strict canonical JSON of the fields below. Nothing else decides compatibility.

**What the source fingerprint covers (`source.files`).** The SHA-256 of every `.py` file under `src/autoquiz/` (all sub-packages, and the top-level `pipeline.py`, `triage.py`, `image_utils.py`, `main.py`, the UI) and under `benchmarks/`, keyed by relative POSIX path and sorted by it. Line endings are normalised (CRLF = LF). Any other edit, a comment or a trailing space included, changes it: the policy is conservative. A new or deleted module changes it too. `__pycache__`, `benchmarks/reports/`, datasets and runtime data are not hashed (data is covered by `dataset.*` and `pricing.sha256`). The only two `.py` files left out are `benchmarks/build_v2_dataset.py` and `benchmarks/generate_benchmark_images.py`: they build the dataset and its images, which are hashed as data, and a test runs the benchmark and checks that neither is ever imported. A test also fails when a non-Python file appears in these trees without being classified (`NON_SOURCE_PATTERNS`). A git commit SHA is recorded for people and never hashed. Not covered: the Python standard library, installed packages other than the result-relevant ones in `runtime.dependencies`, and the machine.

**Other fields.** Execution mode, seed, dataset (version, checksum, split manifest, test fingerprint, bytes of every scored image), strategy names and `strategy_map`, prompt version, evaluation, retry, timeout, concurrency, cache and pricing settings, `endpoints`, `provider_identity`, Python minor version and dependency versions.

**What may be stored in an artifact.** Checkpoint header, `benchmark_results.json`, `benchmark_metadata.json` and `experiment_manifest.json` carry the configuration, so they may hold only: provider ids, model names, endpoints as `scheme://host[:port]/path` (see below), whether a provider has a key (`providers_with_key`), the identity record below, hashes, versions and results. Never an API key, a token, an Authorization value, a URL username or password, a query string, a fragment or the HMAC key. Two layers enforce it: the configuration is built without them, and `benchmarks/artifact_guard.py` refuses to write a checkpoint header or manifest that still holds a `user[:password]@` URL or a known API key (the run stops, nothing is written, the message names the file and never the value).

**How an endpoint is sanitised.** `autoquiz.core.config.sanitize_endpoint` keeps scheme, host, port and path, and drops username, password, query and fragment (`https://u:p@example.com:8443/api?token=x` is stored as `https://example.com:8443/api`). A URL without a scheme is read as http; IPv6 keeps its brackets. A value that does not parse as an http(s) URL is stored as `invalid-endpoint`, never in part. It is used only for what is stored: the URL a request is sent to is unchanged. Limit: a secret placed in the URL *path* cannot be recognised and is kept.

**Provider identity (`provider_identity`).** The endpoint says where a provider is called and `strategy_map` which models; `provider_identity.<provider>` says with which account. Each entry is one of:

- `mock`: a mock run, no real credential.
- `absent` / `none`: no key / a local server with nothing to log in with.
- `identified`: carries `account` (a label you chose in `AUTOQUIZ_ACCOUNT_<PROVIDER>`, 1-64 characters of letters, digits, `.`, `_`, `@`, `-`; the program cannot check it, you vouch for it) and/or `hmac_sha256`: HMAC-SHA256, keyed with `AUTOQUIZ_IDENTITY_HMAC_KEY` (at least 16 characters), over the provider, the API key and the credentials in the URL. Keep the HMAC key stable and secret; it is never stored or logged, and a new key every run would make every resume fail. A plain SHA-256 of an API key is deliberately not used: anyone who gets the artifact could test guessed keys against it.
- `unknown`: a credential is present and neither a label nor an HMAC key was given.

What `unknown` means: nothing identifies the account, so two different keys give the same fingerprint, and the program does not claim they are the same. A resume under `unknown` is **refused** by default (fail-closed). `--resume --allow-unknown-identity` accepts the risk and prints an `UnknownIdentityWarning`; it never overrides a mismatch of anything that is identified. A changed HMAC key, a different key under the same HMAC key, or a different label are all refused with `provider_identity` named (which of them it was cannot be told: neither secret is stored). The identity is run metadata for compatibility; it is not authentication and grants nothing.

Refused with a field-by-field reason (changed source files are listed one by one, with a count per directory): another fingerprint, a snapshot edited without its fingerprint, missing or inconsistent header fields, an unsupported schema (schemas 1 and 2 are not migrated), a header that is not the first line or appears twice, a row without a valid hash, a row of a strategy outside the configuration, an unidentified account (above). The refused file is never rewritten, migrated or extended.

**Old checkpoints and artifacts.** A schema 1 or 2 checkpoint is refused: start a new experiment in a new `--out-dir`. Artifacts written before this change by a run whose `OLLAMA_HOST` (or another endpoint) contained `user:password@` hold that credential in `checkpoint.jsonl` and `experiment_manifest.json` (`benchmark_results.json` and `benchmark_metadata.json` had it masked). Nothing rewrites or deletes them. If the credential is real: treat it as exposed and rotate it; then, for anything you will share, copy the folder, remove the credential from the copy (or drop `checkpoint.jsonl` and regenerate the manifest from a new run), and keep the original private. Search with `grep -rEl '://[^/ ]+@' <folder>`. Editing a manifest or checkpoint by hand breaks the hashes that verify it, so a redacted copy is for sharing, not for resuming or for `verify_experiment`.

**Limits.** The fingerprint and every row hash are unkeyed SHA-256: someone who can write the checkpoint can rewrite rows and recompute all of it. They guard against mistakes, edits and mixed-up files, not forgery (a keyed MAC or signed manifest would be needed; `tests/test_resume_mutations.py::test_a_full_rehash_forgery_is_refused` is an expected failure that documents it). HMAC identity binds a run to a key only for someone who does not hold the HMAC key; whoever holds it can compute any identity. Neither is an anti-tampering control against a person with full write access to the artifacts. `reviews.jsonl` and manifest prose are provenance, not result inputs. A different patch release of Python does not change the fingerprint.
