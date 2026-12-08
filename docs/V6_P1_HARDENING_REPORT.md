# V6 P1 hardening report

Scope: fix benchmark integrity, retry accounting, the test lock and storage. No real API was called, no dataset question or label was added or
changed, no old benchmark result was edited, nothing was committed or pushed.

## A. Executive summary

- **Resume cannot mix configurations.** A checkpoint carries a configuration snapshot and its fingerprint; a resume with any other setting (or a
  legacy checkpoint, or an edited one) is refused with the list of differing fields.
- **The HTTP request bound follows the real control flow.** Worst case = calls × executor repeat (2) × HTTP-400 repair re-send (2 where a provider
  can repair) × (1 + max_retries). `full` and unknown providers are "UNKNOWN", never a made-up number. `--max-http-requests N` is enforced exactly,
  before each send.
- **The Groq/Gemini 400 repair re-send records its reason** (`parameter_fallback`) on the first attempt.
- **The test lock tells a version bump from a test change.** Lock v2 keeps train/validation/metadata fingerprints; a changed test set needs
  `--allow-test-change`, a reason and a new dataset version. A v1 lock is migrated without inventing parts.
- **Storage no longer fails silently or half-writes.** Metrics and history use atomic writes, damaged files are quarantined, legacy rows are
  migrated, and `clear()` reports failure.
- **Ground-truth provenance has a real workflow.** `independently_verified` needs a recorded human review (reviewer, role, method, evidence,
  independence from the author, timestamp, hash of the question and answer reviewed). All 211 labels are still `author_asserted`.
- **The independent evaluator got stricter** (configuration, split, ids, evidence levels, completeness) and has tamper tests for every case in the
  task list. It still imports nothing from `benchmarks` or `autoquiz`.
- Two gaps were found *by the new tamper tests* and fixed: an edited provider request id (ledger or CSV, with hashes refixed) and an edited `split`
  on a prediction were not caught before.

Gates: compileall, pytest (908), ruff (check and format), mypy (91 files) and the mock evaluator pass. Bandit and pip-audit could not run.

## B. Change log

| File | Change | Reason | Test |
|---|---|---|---|
| `benchmarks/run_config.py` (new), `benchmarks/evaluator.py`, `benchmarks/runner.py` | configuration snapshot + fingerprint, `check_resume`, mismatch report | P0.1 mixed-config resume | `tests/test_run_config.py` |
| `benchmarks/http_bound.py`, `benchmarks/request_budget.py` (new), `benchmarks/live_plan.py`, `benchmarks/strategies/base.py`, `benchmarks/runner.py` | worst-case HTTP bound from the real retry layers; `--max-http-requests` | P0.2 | `tests/test_http_bound.py`, `tests/test_live_cli.py` |
| `src/autoquiz/providers/base.py` | `PARAMETER_FALLBACK` retry reason, `GenerateRequest.before_send` | P0.3, cap enforcement | `tests/test_parameter_fallback.py` |
| `benchmarks/testlock.py`, `benchmarks/datasets/v2/test_lock.json` | lock v2 history kinds, parts, migration | P0.4 | `tests/test_test_lock_changes.py`, `tests/test_test_lock.py` |
| `benchmarks/ledger.py` | newline guard after a cut-off line, `seq = max + 1` | P0.5 | `tests/test_ledger_audit.py` |
| `src/autoquiz/core/atomic.py` (new) | atomic write, quarantine copy, append | P1 storage | `tests/test_storage_hardening.py` |
| `src/autoquiz/storage/metrics.py`, `history_store.py`, `ui/settings.py` | atomic save, schema 2 envelope, recovery, legacy migration, `clear()` result | P1 storage | `tests/test_storage_hardening.py`, `test_storage*.py`, `test_ui.py` |
| `benchmarks/ground_truth.py`, `benchmarks/loader.py` | evidence model; `independently_verified` needs matching review | P1 provenance | `tests/test_ground_truth.py`, `tests/test_review.py` |
| `benchmarks/review.py` (new) | CLI: list, export (blind), record, import, propose, history, apply | P1 review workflow | `tests/test_review.py` (28 tests) |
| `benchmarks/reporter.py`, `evaluation/evaluator.py` | `evidence_level` column; levels recomputed; id cross-checks CSV ↔ ledger ↔ predictions | P1 evidence | `tests/test_rate_limit_evidence.py` |
| `evaluation/evaluator.py` | configuration checks, split check, artifact completeness, `missing_evidence` | P1 evaluator | `tests/test_evaluator_tamper.py` |
| `src/autoquiz/core/logger.py`, `storage/failures.py` | `redact` hides the home folder; `RedactingFilter` on the storage logger covers the message and traceback | P2 logging | `tests/test_storage_failures.py` |
| `docs/PROVIDER_EVIDENCE.md`, `docs/DATASET_CARD.md`, `docs/DATASET_IMPROVEMENT_PLAN.md` (new) | documentation | P1 | – |
| `experiments/sample_mock_experiment/` | regenerated (mock) so it carries the new fields | the old one was legacy | CI step `test_the_evaluator_step_passes_on_every_committed_experiment` |

## C. Before / after

| Bug | Before | After |
|---|---|---|
| P0.1 resume | a checkpoint was resumed whatever the settings | refused unless the fingerprint is identical; names every differing field; legacy and edited checkpoints refused |
| P0.2 estimate | a flat multiple of calls | per-layer bound; unprovable plans need a cap; a proven max above the cap is refused |
| P0.3 Groq 400 | the repair re-send had no reason | first attempt marked `parameter_fallback` |
| P0.4 lock | any change looked like a test change | `version_only`, `train_validation_changed`, `metadata_changed`, `test_changed` are told apart |
| P0.5 ledger | a cut-off last line could join the next entry | a newline is added first; sequence continues after the highest number |
| Storage | non-atomic writes, silent loss | atomic replace, quarantine, schema versions, failures reported |
| Ground truth | the status field could be raised by editing it | needs a review that matches the question as it is now |
| Evaluator | an edited request id or split passed | both fail |

## D. Test report

| Check | Result | Evidence |
|---|---|---|
| Pytest | PASS | `python -m pytest`: 908 passed, 0 failed (110 s) |
| Ruff | PASS | `ruff check .` clean; `ruff format --check .` 153 files already formatted |
| MyPy | PASS | `mypy src benchmarks evaluation`: no issues found in 91 source files |
| Compile | PASS | `python -m compileall -q src benchmarks evaluation`: no output, exit 0 |
| Mock evaluator | PASS | `python -m evaluation.verify_experiment --experiment experiments/sample_mock_experiment --strict`: 472 passed, 0 failed, 0 warnings. Labelled MOCK; it is not provider evidence |
| Bandit | BLOCKED | not installed, and the sandbox has no network to install it. Not run |
| pip-audit | BLOCKED | not installed, no network. Not run |
| Coverage | BLOCKED | not run (no `coverage`/`pytest-cov` here) |
| Secret scan | PASS | grep for key shapes (`gsk_`, `AIza`, `sk-or-`, private keys) and for `/home/claude`, `/root` in docs, experiments and datasets: no hit |

Mutation checks done by hand (change the code, see the tests fail, restore): evidence matching without the question hash, without the
reviewer, the CSV id comparison, and the earlier P0 ones. The tests failed each time.

Windows: paths use `pathlib`, text is read and written as UTF-8, `os.replace` is used for atomic writes, and the CSV is opened with `newline=""`.
Not verified here (Linux only): `os.replace` raising `PermissionError` when another process holds the file, `fsync` of a directory (skipped on
Windows), file locking between two app instances, and CRLF checkouts of `ground_truth.jsonl`. The dataset hash normalises CRLF to LF on purpose.

## E. Research limitations

- The evaluator shows that the files agree with each other and with the dataset. It does not show that the dataset labels are true, that a
  provider really served the calls, or that the run happened. A forger who rewrites every file and hash consistently, with plausible ids, is not
  caught; that needs the provider's own records.
- `externally_reconciled` is never written. Nothing here was matched against a dashboard or an invoice.
- No label is independently verified: every result measures agreement with the author's labels. The test split has 35 text questions, so most
  differences between strategies are within noise.
- `pricing.json` has no prices, so cost is UNKNOWN, not 0.
- Hashes detect a change after the run. They do not prove the original inputs were truthful.
- The image questions are rendered text, not real screen captures.
- Results from 2.0.0 are not comparable with any later dataset release.

## F. Remaining issues

**Critical:** none known.

**High**
- No label has been reviewed by a second person. The workflow exists; the work does not.
- Bandit and pip-audit were never run; run them in an environment with network access before a release.

**Medium**
- Ctrl+C while a request is in flight leaves no attempt record for that request (the ledger holds only finished attempts).
- The HTTP bound is conservative: real runs send fewer requests. `full` has no bound; use `--max-http-requests`.
- An older app version cannot read Metrics schema 2 files.
- Legacy checkpoints are refused, not migrated (a migration would have to guess their settings).
- The evaluator does not read `ground_truth_reviews.jsonl`; it checks the dataset's records. The dataset loader checks the log.
- A mixed-configuration resume is prevented when the run starts; afterwards the evaluator can only see one configuration fingerprint.
- The artifact without a configuration snapshot (legacy) is accepted with a warning; the same artifact with only half of it removed fails.

**Low**
- Windows behaviour listed in section D is untested.
- `type: ignore` remains in 6 places (attaching attributes to exceptions, optional `winsound`, a few typed-table spots); each has a reason.
- `run.py` was reformatted by `ruff format` (whitespace only).
- The review log is not part of the dataset checksum, so a deleted review is not detected by a hash.
