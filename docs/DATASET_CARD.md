# Dataset card: Auto-Quiz benchmark v2 (`benchmarks/datasets/v2`)

Version 2.0.0. Read this before quoting any accuracy figure that was measured on it.

## What it is

211 quiz questions for comparing ways of answering them with language models (single model, voting, adaptive weighting).

| | Text | Image | Total |
|---|---|---|---|
| Questions | 181 | 30 | 211 |
| train / validation / test | 109 / 37 / 35 | 18 / 6 / 6 | 127 / 43 / 41 |

The image questions are the same kind of question rendered as a screenshot-like picture (Pillow). Experiments score the 35 text test
questions; the image benchmark is a separate, optional run.

## Composition

Text questions by domain (`category`): mathematics 38, networking 36, database 36, general knowledge 36, programming 35. Test split: 7 per domain.
Difficulty (text): 82 easy, 64 medium, 35 hard. Image questions: 6 per domain, 10 per difficulty.

| Field | Values | Test split |
|---|---|---|
| Language | English 175, Vietnamese 6 | English only (35 of 35) |
| Type | multiple choice 165, open 16 | 34 multiple choice, 1 open |
| Correct option (test, multiple choice) | A 9, B 9, C 8, D 8 | roughly balanced |

What this means for claims: the test set has no Vietnamese question and one open question, so **no per-language or per-type conclusion can
be drawn from it**. Each domain has 7 test questions, so per-domain differences are within noise. With 35 test questions the 95% interval of
an accuracy near 0.85 is about +/-0.12.

## Where the labels come from

`ground_truth.jsonl` holds one record per question: `question_id, question, correct_answer, domain, language, question_type, source,
source_detail, verification_method, verification_status, reviewer, reviewed_at, notes`. The loader refuses a dataset whose records disagree
with the question file, and the independent evaluator checks the same rules again.

| Source | Rows | What is known |
|---|---|---|
| `curated_verified` | 121 | Written for this repository by its author. No record of who checked the answers or how. |
| `migrated_v1` | 60 | Carried over from Benchmark v1 of this repository (`legacy_id` in the metadata). No record of who checked the answers or how. |
| `synthetic_rendered_pillow` | 30 | Question and answer written by the author; only the picture is generated. The label is not computed from the picture. |

Verification status of every scored row: **`author_asserted`: 211. `independently_verified`: 0.** `metadata.verified: true` on the rows is the
author's claim, not a review. If you need a number you can defend, have a second person check the answers and record it in the file
(`independently_verified`, with `reviewer` and `reviewed_at`).

Statuses and the only methods each may rest on:

| Status | Method | Needs |
|---|---|---|
| `independently_verified` | `independent_human_review` or `official_source_lookup` | a reviewer other than the author, and a date |
| `programmatically_verified` | `programmatic_check` | a date |
| `author_asserted` | `author_assertion` | no reviewer |
| `unverified` | `none` | |

**A model's answer, or several models agreeing, is never a ground truth.** No method accepts it, so a majority vote cannot create or confirm
a label. `unverified` rows may sit in the files, but the loader keeps them out of every split, every prompt and every score.

## Splits and test set protection

`split_manifest.json` lists the question ids of every split with one SHA-256 per split and records which dataset hash it was written for.
`python -m benchmarks.splits check` recomputes all of it from the question files and reports exact and near-duplicate questions across splits
(near-duplicate = character-trigram Jaccard overlap of question and options of 0.85 or more, `benchmarks/leakage.py`). Splits are stratified by
category and difficulty with a seed, and questions that share `metadata.group` stay in one split. The committed split was not changed by this.

`test_lock.json` locks the test set: a fingerprint of every test question with its options, correct answer, category, difficulty and image bytes,
plus a history of every change to the dataset (kind, dataset version, fingerprint, previous fingerprint and version, reason, date).

- A run refuses to start (exit 2) when the test questions or answers differ from the locked ones. There is no flag to skip this.
- `python -m benchmarks.testlock lock` records what changed since the lock was written, as an entry with a `kind`:
  `version_only` (only the version changed; the test fingerprint, train, validation and metadata did not), `train_validation_changed`,
  `metadata_changed` (ground-truth records or manifest fields) — all keep the test fingerprint and never claim the test set changed.
  A lock written before `parts` existed (version 1) is migrated once, history untouched; what train, validation and metadata were before the
  migration is unknown and is not guessed.
- A **changed test set** is never recorded by itself. It needs a new dataset version in `manifest.json` and a deliberate
  `python -m benchmarks.testlock lock --allow-test-change --reason "..."`, which keeps the fingerprint before and after, the reason and the time as a
  `test_changed` entry. The lock refuses a changed test set under the same version, so results on two different test sets are never presented as one.
- A missing, unreadable or corrupt lock is reported and never replaced by a fresh one (restore it from version control). Writes are atomic
  (temp file in the same directory, fsync, replace), so a failed write leaves the old lock.
- The independent evaluator recomputes the fingerprint from the dataset files and compares it with the lock, the results and the experiment
  manifest, and checks that the history is coherent.
- Test labels never reach fitting: the runner rejects test questions as fit data, the adaptive engine refuses test observations itself, and each
  strategy's fitted state is fingerprinted before the validation pass and after the validation and test passes. A strategy whose state changes while
  it is scored is stopped (`TestLeakageError`), and the evaluator rechecks the three fingerprints. Calibration and hyperparameters are selected on
  validation only. The image benchmark scores test images only; it no longer falls back to other splits.

What this does **not** do: a hash is not a safe. Anyone who can edit the repository can edit the test set and `test_lock.json` together; the lock
makes that a visible change with a reason and a version, not an impossible one. Review changes to `test_lock.json` like code (branch protection or
CODEOWNERS). The fitted-state fingerprint covers what a strategy reports through `learned_state()`; it cannot see state a strategy keeps elsewhere.
A test set that has been looked at while building strategies is not untouched: the lock records that the files did not change, not that nobody read them.

## Limits

- Labels were not independently checked. A wrong label counts a correct model answer as an error.
- 35 test questions: wide intervals, and small differences between strategies are not detectable.
- English-only test split; the 6 Vietnamese questions are in train and validation.
- General-knowledge, programming and networking questions are common knowledge. A model may have seen similar questions in training, so a
  high score does not show that it reasons well. No contamination test has been run.
- Exact and near-duplicate questions across splits are checked (`benchmarks/leakage.py`); that is not a
  guarantee that no paraphrase of a test question exists in train.
- Questions are single-topic textbook-style items, not a sample of real exam questions.

## Licensing

The repository is MIT licensed (`LICENSE`), and the questions are part of it. They were written for this repository or carried over from its
earlier benchmark. No third-party question bank was imported as far as the repository history shows, but every item was **not** audited
against outside sources, so do not assume it is free of third-party text. Rendered images are generated by `benchmarks/generate_benchmark_images.py`.

## Use

Intended for comparing strategies on the same questions, with the paired statistics in `evaluation/`. Not intended as evidence of how a
model performs on any real course, exam or user. Rebuild or edit the dataset only through `python -m benchmarks.ground_truth init` and
review each new record; adding a question without a reviewed record leaves it `unverified` or `author_asserted`.
