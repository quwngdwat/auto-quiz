# Dataset improvement plan (v2 → later releases)

This is a plan, not a change. No question was added and no label was changed to write it. The numbers below were counted from
`benchmarks/datasets/v2` (version 2.0.0).

## Where the dataset stands

| Part | Count | Note |
|---|---|---|
| Text questions | 181 (train 109, validation 37, test 35) | 5 domains, 35–38 each |
| Rendered image questions | 30 (train 18, validation 6, test 6) | one category: `image_based` |
| Question types | 165 multiple choice, 16 open | open answers have no automatic grader that is more than text equality |
| Languages | 175 English, 6 Vietnamese | no other language |
| Label status | 211 `author_asserted`, 0 independently verified | `ground_truth_reviews.jsonl` does not exist yet |

The test split has 35 text questions. A single question is about 2.9 points of accuracy, so most differences between strategies are not
distinguishable from noise (the report's bootstrap intervals and McNemar p-values say the same). More questions help; more *reviewed* questions
help most.

## Missing domains

Present: mathematics, networking, database, general knowledge, programming. Not present, and relevant to the quiz-solving use of the app:
science (physics, chemistry, biology), history and geography, law and civics, economics and business, language and reading comprehension,
operating systems and security, statistics. Add a domain only with enough questions in each split to measure it (at least 20 test questions
per domain is a sensible floor; below that the domain accuracy is only descriptive).

## Missing question types

True/false, multi-select (more than one correct option), numeric answers with a tolerance, fill-in-the-blank with a closed answer set, and
questions whose distractors were written by someone other than the author of the question. Open questions need a documented equivalence rule
before more are added.

## Language status

Vietnamese has 6 questions, none enough to report a Vietnamese accuracy. Do not publish per-language numbers until each language has a test
split of its own that a reviewer fluent in that language has checked. A translation of an English question is a *related* question, not an
independent one (see leakage below).

## Image-question status

All 30 images are rendered from text by the benchmark itself (`render_question_image`). They test reading rendered text, not photographs,
diagrams, screenshots or handwriting. They say nothing about real screen captures. A realistic image set needs real captures, a licence or
consent note for each, and a reviewer for each label. None exists.

## Duplicate and leakage principles

1. A question lives in exactly one split. Exact and near duplicates (trigram Jaccard ≥ 0.85 on question and options) across splits are an
   error, not a warning, for a release.
2. A paraphrase, a translation, or the same question with other numbers is a near-duplicate in spirit even when the check does not see it. Put
   all variants of one source question in the same split (a `group_id` field is the way to record that; it does not exist yet).
3. Nothing from the test split is used to write prompts, tune weights, calibrate confidence or choose strategies. Calibration uses train and
   validation only (the runner records that the fitted state did not change while scoring).
4. Questions copied from public exams or textbooks may already be in model training data. Record the source of every question; treat a public
   source as a contamination risk and say so in the dataset card.
5. Never add a question *because* a model got it right or wrong.

## Ground-truth review

The review workflow is `python -m benchmarks.review` (list, export, record, import, propose, history, apply).

- A label becomes `independently_verified` only through `apply`, and only when a recorded review confirms the current question text, options,
  answer, type and image bytes (`question_sha256`), names a person as reviewer and a role, a method (`independent_human_review` or
  `official_source_lookup`) and written evidence, and states that the reviewer did not write the question (`independent_of_author: true`).
- A model's output is never a reviewer or evidence; the tool refuses model names and "majority vote" style evidence.
- A blind sheet (`export --blind`) hides the current answer so that the reviewer answers the question first.
- A reviewer who disagrees records a dispute. A disputed label stays as it is until a person decides, and then the change is a new proposal
  and a new review, not an edit.
- Editing a question or its answer makes every earlier review stale. The record is then reported as a problem by `ground_truth check` and by the dataset loader (its evidence no longer matches), and the label needs a new review before it counts again.
- Suggested order: the 35 test questions first, then validation, then train. Two reviewers per test question is better than one.

Work to do: nobody has reviewed anything yet. Until someone does, every result in this repository measures agreement with the author's labels.

## Freezing a release

1. Run `python -m benchmarks.ground_truth check` and `python -m benchmarks.splits check`; both must be clean.
2. Bump the dataset version in `manifest.json`, run `python -m benchmarks.splits write` and `python -m benchmarks.testlock lock`.
3. Commit the lock. A change to the test questions needs `--allow-test-change`, a written reason and a new dataset version; a change to labels
   or metadata only is recorded as a metadata change and leaves the test fingerprint as it was.
4. Tag the commit. Never edit a tagged release; make the next one.
5. The review log is not part of the dataset checksum, so adding reviews does not invalidate an earlier run. Promoting a label (`apply`) does
   change `ground_truth.jsonl` and therefore the checksum: that is a new dataset version.

## Growing the test set without invalidating earlier runs

An earlier run is tied to the dataset checksum and the test fingerprint it measured. To keep it valid:

- Never edit, reorder or remove a question that is already in a released test split. Add new questions as a **new release**
  (for example 2.1.0) whose test split is the old one plus the additions, and keep the old release readable.
- Report old results against the old release, and compare strategies only on questions that exist in both. A result on 2.0.0 is not a
  result on 2.1.0, and the two are not merged into one number.
- New questions enter the test split only after review (see above), so a growing test set does not carry unreviewed labels.
- Do not move a question from train or validation to test to make the test set larger: the strategies were calibrated with it.

## Not in this plan

Adding questions in bulk, generating questions with a model, or changing any label. Each would need the review workflow first.
