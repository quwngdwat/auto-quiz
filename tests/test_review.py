"""Ground-truth provenance: a label is independently verified only when a person's recorded review matches the question and answer as they are."""

import dataclasses
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from autoquiz.core.atomic import append_line
from benchmarks import ground_truth as gt
from benchmarks import review
from benchmarks.loader import load_dataset
from benchmarks.testlock import fingerprint_test_set, write_lock

V2 = Path(__file__).resolve().parent.parent / "benchmarks" / "datasets" / "v2"
QID = "v1_q001"
WHO = {
    "reviewer": "Tran Van A",
    "role": "maths teacher, not the author",
    "method": "independent_human_review",
    "evidence": "worked by hand and checked in the textbook p. 14",
}


@pytest.fixture
def root(tmp_path):
    return Path(shutil.copytree(V2, tmp_path / "v2"))


def answer_of(root, qid=QID):
    return json.loads(next(x for x in (root / "ground_truth.jsonl").read_text(encoding="utf-8").splitlines() if f'"{qid}"' in x))["correct_answer"]


def confirm(root, qid=QID, **kw):
    return review.record_review(root, qid, reviewer_answer=answer_of(root, qid), independent_of_author=True, **{**WHO, **kw})


def tree_hash(root):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.iterdir()) if p.is_file()}


def statuses(root):
    out = {}
    for line in (root / "ground_truth.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        out[r["verification_status"]] = out.get(r["verification_status"], 0) + 1
    return out


def entries(root):
    return gt.read_reviews(root / gt.REVIEWS_NAME)


def cli(root, *argv):
    return review.main([*argv, "--dataset", str(root)])


# ---- looking and exporting change nothing ----
def test_the_shipped_dataset_has_no_review_and_every_label_is_still_author_asserted():
    ds = load_dataset(V2)
    assert not (V2 / gt.REVIEWS_NAME).exists()
    assert {r["verification_status"] for r in ds.ground_truth.values()} == {"author_asserted"} and len(ds.ground_truth) == 211


def test_list_and_export_are_read_only_and_say_who_is_not_reviewed(root, capsys, tmp_path):
    before = tree_hash(root)
    assert cli(root, "list", "--status", "author_asserted") == 0
    assert "211 questions: {'not_reviewed': 211}" in capsys.readouterr().out
    assert cli(root, "export", "--out", str(tmp_path / "sheet.jsonl"), "--split", "test") == 0
    rows = [json.loads(x) for x in (tmp_path / "sheet.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows and all(r["split"] == "test" and r["current_answer"] and r["reviewer_answer"] == "" for r in rows)
    assert cli(root, "export", "--out", str(tmp_path / "blind.jsonl"), "--blind") == 0
    assert all("current_answer" not in json.loads(x) for x in (tmp_path / "blind.jsonl").read_text(encoding="utf-8").splitlines())
    assert tree_hash(root) == before


def test_the_list_tells_reviewed_from_not_reviewed(root, capsys):
    confirm(root)
    assert cli(root, "list", "--reviewed") == 0
    out = capsys.readouterr().out
    assert QID in out and "1 questions: {'reviewed': 1}" in out
    assert cli(root, "list", "--not-reviewed") == 0 and QID not in capsys.readouterr().out


# ---- recording ----
def test_a_review_is_appended_with_who_how_when_and_which_version_and_changes_no_label(root):
    before = tree_hash(root)
    e = confirm(root)
    assert (e["review_id"], e["decision"], e["action"], e["schema"]) == ("r00001", "confirms", "review", 1)
    assert (e["reviewer"], e["reviewer_role"], e["method"], e["evidence"]) == (WHO["reviewer"], WHO["role"], WHO["method"], WHO["evidence"])
    assert e["independent_of_author"] is True and e["recorded_utc"].endswith("Z") and len(e["question_sha256"]) == 64
    assert entries(root) == [e]
    after = tree_hash(root)
    assert {k: v for k, v in after.items() if k != gt.REVIEWS_NAME} == before  # no dataset file changed
    assert load_dataset(root).ground_truth[QID]["verification_status"] == "author_asserted"


def test_a_different_answer_is_a_dispute_and_changes_nothing(root):
    e = review.record_review(root, QID, reviewer_answer="Z", independent_of_author=True, **WHO)
    assert e["decision"] == "disputes" and e["label_at_review"] == answer_of(root)
    assert review.apply_reviews(root) == [] and statuses(root) == {"author_asserted": 211}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"reviewer": "GPT-4"}, "names a model"),
        ({"role": "Claude, an LLM"}, "names a model"),
        ({"evidence": "the majority vote of the models agreed"}, "model output is not evidence"),
        ({"evidence": "  "}, "evidence is missing"),
        ({"reviewer": " "}, "reviewer is missing"),
        ({"reviewed_at": "last tuesday"}, "ISO"),
        ({"independent_of_author": False}, "independent_of_author"),
    ],
)
def test_a_review_that_does_not_qualify_is_refused_and_nothing_is_written(root, change, message):
    args = {"reviewer_answer": answer_of(root), "independent_of_author": True, **WHO, **change}
    with pytest.raises(ValueError, match=message):
        review.record_review(root, QID, **args)
    assert not (root / gt.REVIEWS_NAME).exists()


def test_an_unknown_question_or_method_is_refused(root, capsys):
    with pytest.raises(ValueError, match="no question"):
        review.record_review(root, "nope", reviewer_answer="A", independent_of_author=True, **WHO)
    with pytest.raises(ValueError, match="method"):
        confirm(root, method="majority_vote")
    assert cli(root, "record", "--question-id", QID, "--reviewer", "A", "--role", "r", "--evidence", "e", "--reviewer-answer", "A") == 1
    assert "--method is required" in capsys.readouterr().err


def test_the_cli_records_and_prints_that_no_label_changed(root, capsys):
    argv = [
        "record",
        "--question-id",
        QID,
        "--reviewer",
        WHO["reviewer"],
        "--role",
        WHO["role"],
        "--method",
        WHO["method"],
        "--evidence",
        WHO["evidence"],
        "--reviewer-answer",
        answer_of(root),
        "--independent-of-author",
    ]
    assert cli(root, *argv) == 0
    assert "confirms" in capsys.readouterr().out and len(entries(root)) == 1 and statuses(root) == {"author_asserted": 211}


def test_a_proposed_answer_is_logged_and_never_applied(root):
    e = review.propose_answer(
        root, QID, answer="Z", reviewer="Le B", role="physicist", evidence="textbook p. 3 gives Z", reason="the label looks wrong"
    )
    assert e["action"] == "answer_proposal" and e["proposed_answer"] == "Z" and e["current_answer"] == answer_of(root)
    assert answer_of(root) != "Z" and statuses(root) == {"author_asserted": 211}
    assert review.apply_reviews(root) == []
    with pytest.raises(ValueError, match="model"):
        review.propose_answer(root, QID, answer="Z", reviewer="Le B", role="x", evidence="gemini says Z", reason="r")


def test_the_history_keeps_every_annotation_in_order(root, capsys):
    review.record_review(root, QID, reviewer_answer="Z", independent_of_author=True, **WHO)
    review.propose_answer(root, QID, answer="Z", reviewer="Le B", role="physicist", evidence="book", reason="r")
    confirm(root)
    assert [e["review_id"] for e in entries(root)] == ["r00001", "r00002", "r00003"]
    assert cli(root, "history", "--question-id", QID) == 0 and "3 entries" in capsys.readouterr().out


def test_import_records_filled_rows_and_leaves_blank_rows_as_not_reviewed(root, tmp_path, capsys):
    assert cli(root, "export", "--out", str(tmp_path / "s.jsonl"), "--blind", "--split", "validation") == 0
    rows = [json.loads(x) for x in (tmp_path / "s.jsonl").read_text(encoding="utf-8").splitlines()]
    rows[0]["reviewer_answer"] = answer_of(root, rows[0]["question_id"])
    (tmp_path / "s.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    assert (
        cli(
            root,
            "import",
            str(tmp_path / "s.jsonl"),
            "--reviewer",
            WHO["reviewer"],
            "--role",
            WHO["role"],
            "--method",
            WHO["method"],
            "--evidence",
            WHO["evidence"],
            "--independent-of-author",
        )
        == 0
    )
    assert f"Imported 1 reviews; {len(rows) - 1} rows were left blank" in capsys.readouterr().out
    assert [e["question_id"] for e in entries(root)] == [rows[0]["question_id"]]


def test_import_stops_at_the_first_bad_row_and_names_the_line(root, tmp_path, capsys):
    (tmp_path / "s.jsonl").write_text(json.dumps({"question_id": QID, "reviewer_answer": answer_of(root)}) + "\n", encoding="utf-8")
    assert cli(root, "import", str(tmp_path / "s.jsonl")) == 1  # no reviewer, role, method or evidence anywhere
    assert "line 1" in capsys.readouterr().err and not (root / gt.REVIEWS_NAME).exists()


# ---- promoting ----
def test_apply_promotes_only_the_confirmed_record_and_keeps_the_dataset_consistent(root):
    confirm(root)
    review.record_review(root, "v1_q002", reviewer_answer="Z", independent_of_author=True, **WHO)  # a dispute
    assert review.apply_reviews(root, dry_run=True) == [QID] and statuses(root) == {"author_asserted": 211}
    assert review.apply_reviews(root) == [QID]
    assert statuses(root) == {"author_asserted": 210, "independently_verified": 1}
    ds = load_dataset(root)  # manifest, checksum and split manifest were refreshed together with the record
    rec = ds.ground_truth[QID]
    assert (rec["verification_status"], rec["verification_method"], rec["reviewer"]) == ("independently_verified", WHO["method"], WHO["reviewer"])
    assert rec["reviewed_at"] == entries(root)[0]["reviewed_at"][:10] and rec["correct_answer"] == answer_of(root)
    assert ds.manifest["verification_summary"] == {"author_asserted": 210, "independently_verified": 1}
    assert review.apply_reviews(root) == []  # nothing left to promote


def test_a_promoted_record_is_a_metadata_change_for_the_lock_and_the_test_fingerprint_stays(root):
    before = fingerprint_test_set(load_dataset(root))
    confirm(root)
    review.apply_reviews(root)
    ds = load_dataset(root)
    lock, what = write_lock(root, ds, "")
    assert what == "metadata_changed" and fingerprint_test_set(ds) == before == lock["test_fingerprint"]


def test_the_status_cannot_be_raised_by_editing_the_record_alone(root):
    lines = (root / "ground_truth.jsonl").read_text(encoding="utf-8").splitlines()
    rec = json.loads(lines[0])
    rec.update(
        verification_status="independently_verified", verification_method="independent_human_review", reviewer="Someone", reviewed_at="2026-12-01"
    )
    lines[0] = json.dumps(rec, ensure_ascii=False)
    (root / "ground_truth.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    gt.init_dataset(root)
    with pytest.raises(ValueError, match="no review evidence matches"):
        load_dataset(root, require_split_manifest=False)
    assert gt.main(["check", "--dataset", str(root)]) == 1  # the checker says so too


def test_a_review_for_another_reviewer_method_or_date_does_not_support_the_record(root):
    confirm(root)
    review.apply_reviews(root)
    for field, value in (("reviewer", "Someone Else"), ("verification_method", "official_source_lookup"), ("reviewed_at", "2020-01-01")):
        lines = (root / "ground_truth.jsonl").read_text(encoding="utf-8").splitlines()
        rec = json.loads(lines[0])
        rec[field] = value
        problems = gt.evidence_problems([q for q in review.load_all(root)[0] if q.id == QID], [rec], entries(root), root)
        assert problems and "no review evidence matches" in problems[0], field


def test_a_review_goes_stale_when_the_question_or_answer_changes_and_stops_supporting_the_record(root):
    confirm(root)
    review.apply_reviews(root)
    questions, records, reviews = review.load_all(root)
    q = next(x for x in questions if x.id == QID)
    assert gt.review_state(q, root, reviews) == "reviewed" and gt.evidence_problems([q], [records[QID]], reviews, root) == []
    for changed in (dataclasses.replace(q, correct_answer="Z"), dataclasses.replace(q, question=q.question + " (reworded)")):
        assert gt.review_state(changed, root, reviews) == "stale"
        assert any("no review evidence matches" in p for p in gt.evidence_problems([changed], [records[QID]], reviews, root))
    assert review.apply_reviews(root) == []


def test_a_later_dispute_of_the_same_version_withdraws_the_support(root):
    confirm(root)
    review.apply_reviews(root)
    review.record_review(root, QID, reviewer_answer="Z", independent_of_author=True, **WHO)
    questions, records, reviews = review.load_all(root)
    q = next(x for x in questions if x.id == QID)
    assert gt.review_state(q, root, reviews) == "disputed"
    assert any("disputes it" in p for p in gt.evidence_problems([q], [records[QID]], reviews, root))


def test_an_annotation_about_a_question_that_does_not_exist_is_a_problem(root):
    e = confirm(root)
    append_line(root / gt.REVIEWS_NAME, json.dumps({**e, "review_id": "r00002", "question_id": "ghost"}))
    with pytest.raises(ValueError, match="does not exist"):
        load_dataset(root, require_split_manifest=False)


# ---- the log itself ----
def test_a_damaged_log_stops_the_load_instead_of_being_skipped(root):
    confirm(root)
    with open(root / gt.REVIEWS_NAME, "a", encoding="utf-8") as f:
        f.write('{"review_id": "r00002", "half')
    with pytest.raises(ValueError, match="line 2 is not valid JSON"):
        load_dataset(root, require_split_manifest=False)


def test_a_new_entry_after_a_cut_off_line_does_not_join_it(tmp_path):
    path = tmp_path / "log.jsonl"
    path.write_text('{"a": 1}\n{"half', encoding="utf-8")
    append_line(path, '{"b": 2}')
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines == ['{"a": 1}', '{"half', '{"b": 2}']


def test_the_review_log_is_not_part_of_the_dataset_checksum_so_adding_reviews_invalidates_no_run(root):
    before = load_dataset(root).checksum
    confirm(root)
    assert load_dataset(root).checksum == before
