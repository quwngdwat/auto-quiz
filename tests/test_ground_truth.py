"""Ground truth: every label says where it came from and how it was checked. Nothing a model said, or models agreeing, can make a label."""

import json
import re
import shutil
from pathlib import Path

import pytest

from benchmarks import ground_truth as gt
from benchmarks import runner
from benchmarks.loader import load_dataset
from benchmarks.schemas.question import Question
from benchmarks.splits import write_split_manifest
from benchmarks.testlock import write_lock
from evaluation.evaluator import Verifier

REPO = Path(__file__).resolve().parent.parent
V2 = REPO / "benchmarks" / "datasets" / "v2"


@pytest.fixture
def root(tmp_path):
    return Path(shutil.copytree(V2, tmp_path / "v2"))


def rewrite(path, edit):
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    path.write_text("".join(json.dumps(edit(r), ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")


def rec(**kw):
    base = {
        "question_id": "q",
        "question": "Q?",
        "correct_answer": "A",
        "domain": "mathematics",
        "language": "en",
        "question_type": "multiple_choice",
        "source": "curated_verified",
        "source_detail": "d",
        "verification_method": "author_assertion",
        "verification_status": "author_asserted",
        "reviewer": None,
        "reviewed_at": None,
        "notes": "",
    }
    return {**base, **kw}


def question(**meta):
    return Question(
        id="q",
        category="mathematics",
        difficulty="easy",
        question_type="multiple_choice",
        question="Q?",
        options={"A": "1", "B": "2"},
        correct_answer="A",
        split="train",
        metadata={"language": "en", "source": "curated_verified", "verified": True, **meta},
    )


def test_every_scored_question_has_one_record_and_none_claims_more_than_is_known():
    ds = load_dataset(V2)
    scored = ds.questions + ds.image_questions
    assert len(scored) == 211 and set(ds.ground_truth) == {q.id for q in scored} and not ds.unverified
    assert {tuple(r) for r in ds.ground_truth.values()} == {gt.FIELDS}
    assert {r["verification_status"] for r in ds.ground_truth.values()} == {"author_asserted"}  # nobody independently reviewed any row
    assert all(r["reviewer"] is None and r["verification_method"] == "author_assertion" for r in ds.ground_truth.values())


def test_a_row_with_no_known_source_starts_unverified_not_trusted():
    r = gt.initial_record(Question(**{**question().to_dict(), "metadata": {"verified": True}}))
    assert (r["verification_status"], r["verification_method"], r["source"]) == ("unverified", "none", "unknown")
    assert gt.initial_record(question())["verification_status"] == "author_asserted"


@pytest.mark.parametrize("method", ["majority_vote", "llm_consensus", "model_generated", "ensemble_agreement", "gpt-oss answer", "groq/gemini agree"])
def test_a_label_can_not_come_from_models_or_their_agreement(method):
    problems = gt.record_problems(rec(verification_method=method))
    assert problems and "model output" in problems[0]


@pytest.mark.parametrize(
    ("record", "needle"),
    [
        (rec(verification_status="independently_verified"), "does not rest|cannot rest"),
        (rec(verification_status="independently_verified", verification_method="independent_human_review"), "needs a reviewer"),
        (
            rec(verification_status="independently_verified", verification_method="independent_human_review", reviewer="r1", reviewed_at="soon"),
            "needs a reviewer",
        ),
        (rec(reviewer="someone"), "reviewer"),
        (rec(verification_status="unverified", verification_method="none", reviewer="x"), "reviewer"),
        (rec(verification_status="verified"), "not one of"),
        (rec(verification_status="programmatically_verified", verification_method="programmatic_check"), "reviewed_at"),
        (rec(extra="x"), "fields must be exactly"),
    ],
)
def test_record_rules(record, needle):
    assert any(re.search(needle, p) for p in gt.record_problems(record))


def test_a_reviewed_record_is_accepted():
    ok = rec(
        verification_status="independently_verified", verification_method="independent_human_review", reviewer="reviewer-1", reviewed_at="2026-12-01"
    )
    assert gt.record_problems(ok) == []
    prog = rec(verification_status="programmatically_verified", verification_method="programmatic_check", reviewed_at="2026-12-01")
    assert gt.record_problems(prog) == []


def test_the_file_must_agree_with_the_questions():
    q = question()
    assert gt.check_ground_truth([q], [rec()]) == []
    assert "no ground truth record" in gt.check_ground_truth([q], [])[0]
    assert any("differs from the question file" in p for p in gt.check_ground_truth([q], [rec(correct_answer="B")]))
    assert any("differs from the question file" in p for p in gt.check_ground_truth([q], [rec(question="Another?")]))
    assert any("does not exist" in p for p in gt.check_ground_truth([q], [rec(), rec(question_id="ghost")]))
    assert any("duplicate" in p for p in gt.check_ground_truth([q], [rec(), rec()]))
    flag_lie = gt.check_ground_truth([question(verified=True)], [rec(verification_status="unverified", verification_method="none")])
    assert any("says verified but its record says unverified" in p for p in flag_lie)
    assert any("not marked verified" in p for p in gt.check_ground_truth([question(verified=False)], [rec()]))


def test_a_dataset_without_ground_truth_is_refused_with_the_fix(root):
    (root / gt.GT_NAME).unlink()
    with pytest.raises(ValueError, match="python -m benchmarks.ground_truth init"):
        load_dataset(root)


def test_changing_an_answer_in_the_questions_but_not_in_the_record_is_refused(root):
    first = json.loads((root / "questions.jsonl").read_text(encoding="utf-8").splitlines()[0])
    other = next(k for k in first["options"] if k != first["correct_answer"])
    rewrite(root / "questions.jsonl", lambda r: {**r, "correct_answer": other} if r["id"] == first["id"] else r)
    with pytest.raises(ValueError, match="not consistent"):
        load_dataset(root)


def test_editing_the_ground_truth_file_breaks_the_dataset_hash(root):
    rewrite(root / gt.GT_NAME, lambda r: {**r, "notes": "edited"} if r["question_id"] == "v1_q001" else r)
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_dataset(root)


def test_unverified_rows_are_kept_out_of_splits_prompts_and_scores(root, tmp_path):
    victim = next(q for q in load_dataset(root).by_split("test"))
    rewrite(root / "questions.jsonl", lambda r: {**r, "metadata": {**r["metadata"], "verified": False}} if r["id"] == victim.id else r)
    rewrite(
        root / gt.GT_NAME, lambda r: {**r, "verification_status": "unverified", "verification_method": "none"} if r["question_id"] == victim.id else r
    )
    gt.init_dataset(root)  # keeps the records, refreshes the manifest hash
    write_split_manifest(root)  # the victim leaves its split, so the split manifest changes ...
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    (root / "manifest.json").write_text(json.dumps({**manifest, "version": "2.0.1"}), encoding="utf-8")
    write_lock(
        root, load_dataset(root), "one test label could not be verified", allow_test_change=True
    )  # ... and so does the locked test set: a new dataset version
    ds = load_dataset(root)
    assert [q.id for q in ds.unverified] == [victim.id]
    assert victim.id not in {q.id for q in ds.questions} and len(ds.by_split("test")) == 34

    out = tmp_path / "out"
    assert runner.main(["--dataset", str(root), "--strategy", "single", "--mock", "--seed", "42", "--out-dir", str(out)]) == 0
    results = json.loads((out / "benchmark_results.json").read_text(encoding="utf-8"))
    assert victim.id not in {e["question_id"] for e in results["evaluations"]["single"]} and results["metadata"]["unverified_excluded"] == 1
    assert results["metadata"]["verification_breakdown"] == {"author_asserted": 210}
    verdict = Verifier(out, root).run()
    assert verdict.verdict == "PASSED", [c for c in verdict.checks if c.status in ("FAIL", "WARN")]


def test_init_never_undoes_a_review(root):
    from benchmarks import review

    answer = next(json.loads(x) for x in (root / gt.GT_NAME).read_text(encoding="utf-8").splitlines() if '"v1_q001"' in x)["correct_answer"]
    review.record_review(
        root,
        "v1_q001",
        reviewer="r-1",
        role="teacher, not the author",
        method="independent_human_review",
        evidence="checked against the textbook",
        reviewer_answer=answer,
        independent_of_author=True,
    )
    assert review.apply_reviews(root) == ["v1_q001"]
    gt.init_dataset(root)
    gt.init_dataset(root)
    write_split_manifest(root)  # the ground truth file is part of the dataset hash the split manifest was written for
    assert load_dataset(root).ground_truth["v1_q001"]["reviewer"] == "r-1"
    assert json.loads((root / "manifest.json").read_text(encoding="utf-8"))["verification_summary"] == {
        "author_asserted": 210,
        "independently_verified": 1,
    }


def test_cli_check_and_summary(root, capsys):
    assert gt.main(["check", "--dataset", str(root)]) == 0
    assert "no question is independently verified" in capsys.readouterr().out
    rewrite(root / gt.GT_NAME, lambda r: {**r, "verification_method": "majority_vote"} if r["question_id"] == "v1_q001" else r)
    assert gt.main(["check", "--dataset", str(root)]) == 1


def test_evaluator_rejects_a_model_derived_label_even_when_every_hash_is_refreshed(root, tmp_path):
    out = tmp_path / "out"
    assert runner.main(["--dataset", str(V2), "--strategy", "single", "--mock", "--seed", "42", "--out-dir", str(out)]) == 0
    rewrite(root / gt.GT_NAME, lambda r: {**r, "verification_method": "majority_vote"} if r["question_id"] == "v1_q001" else r)
    names = [c.name for c in Verifier(out, root).run().checks if c.status == "FAIL"]
    assert "ground truth records match the questions and use only allowed methods" in names and "dataset hash recomputed from the files" in names


def test_dataset_card_numbers_match_the_dataset():
    """A card that drifts from the data is worse than none: the figures it quotes are checked against the files."""
    from collections import Counter

    ds = load_dataset(V2)
    card = (REPO / "docs" / "DATASET_CARD.md").read_text(encoding="utf-8")
    split = {s: len(ds.by_split(s)) for s in ("train", "validation", "test")}
    img = Counter(q.split for q in ds.image_questions)
    langs = Counter(q.metadata["language"] for q in ds.questions)
    status = Counter(r["verification_status"] for r in ds.ground_truth.values())
    for needle in (
        f"{len(ds.questions)} | {len(ds.image_questions)} | {len(ds.questions) + len(ds.image_questions)}",
        f"{split['train']} / {split['validation']} / {split['test']} | {img['train']} / {img['validation']} / {img['test']}",
        f"English {langs['en']}, Vietnamese {langs['vi']}",
        f"`author_asserted`: {status['author_asserted']}. `independently_verified`: {status['independently_verified']}.",
    ):
        assert needle in card, needle
    assert sum(1 for q in ds.by_split("test") if q.metadata["language"] != "en") == 0  # the card says the test split is English only
