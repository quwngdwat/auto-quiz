"""Benchmark data integrity: leakage, provenance, image hashes and the new per-language / per-type breakdowns."""

import json
import shutil
from pathlib import Path

import pytest

from benchmarks import leakage, runner
from benchmarks.dataset import provenance_level
from benchmarks.loader import load_dataset
from benchmarks.schemas.question import Question

V2 = Path("benchmarks/datasets/v2")


def q(qid, text, split, options=None, image=None, **meta):
    return Question(
        id=qid,
        category="mathematics",
        difficulty="easy",
        question_type="multiple_choice",
        question=text,
        correct_answer="A",
        split=split,
        options=options or {"A": "1", "B": "2"},
        image=image,
        metadata={"verified": True, **meta},
    )


def test_shipped_dataset_has_no_cross_split_leakage():
    ds = load_dataset(V2)
    report = leakage.leakage_report(ds.questions + ds.image_questions, V2)
    assert report["cross_split_count"] == 0 and report["questions"] == 211
    assert leakage.main([str(V2)]) == 0


def test_near_duplicates_across_splits_are_found_but_different_numbers_are_not():
    a = q("a", "Which of the following is the capital city of Japan, the country in East Asia?", "train")
    b = q("b", "Which of the following is the capital city of Japan, the country in East Asia ?", "test")
    c = q("c", "What is 17 × 6?", "train")
    d = q("d", "What is 17 × 8?", "test")
    report = leakage.leakage_report([a, b, c, d])
    pairs = {(p["a"], p["b"]) for p in report["near_duplicate_pairs"]}
    assert pairs == {("a", "b")} and report["cross_split_count"] == 1


def test_identical_image_files_in_different_splits_are_found(tmp_path):
    (tmp_path / "x.png").write_bytes(b"same-bytes")
    (tmp_path / "y.png").write_bytes(b"same-bytes")
    report = leakage.leakage_report(
        [q("a", "First question about picture one", "train", image="x.png"), q("b", "Second, unrelated, question text here", "test", image="y.png")],
        tmp_path,
    )
    assert report["cross_split_count"] == 1 and report["duplicate_images"][0]["ids"] == ["a", "b"]


@pytest.mark.parametrize(
    ("source", "level"),
    [
        ("synthetic_rendered_pillow", "automatically_generated"),
        ("curated_verified", "author_curated"),
        ("migrated_v1", "author_curated"),
        ("somewhere", "unverified"),
        (None, "unverified"),
    ],
)
def test_provenance_ignores_the_verified_flag(source, level):
    assert provenance_level(q("a", "Some question text here", "train", source=source)) == level  # verified=True in all of them


def test_replacing_an_image_breaks_the_manifest_check(tmp_path):
    root = tmp_path / "v2"
    shutil.copytree(V2, root)
    assert load_dataset(root).manifest["images_sha256"]
    victim = next((root / "images").glob("*.png"))
    victim.write_bytes(victim.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="Image checksum mismatch"):
        load_dataset(root)


def test_mock_run_reports_language_and_type_breakdowns_and_provenance(tmp_path):
    out = tmp_path / "out"
    assert runner.main(["--dataset", str(V2), "--strategy", "single", "--mock", "--seed", "42", "--out-dir", str(out)]) == 0
    result = json.loads((out / "benchmark_results.json").read_text(encoding="utf-8"))
    summary = next(iter(result["strategies"].values())) if "strategies" in result else next(iter(result["summaries"].values()))
    assert set(summary["by_question_type"]) == {"multiple_choice", "open"} and "en" in summary["by_language"]
    meta = json.loads((out / "benchmark_metadata.json").read_text(encoding="utf-8"))
    assert meta["dataset_provenance"] == {"author_curated": 181, "automatically_generated": 30}
    assert meta["execution_mode"] == "mock"


def test_perf_profile_runs_offline_and_labels_itself_simulated(capsys):
    from benchmarks import perf_profile

    assert perf_profile.main(["--runs", "1", "--latency-ms", "1"]) == 0
    out = capsys.readouterr().out
    assert "SIMULATED" in out and "warm exact cache" in out and "100%" in out
