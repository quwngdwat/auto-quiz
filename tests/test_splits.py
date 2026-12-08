"""Split manifest: ids and a hash per split, recorded apart from the question files, plus the checks that make a split trustworthy."""

import json
import shutil
from pathlib import Path

import pytest

from benchmarks import ground_truth as gt
from benchmarks import runner, splits
from benchmarks.dataset import stratified_split
from benchmarks.loader import load_dataset
from benchmarks.schemas.question import Question
from evaluation.evaluator import Verifier

REPO = Path(__file__).resolve().parent.parent
V2 = REPO / "benchmarks" / "datasets" / "v2"


@pytest.fixture
def root(tmp_path):
    return Path(shutil.copytree(V2, tmp_path / "v2"))


def edit_questions(root, edit):
    path = root / "questions.jsonl"
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = [edit(r) for r in rows]
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    ds_manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    from benchmarks.dataset import dataset_sha256

    ds_manifest["sha256"] = dataset_sha256([path, root / gt.GT_NAME, root / "image_questions.jsonl"])  # the dataset hash is fixed on purpose
    (root / "manifest.json").write_text(json.dumps(ds_manifest, indent=2), encoding="utf-8")


def retext(root, qid, text, options=None):
    """Change a question's text in the question file AND its ground truth record, so only the split check can object."""
    path = root / gt.GT_NAME
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    path.write_text(
        "".join(json.dumps({**r, "question": text} if r["question_id"] == qid else r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    edit_questions(root, lambda r: {**r, "question": text, **({"options": options} if options else {})} if r["id"] == qid else r)


def first_of(root, split, nth=0):
    return [q for q in load_dataset(root, require_split_manifest=False).by_split(split)][nth]


def test_committed_dataset_has_clean_recorded_splits():
    problems, report = splits.check_splits(V2)
    assert problems == [] and report["scored"] == 211
    recorded = json.loads((V2 / splits.SPLIT_MANIFEST).read_text(encoding="utf-8"))
    ds = load_dataset(V2)
    assert {s: recorded["splits"][s]["ids"] for s in ("train", "validation", "test")} == {
        s: sorted(q.id for q in ds.by_split(s)) for s in ("train", "validation", "test")
    }
    assert recorded["splits"]["test"]["sha256"] == splits.ids_hash(recorded["splits"]["test"]["ids"]) and recorded["dataset_sha256"] == ds.checksum


def test_ids_hash_ignores_order_and_notices_any_change():
    assert splits.ids_hash(["b", "a"]) == splits.ids_hash(["a", "b"])
    assert splits.ids_hash(["a", "b"]) != splits.ids_hash(["a", "c"]) != splits.ids_hash(["a"])


def test_a_split_changed_in_the_question_file_but_not_in_the_manifest_is_refused(root):
    victim = first_of(root, "test")
    edit_questions(root, lambda r: {**r, "split": "train"} if r["id"] == victim.id else r)
    with pytest.raises(ValueError, match="Split manifest does not match"):
        load_dataset(root)
    problems, _ = splits.check_splits(root)
    assert any("test" in p and victim.id in p for p in problems)


def test_a_dataset_without_a_split_manifest_is_refused_with_the_fix(root):
    (root / splits.SPLIT_MANIFEST).unlink()
    with pytest.raises(ValueError, match="python -m benchmarks.splits write"):
        load_dataset(root)


def test_exact_duplicate_across_splits_is_refused_when_the_dataset_loads(root):
    test_q, train_q = first_of(root, "test"), first_of(root, "train")
    retext(root, train_q.id, test_q.question)
    with pytest.raises(ValueError, match="duplicate or near-duplicate question"):
        splits.check_splits(root)
    with pytest.raises(ValueError, match="duplicate or near-duplicate question"):
        load_dataset(root)


def test_near_duplicate_across_splits_is_reported(root):
    train_q = first_of(root, "train")
    test_q = max(
        load_dataset(root, require_split_manifest=False).by_split("test"), key=lambda q: len(q.question) + sum(map(len, (q.options or {}).values()))
    )
    retext(root, train_q.id, test_q.question + " ok", test_q.options)  # one extra word: not equal after normalising, still the same question
    splits.write_split_manifest(root)
    assert any("near-duplicate across splits" in p for p in splits.check_splits(root)[0])


def test_a_group_spread_over_two_splits_is_reported(root):
    a, b = first_of(root, "train"), first_of(root, "test")
    edit_questions(root, lambda r: {**r, "metadata": {**r["metadata"], "group": "passage-1"}} if r["id"] in (a.id, b.id) else r)
    splits.write_split_manifest(root)
    assert any("group 'passage-1' is spread over" in p for p in splits.check_splits(root)[0])


def test_split_without_groups_is_the_plain_one_and_stays_what_was_committed():
    ds = load_dataset(V2)
    blank = [Question(**{**q.to_dict(), "split": "train"}) for q in ds.questions]
    assert [q.split for q in stratified_split(blank, seed=42)] == [q.split for q in ds.questions]


@pytest.mark.parametrize("seed", [1, 7, 42, 99])
def test_split_keeps_every_group_in_one_split(seed):
    ds = load_dataset(V2)
    grouped = [Question(**{**q.to_dict(), "split": "train", "metadata": {**q.metadata, "group": f"g{i // 3}"}}) for i, q in enumerate(ds.questions)]
    out = stratified_split(grouped, seed=seed)
    where: dict[str, set[str]] = {}
    for q in out:
        where.setdefault(q.metadata["group"], set()).add(q.split)
    assert all(len(v) == 1 for v in where.values()) and {q.split for q in out} == {"train", "validation", "test"}


def test_cli_write_is_repeatable_and_check_exit_codes(root, capsys):
    assert splits.main(["write", "--dataset", str(root)]) == 0
    first = (root / splits.SPLIT_MANIFEST).read_bytes()
    assert splits.main(["write", "--dataset", str(root)]) == 0 and (root / splits.SPLIT_MANIFEST).read_bytes() == first
    assert splits.main(["check", "--dataset", str(root)]) == 0 and "Splits OK" in capsys.readouterr().out
    data = json.loads(first)
    data["splits"]["test"]["ids"] = data["splits"]["test"]["ids"][1:]
    (root / splits.SPLIT_MANIFEST).write_text(json.dumps(data), encoding="utf-8")
    assert splits.main(["check", "--dataset", str(root)]) == 1


def test_evaluator_recomputes_the_splits_and_what_the_run_recorded(root, tmp_path):
    out = tmp_path / "out"
    assert runner.main(["--dataset", str(V2), "--strategy", "single", "--mock", "--seed", "42", "--out-dir", str(out)]) == 0
    assert not [c for c in Verifier(out).run().checks if c.status == "FAIL"]

    data = json.loads((root / splits.SPLIT_MANIFEST).read_text(encoding="utf-8"))
    data["splits"]["test"]["ids"] = data["splits"]["test"]["ids"][1:]
    (root / splits.SPLIT_MANIFEST).write_text(json.dumps(data), encoding="utf-8")
    assert "split manifest equals the splits in the question files" in [c.name for c in Verifier(out, root).run().checks if c.status == "FAIL"]

    man = json.loads((out / "experiment_manifest.json").read_text(encoding="utf-8"))
    man["dataset"]["split_hashes"]["splits:test"] = "0" * 64
    (out / "experiment_manifest.json").write_text(json.dumps(man), encoding="utf-8")
    assert "the experiment ran on the recorded splits" in [c.name for c in Verifier(out).run().checks if c.status == "FAIL"]
