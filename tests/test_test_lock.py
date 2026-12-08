"""P1.3: the test set is locked, labels never reach fitting, and a strategy that keeps learning while it is scored is rejected."""

import copy
import dataclasses
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from benchmarks import runner, testlock
from benchmarks.cost_tracker import load_pricing
from benchmarks.evaluator import build_strategies, run_benchmark
from benchmarks.loader import load_dataset
from benchmarks.strategies.base import BenchmarkStrategy, make_cached_executor, make_mock_executor
from benchmarks.testlock import TestLeakageError, assert_fit_data_has_no_test, check_lock, fingerprint_test_set, lock_chain_problems, write_lock
from evaluation.evaluator import Verifier, canonical_hash
from tests.test_benchmark_v2 import _ev

REPO = Path(__file__).resolve().parent.parent
V2_DIR = REPO / "benchmarks" / "datasets" / "v2"


@pytest.fixture(scope="module")
def ds():
    return load_dataset(V2_DIR)


@pytest.fixture
def root(tmp_path):
    return Path(shutil.copytree(V2_DIR, tmp_path / "v2"))


def with_test_change(ds, **change):
    """The same dataset with the first test question changed."""
    first = next(q for q in ds.questions if q.split == "test")
    return dataclasses.replace(ds, questions=[dataclasses.replace(q, **change) if q.id == first.id else q for q in ds.questions])


# ---- the fingerprint ----
def test_changing_any_part_of_a_test_question_changes_the_fingerprint(ds):
    base = fingerprint_test_set(ds)
    first = next(q for q in ds.questions if q.split == "test")
    other = "Z" if first.correct_answer != "Z" else "Y"
    assert fingerprint_test_set(with_test_change(ds, correct_answer=other)) != base
    assert fingerprint_test_set(with_test_change(ds, question=first.question + " ?")) != base
    assert fingerprint_test_set(with_test_change(ds, difficulty="hard" if first.difficulty != "hard" else "easy")) != base
    if first.options:
        assert fingerprint_test_set(with_test_change(ds, options={**first.options, "A": first.options["A"] + "!"})) != base


def test_a_test_image_is_part_of_the_fingerprint(root):
    loaded = load_dataset(root)
    base = fingerprint_test_set(loaded)
    img = next(q for q in loaded.image_questions if q.split == "test")
    (root / img.image).write_bytes((root / img.image).read_bytes() + b"x")
    assert fingerprint_test_set(loaded) != base


def test_train_and_validation_changes_do_not_change_the_fingerprint(ds):
    base = fingerprint_test_set(ds)
    tr = next(q for q in ds.questions if q.split == "train")
    changed = dataclasses.replace(ds, questions=[dataclasses.replace(q, correct_answer="Z") if q.id == tr.id else q for q in ds.questions])
    assert fingerprint_test_set(changed) == base


def test_the_committed_v2_test_set_matches_its_lock(ds):
    assert check_lock(V2_DIR, ds) == []
    lock = json.loads((V2_DIR / "test_lock.json").read_text(encoding="utf-8"))
    assert lock["test_fingerprint"] == fingerprint_test_set(ds) and lock["history"][0]["previous_fingerprint"] is None
    assert "does not stop one" in lock["note"]


# ---- check / lock ----
def test_a_dataset_without_a_lock_is_refused_with_the_command_to_make_one(root, ds):
    (root / "test_lock.json").unlink()
    (problem,) = check_lock(root, ds)
    assert "python -m benchmarks.testlock lock" in problem


def test_a_changed_test_answer_does_not_match_the_lock(ds):
    problems = check_lock(V2_DIR, with_test_change(ds, correct_answer="Z"))
    assert any("not the locked ones" in p and "bump the dataset version" in p for p in problems)


def test_a_lock_for_another_dataset_version_is_refused(root, ds):
    lock = json.loads((root / "test_lock.json").read_text(encoding="utf-8"))
    lock["dataset_version"] = "1.9.0"
    lock["history"][-1]["dataset_version"] = "1.9.0"
    (root / "test_lock.json").write_text(json.dumps(lock), encoding="utf-8")
    assert any("dataset version" in p for p in check_lock(root, ds))


def test_relocking_an_unchanged_test_set_adds_nothing(root, ds):
    lock, what = write_lock(root, ds, "again")
    assert what == "unchanged" and len(lock["history"]) == 1


def test_a_changed_test_set_cannot_be_relocked_under_the_same_version(root, ds):
    with pytest.raises(ValueError, match="still '2.0.0'"):
        write_lock(root, with_test_change(ds, correct_answer="Z"), "fix a label", allow_test_change=True)


def test_a_new_version_is_relocked_with_history_and_reason(root, ds):
    changed = dataclasses.replace(with_test_change(ds, correct_answer="Z"), version="2.1.0")
    lock, what = write_lock(root, changed, "corrected a wrong test label after independent review", allow_test_change=True)
    assert what == "test_changed" and len(lock["history"]) == 2
    old, new = lock["history"]
    assert new["previous_fingerprint"] == old["test_fingerprint"] and new["reason"].startswith("corrected") and new["dataset_version"] == "2.1.0"
    assert lock["test_fingerprint"] == new["test_fingerprint"] != old["test_fingerprint"]
    assert lock_chain_problems(lock) == []


def test_a_reason_is_required(root, ds):
    with pytest.raises(ValueError, match="reason"):
        write_lock(root, dataclasses.replace(with_test_change(ds, correct_answer="Z"), version="2.1.0"), "  ", allow_test_change=True)


@pytest.mark.parametrize(
    "tamper,expect",
    [
        (lambda h: h[1].update(previous_fingerprint="0" * 64), "predecessor"),
        (lambda h: h[1].update(reason=""), "no reason"),
        (lambda h: h[1].update(dataset_version=h[0]["dataset_version"]), "without a new dataset version"),
    ],
)
def test_a_tampered_history_is_detected(root, ds, tamper, expect):
    changed = dataclasses.replace(with_test_change(ds, correct_answer="Z"), version="2.1.0")
    lock, _ = write_lock(root, changed, "a reason", allow_test_change=True)
    tamper(lock["history"])
    assert any(expect in p or expect.replace("predecessor", "before it") in p for p in lock_chain_problems(lock)), lock_chain_problems(lock)


def test_cli_lock_check_status(root, capsys):
    assert testlock.main(["check", "--dataset", str(root)]) == 0
    assert testlock.main(["status", "--dataset", str(root)]) == 0
    lock = json.loads((root / "test_lock.json").read_text(encoding="utf-8"))
    lock["test_fingerprint"] = "0" * 64
    lock["history"][-1]["test_fingerprint"] = "0" * 64
    (root / "test_lock.json").write_text(json.dumps(lock), encoding="utf-8")
    assert testlock.main(["check", "--dataset", str(root)]) == 1
    assert "[FAIL]" in capsys.readouterr().out
    (root / "test_lock.json").unlink()
    assert testlock.main(["lock", "--dataset", str(root), "--reason", "initial"]) == 0
    assert testlock.main(["lock", "--dataset", str(root)]) == 0  # nothing changed: nothing to explain
    (root / "test_lock.json").unlink()
    assert testlock.main(["lock", "--dataset", str(root)]) == 1  # a first lock without a reason is refused


def test_the_runner_refuses_to_start_on_a_changed_lock_and_has_no_bypass(root, tmp_path, capsys):
    argv = ["--dataset", str(root), "--strategy", "single", "--mock", "--out-dir", str(tmp_path / "o")]
    assert runner.main(argv) == 0
    lock = json.loads((root / "test_lock.json").read_text(encoding="utf-8"))
    lock["test_fingerprint"] = "0" * 64
    lock["history"][-1]["test_fingerprint"] = "0" * 64
    (root / "test_lock.json").write_text(json.dumps(lock), encoding="utf-8")
    assert runner.main(argv) == 2
    assert "test set lock" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        runner.main([*argv, "--no-test-lock"])


# ---- labels never reach fitting ----
def test_test_questions_are_refused_as_fit_data(ds):
    with pytest.raises(TestLeakageError, match="test question"):
        assert_fit_data_has_no_test([*ds.by_split("train"), ds.by_split("test")[0]], "somewhere")
    assert_fit_data_has_no_test(ds.by_split("train") + ds.by_split("validation"), "fine")


class Learner(BenchmarkStrategy):
    """Fits nothing in prepare() but 'learns' while scoring the split named in `leak_in`."""

    name = "learner"

    def __init__(self, leak_in: str):
        self.leak_in, self.seen = leak_in, 0

    def learned_state(self):
        return {"seen": self.seen}

    def evaluate_question(self, question, executor):
        self.seen += question.split == self.leak_in
        return _ev(question.id, split=question.split, strategy=self.name)


@pytest.mark.parametrize("leak_in", ["validation", "test"])
def test_a_strategy_that_learns_while_being_scored_is_rejected(ds, leak_in):
    with pytest.raises(TestLeakageError, match=f"changed during the {leak_in} pass"):
        run_benchmark(ds, [Learner(leak_in)], lambda *a, **k: "", {}, seed=1, mock=True)


def test_a_frozen_strategy_is_recorded_as_unchanged(ds):
    rep = run_benchmark(ds, [Learner("never")], lambda *a, **k: "", {}, seed=1, mock=True)
    e = rep["metadata"]["frozen_state"]["learner"]
    assert e["unchanged"] is True and len({e["after_prepare"], e["after_validation"], e["after_test"]}) == 1
    assert rep["metadata"]["test_fingerprint"] == fingerprint_test_set(ds)


def test_the_adaptive_and_dynamic_strategies_expose_what_they_fitted(ds):
    ex = make_cached_executor(make_mock_executor(seed=42, questions_by_prompt={q.question: q for q in ds.questions}))
    strategies = build_strategies(["single", "dynamic", "adaptive"], {"groq": "k", "gemini": "k"}, load_pricing(), ds.path, seed=42)
    rep = run_benchmark(ds, strategies, ex, load_pricing(), seed=42, mock=True)
    frozen = rep["metadata"]["frozen_state"]
    assert set(frozen) == {"single", "dynamic", "adaptive"} and all(f["unchanged"] for f in frozen.values())
    by_name = {s.name: s for s in strategies}
    assert by_name["single"].learned_state() == {}
    assert by_name["dynamic"].learned_state()["train_multipliers"] is not None
    state = by_name["adaptive"].learned_state()
    assert state["val_model"]["n_obs"] < state["test_model"]["n_obs"]  # the test model also saw validation, never test
    assert state["test_model"]["n_obs"] == len(ds.by_split("train")) + len(ds.by_split("validation"))


def test_image_benchmark_never_falls_back_to_non_test_images(ds):
    only_train = dataclasses.replace(ds, image_questions=[q for q in ds.image_questions if q.split == "train"])
    ex = make_mock_executor(seed=1, questions_by_prompt={q.question: q for q in ds.questions})
    rep = run_benchmark(only_train, [], ex, {}, seed=1, mock=True, include_image=True)
    assert rep["image_benchmark"] is None


# ---- the independent evaluator ----
@pytest.fixture(scope="module")
def pristine(tmp_path_factory):
    out = tmp_path_factory.mktemp("lock") / "mock"
    assert runner.main(["--dataset", str(V2_DIR), "--strategy", "single,dynamic,adaptive", "--seed", "42", "--mock", "--out-dir", str(out)]) == 0
    return out


@pytest.fixture
def exp(pristine, tmp_path):
    return Path(shutil.copytree(pristine, tmp_path / "exp"))


def failing(exp, dataset=None):
    return [c.name for c in Verifier(exp, dataset).run().checks if c.status == "FAIL"]


def rewrite_results(exp, edit):
    """Change benchmark_results.json and fix every hash, like a forger who knows the manifest format."""
    res = json.loads((exp / "benchmark_results.json").read_text(encoding="utf-8"))
    edit(res)
    (exp / "benchmark_results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    man = json.loads((exp / "experiment_manifest.json").read_text(encoding="utf-8"))
    man["files"] = {n: hashlib.sha256((exp / n).read_bytes()).hexdigest() for n in man["files"]}
    man["predictions_hash"] = canonical_hash(res["evaluations"])
    (exp / "experiment_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")


def test_an_untouched_experiment_passes_the_lock_checks(exp):
    result = Verifier(exp).run()
    names = {c.name: c.status for c in result.checks}
    assert result.verdict == "PASSED"
    for n in (
        "the experiment ran on this test set",
        "the test set is the locked one",
        "test lock history is coherent",
        "the experiment manifest records this lock",
        "fitted state unchanged by validation and test scoring",
        "image benchmark used test images only",
    ):
        assert names[n] == "PASS", n
    assert result.recomputed["test_fingerprint"] == json.loads((exp / "experiment_manifest.json").read_text())["test_lock"]["test_fingerprint"]
    man = json.loads((exp / "experiment_manifest.json").read_text(encoding="utf-8"))["test_lock"]
    assert man["matches_lock"] is True and man["fitted_state_unchanged_by_scoring"] is True and "does not prevent one" in man["note"]


def test_a_changed_lock_file_is_caught(exp, tmp_path):
    root = Path(shutil.copytree(V2_DIR, tmp_path / "ds"))
    lock = json.loads((root / "test_lock.json").read_text(encoding="utf-8"))
    lock["test_fingerprint"] = lock["history"][-1]["test_fingerprint"] = "0" * 64
    (root / "test_lock.json").write_text(json.dumps(lock), encoding="utf-8")
    bad = failing(exp, root)
    assert "the test set is the locked one" in bad and "the experiment manifest records this lock" in bad


def test_a_missing_lock_file_is_caught(exp, tmp_path):
    root = Path(shutil.copytree(V2_DIR, tmp_path / "ds"))
    (root / "test_lock.json").unlink()
    assert "test set locked" in failing(exp, root)


def test_a_history_entry_without_a_reason_is_caught(exp, tmp_path):
    root = Path(shutil.copytree(V2_DIR, tmp_path / "ds"))
    lock = json.loads((root / "test_lock.json").read_text(encoding="utf-8"))
    lock["history"][0]["reason"] = " "
    (root / "test_lock.json").write_text(json.dumps(lock), encoding="utf-8")
    assert "test lock history is coherent" in failing(exp, root)


def test_a_test_fingerprint_forged_in_the_results_is_caught(exp):
    rewrite_results(exp, lambda r: r["metadata"].update(test_fingerprint="0" * 64))
    assert "the experiment ran on this test set" in failing(exp)


@pytest.mark.parametrize("how", ["changed", "missing"])
def test_a_fitted_state_that_changed_or_is_missing_is_caught(exp, how):
    def edit(res):
        e = res["metadata"]["frozen_state"]["adaptive"]
        if how == "changed":
            e["after_test"] = hashlib.sha256(b"other").hexdigest()  # `unchanged` stays True: the evaluator compares the hashes itself
        else:
            del res["metadata"]["frozen_state"]["adaptive"]

    rewrite_results(exp, edit)
    assert "fitted state unchanged by validation and test scoring" in failing(exp)


def test_an_image_benchmark_that_scored_a_train_image_is_caught(exp):
    ds = load_dataset(V2_DIR)
    train_img = next(q.id for q in ds.image_questions if q.split == "train")
    rewrite_results(exp, lambda r: r.update(image_benchmark={"summary": {}, "rows": [{"question_id": train_img}]}))
    assert "image benchmark used test images only" in failing(exp)


def test_an_experiment_from_an_older_test_set_is_named_as_such(exp, tmp_path):
    root = Path(shutil.copytree(V2_DIR, tmp_path / "ds"))
    lock = copy.deepcopy(json.loads((root / "test_lock.json").read_text(encoding="utf-8")))
    old = lock["history"][0]
    new = {**old, "dataset_version": "2.1.0", "test_fingerprint": "1" * 64, "previous_fingerprint": old["test_fingerprint"], "reason": "relabelled"}
    lock["history"].append(new)
    lock.update(dataset_version="2.1.0", test_fingerprint=new["test_fingerprint"])
    (root / "test_lock.json").write_text(json.dumps(lock), encoding="utf-8")
    detail = next(c.detail for c in Verifier(exp, root).run().checks if c.name == "the test set is the locked one")
    assert "earlier dataset version" in detail
