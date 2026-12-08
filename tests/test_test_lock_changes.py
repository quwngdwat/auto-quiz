"""P0.4: a lock follows the dataset without pretending the test set changed, and a changed test set is never recorded by accident."""

import copy
import dataclasses
import json
import os
import shutil
from pathlib import Path

import pytest

from autoquiz.core.atomic import atomic_write_text
from benchmarks import testlock
from benchmarks.loader import load_dataset
from benchmarks.testlock import LockError, check_lock, classify_change, fingerprint_test_set, lock_chain_problems, migrate_lock, write_lock

V2_DIR = Path(__file__).resolve().parent.parent / "benchmarks" / "datasets" / "v2"


@pytest.fixture(scope="module")
def ds():
    return load_dataset(V2_DIR)


@pytest.fixture
def root(tmp_path):
    return Path(shutil.copytree(V2_DIR, tmp_path / "v2"))


def lock_file(root):
    return root / "test_lock.json"


def history(root):
    return json.loads(lock_file(root).read_text(encoding="utf-8"))["history"]


def edit(ds, split, **change):
    first = next(q for q in ds.questions if q.split == split)
    return dataclasses.replace(ds, questions=[dataclasses.replace(q, **change) if q.id == first.id else q for q in ds.questions])


def other_answer(ds, split):
    return "Z" if next(q for q in ds.questions if q.split == split).correct_answer != "Z" else "Y"


def bump(ds, version="2.0.1"):
    return dataclasses.replace(ds, version=version)


def without_test_question(ds):
    gone = next(q for q in ds.questions if q.split == "test").id
    return dataclasses.replace(ds, questions=[q for q in ds.questions if q.id != gone])


def with_extra_test_question(ds):
    first = next(q for q in ds.questions if q.split == "test")
    return dataclasses.replace(ds, questions=[*ds.questions, dataclasses.replace(first, id="v2_extra_test_question")])


def with_note(ds):
    truth = copy.deepcopy(ds.ground_truth)
    truth[next(iter(truth))]["notes"] = "re-read on a later date"
    return dataclasses.replace(ds, ground_truth=truth)


def legacy(root):
    """The lock as version 1 wrote it: no kinds, no parts."""
    lock = json.loads(lock_file(root).read_text(encoding="utf-8"))
    for key in ("parts", "migration"):
        lock.pop(key, None)
    lock["lock_version"] = 1
    for e in lock["history"]:
        for key in ("kind", "previous_dataset_version"):
            e.pop(key, None)
    lock_file(root).write_text(json.dumps(lock, indent=2), encoding="utf-8")
    return lock


# ---- a change that is not the test set ----
def test_a_version_bump_with_the_test_set_unchanged_updates_the_lock_and_keeps_the_fingerprint(root, ds):
    before = json.loads(lock_file(root).read_text(encoding="utf-8"))
    assert check_lock(root, bump(ds))  # the lock is behind the dataset: reported, not accepted silently
    lock, what = write_lock(root, bump(ds), "")
    assert what == "version_only" and lock["dataset_version"] == "2.0.1"
    assert lock["test_fingerprint"] == before["test_fingerprint"] == fingerprint_test_set(ds)
    first, second = lock["history"]
    assert first == before["history"][0]  # the old entry is exactly what it was
    assert (second["kind"], second["dataset_version"], second["previous_dataset_version"]) == ("version_only", "2.0.1", "2.0.0")
    assert (
        second["test_fingerprint"] == second["previous_fingerprint"]
        and second["locked_utc"].endswith("Z")
        and "test set unchanged" in second["reason"]
    )
    assert check_lock(root, bump(ds)) == [] and lock_chain_problems(lock) == []


def test_a_version_bump_with_train_changed_is_recorded_as_such_and_the_test_fingerprint_stays(root, ds):
    changed = bump(edit(ds, "train", correct_answer=other_answer(ds, "train")))
    assert classify_change(json.loads(lock_file(root).read_text(encoding="utf-8")), changed)[0] == "train_validation_changed"
    lock, what = write_lock(root, changed, "train label corrected")
    assert what == "train_validation_changed" and lock["history"][-1]["changed_parts"] == ["train"]
    assert lock["test_fingerprint"] == fingerprint_test_set(ds) and lock["history"][-1]["reason"] == "train label corrected"
    assert check_lock(root, changed) == []


def test_a_version_bump_with_validation_changed_is_recorded_as_such(root, ds):
    changed = bump(edit(ds, "validation", correct_answer=other_answer(ds, "validation")))
    lock, what = write_lock(root, changed, "")
    assert what == "train_validation_changed" and lock["history"][-1]["changed_parts"] == ["validation"]
    assert lock["test_fingerprint"] == fingerprint_test_set(ds)


def test_a_metadata_change_keeps_the_history_and_says_it_is_metadata(root, ds):
    lock, what = write_lock(root, with_note(ds), "")
    assert what == "metadata_changed" and len(lock["history"]) == 2 and lock["history"][-1]["kind"] == "metadata_changed"
    assert lock["history"][-1]["changed_parts"] == ["metadata"] and lock["dataset_version"] == "2.0.0"
    again, what = write_lock(root, with_note(ds), "")
    assert what == "unchanged" and len(again["history"]) == 2


def test_nothing_changed_writes_nothing(root, ds):
    before = lock_file(root).read_bytes()
    assert write_lock(root, ds, "")[1] == "unchanged" and lock_file(root).read_bytes() == before


# ---- a change to the test set ----
@pytest.mark.parametrize(
    "change",
    [
        lambda d: edit(d, "test", correct_answer=other_answer(d, "test")),  # answer changed
        without_test_question,
        with_extra_test_question,
    ],
    ids=["test answer changed", "test question removed", "test question added"],
)
def test_a_changed_test_set_is_never_recorded_by_itself_and_the_file_is_not_touched(root, ds, change):
    changed, before = bump(change(ds)), lock_file(root).read_bytes()
    assert classify_change(json.loads(before), changed)[0] == "test_changed"
    assert any("not the locked ones" in p for p in check_lock(root, changed))
    with pytest.raises(LockError, match="--allow-test-change"):
        write_lock(root, changed, "a reason")
    assert lock_file(root).read_bytes() == before


def test_a_deliberate_relock_keeps_before_and_after_and_the_whole_history(root, ds):
    changed = bump(edit(ds, "test", correct_answer=other_answer(ds, "test")), "2.1.0")
    lock, what = write_lock(root, changed, "label fixed after independent review", allow_test_change=True)
    old, new = lock["history"]
    assert what == "test_changed" and new["kind"] == "test_changed" and new["reason"].startswith("label fixed")
    assert (new["before_fingerprint"], new["after_fingerprint"]) == (old["test_fingerprint"], fingerprint_test_set(changed))
    assert new["previous_dataset_version"] == "2.0.0" and new["locked_utc"].endswith("Z") and lock_chain_problems(lock) == []
    assert check_lock(root, changed) == []


def test_a_deliberate_relock_still_needs_a_new_version_and_a_reason(root, ds):
    changed = edit(ds, "test", correct_answer=other_answer(ds, "test"))
    before = lock_file(root).read_bytes()
    with pytest.raises(ValueError, match="still '2.0.0'"):
        write_lock(root, changed, "x", allow_test_change=True)
    with pytest.raises(ValueError, match="reason"):
        write_lock(root, bump(changed), " ", allow_test_change=True)
    assert lock_file(root).read_bytes() == before


def test_a_test_change_that_is_recorded_after_a_version_only_update_still_needs_another_new_version(root, ds):
    write_lock(root, bump(ds), "")  # the lock is now at 2.0.1
    changed = edit(bump(ds), "test", correct_answer=other_answer(ds, "test"))
    with pytest.raises(ValueError, match="still '2.0.1'"):
        write_lock(root, changed, "x", allow_test_change=True)


# ---- a lock that is missing, broken or old ----
def test_a_missing_lock_is_reported_and_only_created_with_a_reason(root, ds):
    lock_file(root).unlink()
    assert "python -m benchmarks.testlock lock" in check_lock(root, ds)[0]
    with pytest.raises(ValueError, match="reason"):
        write_lock(root, ds, "")
    assert not lock_file(root).exists()
    lock, what = write_lock(root, ds, "initial lock")
    assert what == "locked" and lock["lock_version"] == 2 and lock["history"][0]["kind"] == "locked" and check_lock(root, ds) == []


@pytest.mark.parametrize("content", ["{not json", "", '{"history": [', "[]", '{"history": "x"}', "null"])
def test_a_corrupt_lock_is_reported_and_never_replaced(root, ds, content):
    lock_file(root).write_text(content, encoding="utf-8")
    (problem,) = check_lock(root, ds)
    assert "test_lock.json" in problem and "not overwritten" in problem
    with pytest.raises(LockError):
        write_lock(root, ds, "fresh start")
    assert lock_file(root).read_text(encoding="utf-8") == content  # whatever was there is still there


def test_a_lock_that_cannot_be_read_is_reported(root, ds, monkeypatch):
    real = Path.read_text

    def deny(self, *a, **k):
        if self.name == "test_lock.json":
            raise PermissionError("denied")
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "read_text", deny)
    assert "cannot be read" in check_lock(root, ds)[0]


def test_a_version_1_lock_is_still_accepted_and_migrated_without_touching_its_history(root, ds):
    old = legacy(root)
    assert check_lock(root, ds) == []  # backward compatible
    lock, what = write_lock(root, ds, "")
    assert (
        what == "migrated"
        and lock["lock_version"] == 2
        and lock["history"] == old["history"]
        and set(lock["parts"]) == set(testlock.dataset_parts(ds))
    )
    assert lock["migration"]["from"] == 1 and "start from the dataset as it was then" in lock["migration"]["note"]
    assert write_lock(root, ds, "")[1] == "unchanged"


def test_migrate_lock_is_a_pure_function_with_an_input_and_an_output(root, ds):
    old = legacy(root)
    snapshot = json.dumps(old, sort_keys=True)
    new = migrate_lock(old, ds)
    assert json.dumps(old, sort_keys=True) == snapshot and "parts" not in old  # the input is not modified
    assert new is not old and new["history"] == old["history"] and new["test_fingerprint"] == old["test_fingerprint"] and new["lock_version"] == 2


def test_a_version_1_lock_cannot_say_what_else_changed_and_does_not_guess(root, ds):
    legacy(root)
    changed = bump(edit(ds, "train", correct_answer=other_answer(ds, "train")))
    lock, what = write_lock(root, changed, "")
    assert what == "version_only"  # the old lock cannot tell a train change from none
    assert "could not be compared" in lock["history"][-1]["note"] and lock["history"][-1]["changed_parts"] == []


def test_a_version_1_lock_with_a_changed_test_set_still_needs_the_deliberate_step(root, ds):
    legacy(root)
    with pytest.raises(LockError, match="--allow-test-change"):
        write_lock(root, bump(edit(ds, "test", correct_answer=other_answer(ds, "test"))), "x")


# ---- writing ----
def test_a_failed_write_keeps_the_old_lock_and_leaves_no_temp_file(root, ds, monkeypatch):
    before = lock_file(root).read_bytes()

    def boom(*a, **k):
        raise PermissionError("the file is open elsewhere")  # what Windows says when the target is in use

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(PermissionError):
        write_lock(root, bump(ds), "")
    monkeypatch.undo()
    assert lock_file(root).read_bytes() == before and not [f for f in root.iterdir() if f.name.endswith(".tmp")]


def test_a_failure_while_writing_the_temp_file_keeps_the_old_file(tmp_path, monkeypatch):
    target = tmp_path / "x.json"
    target.write_text("old", encoding="utf-8")
    monkeypatch.setattr(os, "fsync", lambda fd: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        atomic_write_text(target, "new")
    monkeypatch.undo()
    assert target.read_text(encoding="utf-8") == "old" and list(tmp_path.iterdir()) == [target]


def test_the_temp_file_is_in_the_same_directory_as_the_target(tmp_path, monkeypatch):
    seen = {}
    real = os.replace
    monkeypatch.setattr(os, "replace", lambda a, b: (seen.update(src=Path(a), dst=Path(b)), real(a, b))[1])
    atomic_write_text(tmp_path / "y.json", "{}")
    assert seen["src"].parent == seen["dst"].parent == tmp_path and (tmp_path / "y.json").read_text(encoding="utf-8") == "{}"


# ---- tampering with the history ----
def test_a_version_only_entry_that_changed_the_fingerprint_is_caught(root, ds):
    lock, _ = write_lock(root, bump(ds), "")
    lock["history"][-1]["test_fingerprint"] = lock["test_fingerprint"] = "0" * 64
    assert any("is a version_only entry but the test fingerprint changed" in p for p in lock_chain_problems(lock))


def test_an_unknown_kind_is_caught(root, ds):
    lock, _ = write_lock(root, bump(ds), "")
    lock["history"][-1]["kind"] = "harmless"
    assert any("unknown kind" in p for p in lock_chain_problems(lock))


# ---- the command line ----
def test_the_cli_refuses_a_changed_test_set_until_it_is_told_to_relock_it(root, ds, capsys, monkeypatch):
    changed = bump(edit(ds, "test", correct_answer=other_answer(ds, "test")), "2.1.0")
    monkeypatch.setattr(testlock, "load_dataset", lambda _root: changed)
    before = lock_file(root).read_bytes()
    assert testlock.main(["lock", "--dataset", str(root), "--reason", "label fixed"]) == 1
    assert "--allow-test-change" in capsys.readouterr().err and lock_file(root).read_bytes() == before
    assert testlock.main(["lock", "--dataset", str(root), "--reason", "label fixed", "--allow-test-change"]) == 0
    assert "test_changed" in capsys.readouterr().out and len(history(root)) == 2
    assert testlock.main(["check", "--dataset", str(root)]) == 0


def test_the_cli_records_a_version_only_update_without_a_flag(root, ds, capsys, monkeypatch):
    monkeypatch.setattr(testlock, "load_dataset", lambda _root: bump(ds))
    assert testlock.main(["check", "--dataset", str(root)]) == 1  # behind the dataset
    assert testlock.main(["lock", "--dataset", str(root)]) == 0 and "version_only" in capsys.readouterr().out
    assert testlock.main(["check", "--dataset", str(root)]) == 0


# ---- the independent evaluator reads the same history ----
def experiment_at_version_2_0_1(root, tmp_path):
    """A dataset copy whose manifest says 2.0.1 (nothing else changed), its lock updated, and a mock experiment run on it."""
    from benchmarks import runner

    man = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    man["version"] = "2.0.1"
    (root / "manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    assert write_lock(root, load_dataset(root), "")[1] == "version_only"
    out = tmp_path / "exp"
    assert runner.main(["--dataset", str(root), "--strategy", "single", "--mock", "--out-dir", str(out)]) == 0
    return out


def chain_check(out, root):
    from evaluation.evaluator import Verifier

    return {c.name: c for c in Verifier(out, root).run().checks}["test lock history is coherent"]


def test_the_evaluator_accepts_a_history_with_a_version_only_entry(root, tmp_path):
    assert chain_check(experiment_at_version_2_0_1(root, tmp_path), root).status == "PASS"


def test_the_evaluator_catches_a_non_test_entry_that_hides_a_test_change(root, tmp_path):
    out = experiment_at_version_2_0_1(root, tmp_path)
    lock = json.loads(lock_file(root).read_text(encoding="utf-8"))
    lock["history"][-1]["test_fingerprint"] = lock["test_fingerprint"] = "0" * 64
    lock_file(root).write_text(json.dumps(lock), encoding="utf-8")
    check = chain_check(out, root)
    assert check.status == "FAIL" and "version_only entry but the test fingerprint changed" in str(check)
