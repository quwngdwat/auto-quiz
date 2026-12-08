"""P1 storage: a missing file is the only thing that starts empty without a word; a file that cannot be used is never overwritten or deleted;
writes are atomic; a failed delete or append is never reported as done."""

import builtins
import errno
import json
import os
import threading
from pathlib import Path

import pytest

from autoquiz.core import atomic
from autoquiz.storage.history_store import HistoryStore, migrate_row
from autoquiz.storage.metrics import Metrics, migrate_metrics

GOOD = {"schema_version": 2, "models": {"groq/m": {"ok": 3, "fail": 1, "seconds": 4.5}}}


def write(path: Path, content) -> str:
    path.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")
    return str(path)


def copies(path: Path):
    return sorted(p for p in path.parent.iterdir() if ".corrupt-" in p.name)


def deny(monkeypatch, name, exc, modes=("r", "rb", "a", "w", "ab")):
    real = builtins.open

    def fake(file, mode="r", *a, **k):
        if name in str(file) and mode in modes:
            raise exc
        return real(file, mode, *a, **k)

    monkeypatch.setattr(builtins, "open", fake)


PERMISSION = PermissionError(errno.EACCES, "Permission denied")


# ---- the migration, pure ----
def test_migrate_metrics_turns_a_schema_1_file_into_the_same_counters():
    m = migrate_metrics({"groq/m": {"ok": 2, "retry": 1.5}})
    assert (m.data, m.from_version, m.dropped, m.problem) == ({"groq/m": {"ok": 2, "retry": 1.5}}, 1, (), "")


def test_migrate_metrics_reads_schema_2_unchanged():
    m = migrate_metrics(GOOD)
    assert m.data == GOOD["models"] and m.from_version == 2 and not m.problem


@pytest.mark.parametrize(
    ("raw", "problem"),
    [
        ([], "not an object"),
        ("x", "not an object"),
        (None, "not an object"),
        ({"schema_version": "2", "models": {}}, "not a number"),
        ({"schema_version": 2, "models": []}, "without a 'models' object"),
        ({"schema_version": 3, "models": {}}, "newer version"),
    ],
)
def test_migrate_metrics_says_why_a_file_is_not_clean_and_returns_nothing_it_did_not_understand(raw, problem):
    m = migrate_metrics(raw)
    assert problem in m.problem and m.data == {}


def test_migrate_metrics_drops_only_the_entries_with_invalid_values_and_names_them():
    m = migrate_metrics({"good": {"ok": 1}, "bad": {"ok": "x"}, "worse": 5, "bool": {"ok": True}})
    assert m.data == {"good": {"ok": 1}} and set(m.dropped) == {"bad", "worse", "bool"} and "3 entries" in m.problem


def test_migrate_metrics_does_not_modify_its_input():
    raw = {"a": {"ok": 1}, "b": {"ok": "x"}}
    before = json.dumps(raw)
    migrate_metrics(raw)
    assert json.dumps(raw) == before


# ---- Metrics: reading ----
def test_a_missing_file_starts_empty_without_an_error_and_is_not_created_by_reading(tmp_path):
    m = Metrics(str(tmp_path / "m.json"))
    assert m.data == {} and m.state == "missing" and m.failures.count == 0 and not (tmp_path / "m.json").exists() and not copies(tmp_path / "m.json")


def test_a_clean_file_and_a_file_with_missing_fields_load_without_a_quarantine(tmp_path):
    write(tmp_path / "m.json", {"groq/m": {"ok": 3}})  # no "seconds", "fail": fields appear when they are first counted, so this is not damage
    m = Metrics(str(tmp_path / "m.json"))
    assert m.state == "ok" and m.data == {"groq/m": {"ok": 3}} and m.failures.count == 0 and not copies(tmp_path / "m.json")


@pytest.mark.parametrize("content", ["{not json", '{"schema_version": 2, "models": {"a": {"ok": 1', "", "[]", "null", '"text"', "\x00\x01"])
def test_a_corrupt_file_is_quarantined_not_overwritten_and_not_deleted(tmp_path, content):
    path = tmp_path / "m.json"
    write(path, content)
    m = Metrics(str(path))
    assert m.state == "corrupt" and m.data == {} and path.read_text(encoding="utf-8") == content  # the original is still exactly there
    (copy,) = copies(path)
    assert copy.read_text(encoding="utf-8") == content and m.quarantined == str(copy)
    assert "a copy was kept" in m.failures.last_error and m.failures.count == 1  # not silent: logged and given to the listener


def test_a_file_with_some_invalid_entries_keeps_the_good_ones_and_a_copy_of_the_whole(tmp_path):
    path = tmp_path / "m.json"
    write(path, {"good": {"ok": 2}, "bad": {"ok": "many"}})
    original = path.read_text(encoding="utf-8")
    m = Metrics(str(path))
    assert m.state == "corrupt" and m.data == {"good": {"ok": 2}}
    assert copies(path)[0].read_text(encoding="utf-8") == original  # `bad` is not lost: it is in the copy
    assert "1 entry with invalid values" in m.failures.last_error


def test_saving_after_a_quarantine_replaces_the_file_and_the_copy_still_has_the_old_content(tmp_path):
    path = tmp_path / "m.json"
    write(path, "{broken")
    m = Metrics(str(path))
    m.add("x", "ok")
    assert m.save() is True and json.loads(path.read_text(encoding="utf-8"))["models"] == {"x": {"ok": 1}} and m.state == "ok"
    assert copies(path)[0].read_text(encoding="utf-8") == "{broken"


def test_if_the_backup_copy_cannot_be_made_the_damaged_file_is_not_overwritten(tmp_path, monkeypatch):
    path = tmp_path / "m.json"
    write(path, "{broken")
    monkeypatch.setattr("autoquiz.storage.metrics.quarantine_copy", lambda p: (_ for _ in ()).throw(PermissionError(errno.EACCES, "denied")))
    m = Metrics(str(path))
    m.add("x", "ok")
    assert m.state == "corrupt" and m.can_save is False and m.save() is False
    assert (
        path.read_text(encoding="utf-8") == "{broken" and "not overwritten" in m.failures.last_error or "could not be used" in m.failures.last_error
    )


def test_a_file_that_cannot_be_read_is_left_alone_and_nothing_is_saved_over_it(tmp_path, monkeypatch):
    path = tmp_path / "m.json"
    write(path, GOOD)
    before = path.read_bytes()
    deny(monkeypatch, "m.json", PERMISSION, modes=("r",))
    m = Metrics(str(path))
    assert m.state == "unreadable" and m.data == {} and "not overwritten" in m.failures.last_error
    m.add("x", "ok")
    assert m.save() is False
    monkeypatch.undo()
    assert path.read_bytes() == before and not copies(path)  # no quarantine either: the file may be perfectly fine


def test_a_file_from_a_newer_schema_is_read_only_here(tmp_path):
    path = tmp_path / "m.json"
    write(path, {"schema_version": 9, "models": {"a": {"ok": 1}}})
    before = path.read_bytes()
    m = Metrics(str(path))
    m.add("x", "ok")
    assert m.state == "newer_schema" and m.save() is False and path.read_bytes() == before and not copies(path)


def test_an_old_schema_1_file_is_read_and_rewritten_as_schema_2_with_the_same_counters(tmp_path):
    path = tmp_path / "m.json"
    write(path, {"groq/m": {"ok": 2}})
    m = Metrics(str(path))
    assert m.state == "ok" and m.data == {"groq/m": {"ok": 2}}
    m.add("groq/m", "ok")
    assert m.save() and json.loads(path.read_text(encoding="utf-8")) == {"schema_version": 2, "models": {"groq/m": {"ok": 3}}}


# ---- Metrics: writing ----
def test_a_write_that_is_refused_reports_and_keeps_the_old_file(tmp_path, monkeypatch):
    path = tmp_path / "m.json"
    write(path, GOOD)
    before = path.read_bytes()
    m = Metrics(str(path))
    m.add("x", "ok")
    monkeypatch.setattr(os, "replace", lambda *a: (_ for _ in ()).throw(PermissionError(errno.EACCES, "denied")))
    assert m.save() is False and "cannot save statistics" in m.failures.last_error
    monkeypatch.undo()
    assert path.read_bytes() == before and not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]


def test_a_write_that_fails_half_way_keeps_the_old_file_and_leaves_no_temp_file(tmp_path, monkeypatch):
    path = tmp_path / "m.json"
    write(path, GOOD)
    before = path.read_bytes()
    m = Metrics(str(path))
    monkeypatch.setattr(os, "fsync", lambda fd: (_ for _ in ()).throw(OSError(errno.ENOSPC, "No space left on device")))
    assert m.save() is False
    monkeypatch.undo()
    assert path.read_bytes() == before and sorted(p.name for p in tmp_path.iterdir()) == ["m.json"]


def test_the_temp_file_is_written_in_the_same_directory_so_the_swap_is_atomic(tmp_path, monkeypatch):
    seen = []
    real = os.replace
    monkeypatch.setattr(os, "replace", lambda a, b: (seen.append((Path(a).parent, Path(b).parent)), real(a, b))[1])
    atomic.atomic_write_text(tmp_path / "x.json", "{}")
    assert seen == [(tmp_path, tmp_path)]


def test_concurrent_counting_and_saving_loses_nothing_and_leaves_valid_json(tmp_path):
    m = Metrics(str(tmp_path / "m.json"))

    def work():
        for _ in range(200):
            m.add("p/m", "ok")
            m.save()

    threads = [threading.Thread(target=work) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    m.save()
    assert json.loads((tmp_path / "m.json").read_text(encoding="utf-8"))["models"]["p/m"]["ok"] == 1200


# ---- Metrics: clearing and recovery ----
def test_clearing_when_there_is_no_file_is_fine(tmp_path):
    m = Metrics(str(tmp_path / "m.json"))
    assert m.clear() is True and m.clear() is True and m.failures.count == 0


def test_clearing_a_file_that_cannot_be_deleted_says_so(tmp_path, monkeypatch):
    path = tmp_path / "m.json"
    write(path, GOOD)
    m = Metrics(str(path))
    monkeypatch.setattr(os, "remove", lambda p: (_ for _ in ()).throw(PermissionError(errno.EACCES, "in use")))
    assert (
        m.clear() is False and "cannot delete statistics" in m.failures.last_error and m.data == {}
    )  # the counters are gone from memory, the file is not
    monkeypatch.undo()
    assert path.exists()


def test_clearing_a_damaged_file_is_a_deliberate_fresh_start(tmp_path):
    path = tmp_path / "m.json"
    write(path, "{broken")
    m = Metrics(str(path))
    assert m.clear() is True and not path.exists() and m.state == "missing" and m.can_save


def test_recovering_the_file_that_was_just_loaded_does_not_count_its_good_entries_twice(tmp_path):
    path = tmp_path / "m.json"
    write(path, {"good": {"ok": 2}, "bad": {"ok": "x"}})
    m = Metrics(str(path))
    m.add("good", "ok", 5)
    r = m.recover(m.quarantined)
    assert r.ok is False and r.recovered == 0 and "nothing new" in r.message and m.data == {"good": {"ok": 7}}  # `bad` has no valid number to recover


def test_recovery_merges_what_a_repaired_copy_adds_and_leaves_what_is_already_counted(tmp_path):
    path = tmp_path / "m.json"
    write(path, {"good": {"ok": 2}, "bad": {"ok": "x"}})
    m = Metrics(str(path))
    Path(m.quarantined).write_text(json.dumps({"good": {"ok": 2}, "bad": {"ok": 4}}), encoding="utf-8")  # the user fixed the copy by hand
    r = m.recover(m.quarantined)
    assert r.ok and r.recovered == 1 and m.data == {"good": {"ok": 2}, "bad": {"ok": 4}}
    assert json.loads(path.read_text(encoding="utf-8"))["models"] == m.data


def test_recovery_from_another_file_adds_to_the_counters(tmp_path):
    m = Metrics(str(tmp_path / "m.json"))
    m.add("groq/m", "ok", 2)
    r = m.recover(write(tmp_path / "old.json", GOOD))
    assert r.ok and m.data["groq/m"] == {"ok": 5, "fail": 1, "seconds": 4.5}


def test_recovery_fails_cleanly_and_changes_nothing_when_there_is_nothing_to_salvage(tmp_path):
    m = Metrics(str(tmp_path / "m.json"))
    m.add("x", "ok")
    junk = write(tmp_path / "junk.json", "{broken")
    assert m.recover(junk).ok is False and m.recover(str(tmp_path / "gone.json")).ok is False and m.data == {"x": {"ok": 1}}
    assert not (tmp_path / "m.json").exists()


def test_recovery_reports_a_save_that_failed(tmp_path, monkeypatch):
    src = write(tmp_path / "old.json", GOOD)
    m = Metrics(str(tmp_path / "m.json"))
    monkeypatch.setattr(os, "replace", lambda *a: (_ for _ in ()).throw(PermissionError(errno.EACCES, "denied")))
    r = m.recover(src)
    assert r.ok is False and r.recovered == 1 and "could not be saved" in r.message


# ---- HistoryStore ----
def history(tmp_path, name="h.jsonl", **kw):
    return HistoryStore(str(tmp_path / name), **kw)


def test_concurrent_appends_write_every_row_whole(tmp_path):
    store = history(tmp_path)

    def work(n):
        for i in range(60):
            assert store.append({"t": "2026-01-01 00:00:00", "thread": n, "i": i, "pad": "x" * 200}) is True

    threads = [threading.Thread(target=work, args=(n,)) for n in range(12)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    rows = store.read()
    assert len(rows) == 720 and store.damaged_lines == 0 and len({(r["thread"], r["i"]) for r in rows}) == 720


def test_a_write_cut_off_by_a_crash_does_not_swallow_the_next_row(tmp_path):
    store = history(tmp_path)
    store.append({"n": 1})
    with open(store.path, "a", encoding="utf-8") as f:
        f.write('{"n": 2, "half')  # the process died here: no closing, no newline
    assert store.append({"n": 3}) is True
    assert store.read() == [{"n": 1}, {"n": 3}] and store.damaged_lines == 1


def test_a_corrupted_trailing_record_keeps_the_earlier_rows_and_the_file_is_not_changed_by_reading(tmp_path):
    store = history(tmp_path)
    for n in range(3):
        store.append({"n": n})
    with open(store.path, "a", encoding="utf-8") as f:
        f.write('{"n": 3, "oops')
    before = Path(store.path).read_bytes()
    assert [r["n"] for r in store.read()] == [0, 1, 2] and store.damaged_lines == 1
    assert Path(store.path).read_bytes() == before


def test_a_line_that_is_valid_json_but_not_a_row_is_damaged_too(tmp_path):
    Path(history(tmp_path).path).write_text('{"a": 1}\n[1, 2]\n"text"\n\n{"b": 2}\n', encoding="utf-8")
    store = history(tmp_path)
    assert store.read() == [{"a": 1}, {"b": 2}] and store.damaged_lines == 2


def test_an_append_that_is_refused_is_not_reported_as_done_and_leaves_no_row(tmp_path, monkeypatch):
    store = history(tmp_path)
    store.append({"n": 1})
    deny(monkeypatch, "h.jsonl", PERMISSION, modes=("a",))
    assert store.append({"n": 2}) is False and "PermissionError" in store.failures.last_error
    monkeypatch.undo()
    assert store.read() == [{"n": 1}]


def test_a_missing_file_is_empty_and_a_permission_error_on_read_is_an_error_not_an_empty_history(tmp_path, monkeypatch):
    assert history(tmp_path, "none.jsonl").read() == []
    store = history(tmp_path)
    store.append({"n": 1})
    deny(monkeypatch, "h.jsonl", PERMISSION, modes=("r",))
    assert store.read() == [] and "cannot read history" in store.failures.last_error and store.failures.count == 1


def test_purging_never_deletes_a_damaged_line_it_copies_it_first(tmp_path):
    store = history(tmp_path, retention_days=30)
    store.append({"t": "2000-01-01 00:00:00", "old": 1})
    with open(store.path, "a", encoding="utf-8") as f:
        f.write('{"t": "2000-01-01", "half\n')
    store.append({"t": "2999-01-01 00:00:00", "new": 1})
    assert store.purge_expired() == 1
    assert [r.get("new") for r in store.read()] == [1]
    assert Path(store.path + ".corrupt").read_text(encoding="utf-8") == '{"t": "2000-01-01", "half\n'


def test_a_history_that_is_all_damaged_is_never_wiped_by_a_purge(tmp_path):
    store = history(tmp_path, retention_days=1)
    Path(store.path).write_text("garbage\n{half\n", encoding="utf-8")
    assert store.purge_expired() == 0 and Path(store.path).read_text(encoding="utf-8") == "garbage\n{half\n"


def test_a_purge_that_cannot_keep_the_damaged_lines_changes_nothing(tmp_path, monkeypatch):
    store = history(tmp_path, retention_days=30)
    store.append({"t": "2000-01-01 00:00:00"})
    with open(store.path, "a", encoding="utf-8") as f:
        f.write("half\n")
    before = Path(store.path).read_bytes()
    deny(monkeypatch, ".corrupt", PERMISSION, modes=("a",))
    assert store.purge_expired() == 0 and "cannot purge" in store.failures.last_error
    monkeypatch.undo()
    assert Path(store.path).read_bytes() == before


def test_clearing_removes_the_file_and_the_quarantine_and_says_when_it_could_not(tmp_path, monkeypatch):
    store = history(tmp_path)
    store.append({"n": 1})
    Path(store.path + ".corrupt").write_text("x", encoding="utf-8")
    assert store.clear() is True and not Path(store.path).exists() and not Path(store.path + ".corrupt").exists()
    assert store.clear() is True  # nothing there: nothing to report
    store.append({"n": 1})
    monkeypatch.setattr(os, "remove", lambda p: (_ for _ in ()).throw(PermissionError(errno.EACCES, "in use")))
    assert store.clear() is False and "cannot delete history" in store.failures.last_error
    monkeypatch.undo()
    assert store.read() == [{"n": 1}]


def test_migrate_row_reads_unstamped_rows_as_schema_1_without_adding_anything():
    row = {"t": "2026-01-01 00:00:00", "model": "m"}
    out, status = migrate_row(row)
    assert (out, status) == (row, "legacy") and out is not row


def test_migrate_row_leaves_a_row_from_a_newer_app_as_it_is_and_says_so():
    assert migrate_row({"schema": 1, "a": 1}) == ({"schema": 1, "a": 1}, "current")
    assert migrate_row({"schema": 7, "future": True}) == ({"schema": 7, "future": True}, "newer")
    assert migrate_row({"schema": "x"})[1] == "newer"
