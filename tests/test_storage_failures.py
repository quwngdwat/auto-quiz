"""A broken disk must neither crash the app nor pass unnoticed: history and statistics report their failures."""

import builtins
import errno
import logging
import os

import pytest
from helpers import aq
from PIL import Image

from autoquiz.engine.pipeline import Solver
from autoquiz.storage.failures import WriteFailures
from autoquiz.storage.history_store import HistoryStore
from autoquiz.storage.metrics import Metrics


def deny_open(monkeypatch, exc):
    real = builtins.open

    def fake(file, mode="r", *a, **k):
        if "h.jsonl" in str(file) or "m.json" in str(file):
            raise exc
        return real(file, mode, *a, **k)

    monkeypatch.setattr(builtins, "open", fake)


def test_successful_append_returns_true_and_clears_the_error(tmp_path):
    store = HistoryStore(str(tmp_path / "h.jsonl"))
    assert store.append({"a": 1}) is True
    assert store.failures.last_error == "" and store.read() == [{"a": 1}]


def test_disabled_history_is_not_a_failure(tmp_path):
    store = HistoryStore(str(tmp_path / "h.jsonl"), enabled=False)
    assert store.append({"a": 1}) is False
    assert store.failures.count == 0 and store.failures.last_error == ""


def test_permission_error_is_reported_with_context_and_the_original_error_is_kept(tmp_path, monkeypatch, caplog):
    store = HistoryStore(str(tmp_path / "h.jsonl"))
    deny_open(monkeypatch, PermissionError(errno.EACCES, "Permission denied"))
    with caplog.at_level(logging.WARNING, logger="autoquiz.history"):
        assert store.append({"a": 1}) is False
    assert "PermissionError" in store.failures.last_error and "h.jsonl" in store.failures.last_error
    assert str(tmp_path) not in store.failures.last_error  # file name only, not the user's directory
    rec = caplog.records[0]
    assert isinstance(rec.exc_info[1], PermissionError)  # the root cause is not lost


def test_disk_full_in_the_middle_of_a_write_is_reported_and_the_file_stays_readable(tmp_path, monkeypatch):
    path = tmp_path / "h.jsonl"
    store = HistoryStore(str(path))
    store.append({"keep": 1})
    real = builtins.open

    class Full:
        def __init__(self, f):
            self.f = f

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.f.close()

        def write(self, text):
            self.f.write(text[: len(text) // 2])  # half a line reaches the disk
            raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(
        builtins,
        "open",
        lambda file, mode="r", *a, **k: Full(real(file, mode, *a, **k)) if "h.jsonl" in str(file) and "a" in mode else real(file, mode, *a, **k),
    )
    assert store.append({"lost": 2}) is False
    monkeypatch.undo()
    assert "ENOSPC" in store.failures.last_error or "No space" in store.failures.last_error
    assert store.read() == [{"keep": 1}]  # the half-written line is skipped, earlier rows survive


def test_path_that_is_a_directory_fails_cleanly(tmp_path):
    store = HistoryStore(str(tmp_path))
    assert store.append({"a": 1}) is False
    assert any(err in store.failures.last_error for err in ("IsADirectoryError", "PermissionError"))
    assert store.read() == [] and store.failures.count == 2  # reading it is reported too


def test_missing_file_reads_as_empty_without_an_error(tmp_path):
    store = HistoryStore(str(tmp_path / "none.jsonl"))
    assert store.read() == [] and store.failures.count == 0


def test_unserialisable_row_does_not_crash_and_is_reported(tmp_path):
    store = HistoryStore(str(tmp_path / "h.jsonl"))
    assert store.append({"x": object()}) is False
    assert "not serialisable" in store.failures.last_error
    assert store.read() == []


def test_listener_hears_each_distinct_error_once_and_again_after_recovery(tmp_path, monkeypatch):
    heard = []
    store = HistoryStore(str(tmp_path / "h.jsonl"))
    store.failures.on_error = heard.append
    deny_open(monkeypatch, PermissionError(errno.EACCES, "Permission denied"))
    for _ in range(3):
        store.append({"a": 1})
    assert len(heard) == 1 and store.failures.count == 3
    monkeypatch.undo()
    assert store.append({"a": 1}) is True
    deny_open(monkeypatch, PermissionError(errno.EACCES, "Permission denied"))
    store.append({"a": 1})
    assert len(heard) == 2  # a new streak is announced again


def test_broken_listener_cannot_break_storage(tmp_path, monkeypatch):
    def boom(_msg):
        raise RuntimeError("ui is gone")

    store = HistoryStore(str(tmp_path / "h.jsonl"))
    store.failures.on_error = boom
    deny_open(monkeypatch, OSError(errno.EIO, "I/O error"))
    assert store.append({"a": 1}) is False


def test_error_text_never_carries_a_credential():
    f = WriteFailures("t")
    msg = f.fail("saving", RuntimeError("Authorization: Bearer abcdefgh12345678 rejected"))
    assert "abcdefgh12345678" not in msg and "[REDACTED]" in msg


def test_purge_failure_keeps_the_file_and_reports(tmp_path, monkeypatch):
    store = HistoryStore(str(tmp_path / "h.jsonl"), retention_days=1)
    store.append({"t": "2000-01-01 00:00:00"})
    monkeypatch.setattr(os, "replace", lambda *a: (_ for _ in ()).throw(PermissionError(errno.EACCES, "denied")))
    assert store.purge_expired() == 0
    assert "cannot purge" in store.failures.last_error
    assert len(store.read()) == 1


def test_metrics_save_reports_instead_of_hiding(tmp_path, monkeypatch):
    m = Metrics(str(tmp_path / "m.json"))
    m.add("x", "ok")
    assert m.save() is True
    monkeypatch.setattr(os, "replace", lambda *a: (_ for _ in ()).throw(PermissionError(errno.EACCES, "Permission denied")))  # the atomic swap fails
    assert m.save() is False
    assert "cannot save statistics" in m.failures.last_error


def make_solver(history):
    return Solver(
        capture=lambda region: Image.new("RGB", (50, 50), "white"),
        llm=lambda *a, **k: aq.call_llm(*a, **k),
        list_local_models=lambda: [],
        has_ocr=False,
        history=history,
        metrics=Metrics(None),
    )


def drain(app):
    out = []
    while not app.q.empty():
        out.append(app.q.get())
    return out


def test_solver_tells_the_user_once_and_keeps_the_result_ungraded(tmp_path):
    app = make_solver(HistoryStore(str(tmp_path)))  # a directory: every write fails
    app.last = {"final": "3) Tokyo", "answers": {"groq/x": "3) Tokyo"}}
    app.cache.clear()
    assert app.mark(True) is False
    assert app.mark(True) is False
    logs = [v for k, v in drain(app) if k == "log" and "Not saved to disk" in v]
    assert len(logs) == 1 and any(err in logs[0] for err in ("IsADirectoryError", "PermissionError"))
    assert app.last is not None  # the user can press the button again once the disk works


def test_solver_still_grades_when_the_disk_works(tmp_path):
    app = make_solver(HistoryStore(str(tmp_path / "h.jsonl")))
    app.last = {"final": "3) Tokyo", "answers": {"groq/x": "3) Tokyo"}}
    assert app.mark(True) is True and app.last is None
    assert [r["correct"] for r in app.history.read()] == [True]


@pytest.mark.parametrize("store", ["history", "metrics"])
def test_solver_does_not_overwrite_a_listener_the_caller_set(tmp_path, store):
    history, metrics = HistoryStore(str(tmp_path / "h.jsonl")), Metrics(str(tmp_path / "m.json"))
    listener = lambda _m: None  # noqa: E731
    (history if store == "history" else metrics).failures.on_error = listener
    app = Solver(capture=lambda r: None, llm=lambda *a, **k: None, list_local_models=lambda: [], has_ocr=False, history=history, metrics=metrics)
    assert (app.history if store == "history" else app.metrics).failures.on_error is listener


# --- caches and the question bank: a failure is a miss, never a lost answer ----------------------------------------


class Boom:
    """Every method raises, like a cache with a bug or a locked database."""

    def __init__(self, exc):
        self.exc = exc

    def __getattr__(self, name):
        def fail(*a, **k):
            raise self.exc

        return fail


@pytest.fixture
def answering(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        aq, "call_llm", lambda provider, key, model, messages, raw=False, min_timeout=0, **_: (f"{provider}/{model}", "3) Tokyo", 0.0)
    )


@pytest.mark.parametrize("attr", ["cache", "phash_cache"])
def test_broken_cache_still_answers_and_says_so(answering, attr):
    from helpers import make_app, outputs

    app = make_app()
    setattr(app, attr, Boom(RuntimeError("cache is broken")))
    app.solve_once()
    app.flush_post()
    out = outputs(app)
    assert "Tokyo" in out["answer"]
    assert "skipped (RuntimeError: cache is broken)" in out["log"]


def test_locked_question_bank_cannot_break_grading_or_lookup():
    import sqlite3

    app = make_solver(HistoryStore(None))
    app.bank = Boom(sqlite3.OperationalError("database is locked"))
    app._bank_id = 7
    app.last = {"final": "3) Tokyo", "answers": {"groq/x": "3) Tokyo"}}
    assert app.mark(False) is True  # graded; the bank problem is only logged
    logs = [v for k, v in drain(app) if k == "log"]
    assert any("Question bank update skipped" in m and "database is locked" in m for m in logs)
    assert app._bank_id is None
    assert app._cache_op("Question bank lookup", app.bank.lookup, "text") is None


def test_solver_is_freed_without_the_cyclic_gc(tmp_path):
    import gc
    import weakref

    gc.collect()
    gc.disable()
    try:
        app = make_solver(HistoryStore(str(tmp_path / "h.jsonl")))
        ref = weakref.ref(app)
        del app
        assert ref() is None  # the storage listener holds the Solver weakly
    finally:
        gc.enable()


def test_a_log_record_carries_no_key_and_no_home_folder(tmp_path, monkeypatch, caplog):
    import logging
    import os

    from autoquiz.storage.failures import WriteFailures

    home = os.path.expanduser("~")
    f = WriteFailures("redaction_test")
    handler = logging.StreamHandler(stream := __import__("io").StringIO())
    f.log.addHandler(handler)
    f.log.propagate = False
    try:
        raise PermissionError(13, f"Permission denied: {home}/.autoquiz/history.jsonl?key=gsk_abcdefghijklmnop")
    except PermissionError as e:
        f.fail("save", e)
    text = stream.getvalue()
    assert "gsk_abcdefghijklmnop" not in text and home not in text and "PermissionError" in text
