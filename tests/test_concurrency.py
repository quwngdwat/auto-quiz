"""Shared state under threads: nothing is lost, corrupted or left running."""

import json
import threading
import time

from helpers import aq, make_app, outputs

from autoquiz.storage.cache import TTLCache
from autoquiz.storage.history_store import HistoryStore


def run_threads(target, n=8):
    errors: list[BaseException] = []

    def wrapped(i):
        try:
            target(i)
        except BaseException as e:  # noqa: BLE001 - report failures of any kind from the worker
            errors.append(e)

    threads = [threading.Thread(target=wrapped, args=(i,)) for i in range(n)]
    [t.start() for t in threads]
    [t.join(10) for t in threads]
    assert not any(t.is_alive() for t in threads)
    return errors


def test_concurrent_history_writes_keep_every_row_intact(tmp_path):
    store = HistoryStore(str(tmp_path / "h.jsonl"))
    errors = run_threads(lambda i: [store.append({"t": "2026-01-01 00:00:00", "writer": i, "n": n, "pad": "x" * 500}) for n in range(50)])
    assert not errors
    rows = store.read()
    assert len(rows) == 8 * 50  # no interleaved or lost lines
    assert {(r["writer"], r["n"]) for r in rows} == {(w, n) for w in range(8) for n in range(50)}
    assert all(json.loads(line) for line in open(store.path, encoding="utf-8"))


def test_ttl_cache_survives_concurrent_use(monkeypatch):
    cache = TTLCache(ttl=60, max_entries=10)

    def work(i):
        for n in range(200):
            key = (i + n) % 25
            cache.put(key, key)
            hit = cache.get(key)
            assert hit is None or hit == key  # a hit is always the value stored under that key
            if n % 9 == 0:
                cache.invalidate(key)

    assert not run_threads(work)
    assert len(cache) <= 10


def test_one_provider_failing_does_not_stop_the_answer(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    def call(provider, key, model, messages, raw=False, min_timeout=0, **_):
        if provider == "groq":
            raise RuntimeError("groq is down")
        return f"{provider}/{model}", "3) Tokyo", 0.0

    monkeypatch.setattr(aq, "call_llm", call)
    app = make_app()
    app.solve_once()
    out = outputs(app)
    assert "Done." in out["status"] and out["answer"].startswith("3")


def test_stopping_before_a_solve_sends_nothing_and_close_stops_the_workers(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    calls = []
    monkeypatch.setattr(aq, "call_llm", lambda *a, **k: calls.append(a[0]) or ("x", "1) a", 0.0))
    before = set(threading.enumerate())  # other tests may leave their own pools behind
    app = make_app()
    app.running.clear()  # the user pressed Stop
    app.solve_once()
    assert calls == []
    mine = set(threading.enumerate()) - before
    assert mine  # the solve did start a pool
    app.close()  # shutdown(wait=False): the pool threads exit on their own, shortly after
    deadline = time.time() + 5
    while time.time() < deadline and any(t.is_alive() for t in mine):
        time.sleep(0.05)
    assert not [t.name for t in mine if t.is_alive()]
