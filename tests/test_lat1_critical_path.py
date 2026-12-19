"""Unit tests for LAT-1: unblocking the critical path (_publish, running flag, _poll, iter_done, WDA helper)."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

from autoquiz.capture.screen import WDA_EXCLUDEFROMCAPTURE, WDA_NONE, set_window_exclude_from_capture, supports_exclude_from_capture
from autoquiz.core.config import MODES, async_publish, capture_exclude_self, poll_interval_ms
from autoquiz.engine.pipeline import Solver, iter_done
from autoquiz.storage.history_store import HistoryStore
from autoquiz.storage.metrics import Metrics

KEYS = {"groq": "k", "gemini": "k", "openrouter": "", "cohere": "", "ollama": ""}


def _img(color="white"):
    return Image.new("RGB", (64, 64), color)


def test_answer_reaches_queue_before_slow_history_append(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOQUIZ_ASYNC_PUBLISH", "1")
    assert async_publish() is True

    append_started = threading.Event()
    append_finished = threading.Event()

    class SlowHistory(HistoryStore):
        def append(self, record):
            append_started.set()
            time.sleep(0.3)
            ok = super().append(record)
            append_finished.set()
            return ok

    hist = SlowHistory(str(tmp_path / "h.jsonl"))
    metrics = Metrics(str(tmp_path / "m.json"))

    def llm(provider, key, model, messages, raw=False, **_):
        return f"{provider}/{model}", ("Q?\nA) 4\nB) 5" if raw else "A) 4"), 0.01

    solver = Solver(capture=lambda _r: _img(), history=hist, metrics=metrics, llm=llm, list_local_models=lambda: [], has_ocr=False)
    solver.opts = {"keys": KEYS, "region": None, "model": "Auto (race all)", "mode": MODES[0], "sound": False}
    solver.running.set()

    t0 = time.perf_counter()
    solver.run(loop=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Answer and done are already queued, and `running` is cleared BEFORE the 300ms history append finishes.
    events = list(solver.q.queue)
    assert any(k == "answer" and v == "A) 4" for k, v in events)
    assert any(k == "done" for k, _ in events)
    assert not solver.running.is_set()
    assert elapsed_ms < 250.0
    assert not append_finished.is_set()

    # Wait for background worker; record is safely persisted and timing shows publish_done > first_answer_shown.
    solver.flush_post(timeout=2.0)
    assert append_started.is_set()
    assert append_finished.is_set()
    rows = hist.read()
    assert len(rows) == 1
    assert solver.last is not None
    assert solver.last["timing"]["publish_ms"] >= solver.last["timing"]["ttfa_ms"] + 250.0
    solver.close()


def test_async_publish_can_be_disabled_via_env(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOQUIZ_ASYNC_PUBLISH", "0")
    assert async_publish() is False

    hist = HistoryStore(str(tmp_path / "h.jsonl"))
    metrics = Metrics(str(tmp_path / "m.json"))

    def llm(provider, key, model, messages, raw=False, **_):
        return f"{provider}/{model}", "A) 4", 0.01

    solver = Solver(capture=lambda _r: _img(), history=hist, metrics=metrics, llm=llm, list_local_models=lambda: [], has_ocr=False)
    solver.opts = {"keys": KEYS, "region": None, "model": "Auto (race all)", "mode": MODES[0], "sound": False}
    solver.running.set()
    solver.solve_once()
    # Synchronous mode guarantees history is written before solve_once returns.
    assert len(hist.read()) == 1
    solver.close()


def test_poll_interval_and_capture_flag_env(monkeypatch):
    monkeypatch.delenv("AUTOQUIZ_POLL_MS", raising=False)
    assert poll_interval_ms(active=True) == 30
    assert poll_interval_ms(active=False) == 100

    monkeypatch.setenv("AUTOQUIZ_POLL_MS", "25")
    assert poll_interval_ms(active=True) == 25
    assert poll_interval_ms(active=False) == 100

    monkeypatch.setenv("AUTOQUIZ_POLL_MS", "5")
    assert poll_interval_ms(active=True) == 15
    monkeypatch.setenv("AUTOQUIZ_POLL_MS", "500")
    assert poll_interval_ms(active=True) == 100

    monkeypatch.delenv("AUTOQUIZ_CAPTURE_EXCLUDE_SELF", raising=False)
    assert capture_exclude_self() is False
    monkeypatch.setenv("AUTOQUIZ_CAPTURE_EXCLUDE_SELF", "1")
    assert capture_exclude_self() is True


def test_wda_exclude_from_capture_detection_and_fallback():
    assert supports_exclude_from_capture(platform="linux", build=22631) is False
    assert supports_exclude_from_capture(platform="win32", build=18363) is False
    assert supports_exclude_from_capture(platform="win32", build=19041) is True
    assert supports_exclude_from_capture(platform="win32", build=26100) is True

    calls: list[tuple[int, int]] = []

    class FakeUser32:
        def SetWindowDisplayAffinity(self, hwnd, affinity):
            calls.append((hwnd, affinity))
            return 1

    assert set_window_exclude_from_capture(0, True, user32=FakeUser32(), platform="win32", build=22631) is False
    assert set_window_exclude_from_capture(1234, True, user32=FakeUser32(), platform="linux", build=22631) is False
    assert set_window_exclude_from_capture(1234, True, user32=FakeUser32(), platform="win32", build=22631) is True
    assert set_window_exclude_from_capture(1234, False, user32=FakeUser32(), platform="win32", build=22631) is True
    assert calls == [(1234, WDA_EXCLUDEFROMCAPTURE), (1234, WDA_NONE)]

    class FailingUser32:
        def SetWindowDisplayAffinity(self, hwnd, affinity):
            raise OSError("not supported")

    assert set_window_exclude_from_capture(1234, True, user32=FailingUser32(), platform="win32", build=22631) is False


def test_iter_done_next_wakeup_exits_on_first_completed():
    with ThreadPoolExecutor(max_workers=2) as pool:
        fast = pool.submit(lambda: (time.sleep(0.02), "fast")[1])
        slow = pool.submit(lambda: (time.sleep(0.5), "slow")[1])
        t0 = time.perf_counter()
        got = None
        for fut in iter_done([fast, slow], timeout=2.0, next_wakeup=lambda r: r):
            if fut is not None:
                got = fut.result()
                break
        assert got == "fast"
        assert (time.perf_counter() - t0) < 0.2
