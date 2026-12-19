"""Unit tests for LAT-4: parallel preliminary answer in Accurate mode."""

import time

from PIL import Image

from autoquiz.core.config import MODES, prelim_early_stop, prelim_enabled
from autoquiz.engine.pipeline import Solver
from autoquiz.storage.history_store import HistoryStore
from autoquiz.storage.metrics import Metrics

KEYS = {"groq": "k", "gemini": "k", "openrouter": "", "cohere": "", "ollama": ""}
IMG = Image.new("RGB", (128, 128), "white")
PLAIN_Q = "What is the capital of France?\nA. Berlin\nB. Paris\nC. Madrid\nD. Rome"


def test_prelim_flag_defaults(monkeypatch):
    monkeypatch.delenv("AUTOQUIZ_PRELIM_ENABLED", raising=False)
    monkeypatch.delenv("AUTOQUIZ_PRELIM_EARLY_STOP", raising=False)
    assert prelim_enabled() is True
    assert prelim_early_stop() is False
    monkeypatch.setenv("AUTOQUIZ_PRELIM_ENABLED", "0")
    assert prelim_enabled() is False


def test_prelim_arrives_before_final_and_is_never_cached(tmp_path):
    hist = HistoryStore(str(tmp_path / "h.jsonl"))
    metrics = Metrics(str(tmp_path / "m.json"))
    sounds: list[str] = []

    def llm(provider, key, model, messages, raw=False, json_reply=False, **_):
        if json_reply:
            return f"{provider}/{model}", '{"answer": "B", "explanation": "Paris"}', 0.01
        time.sleep(0.25)
        if raw:
            return f"{provider}/{model}", PLAIN_Q, 0.25
        return f"{provider}/{model}", "2) Paris", 0.25

    solver = Solver(
        capture=lambda _r: IMG,
        history=hist,
        metrics=metrics,
        llm=llm,
        ocr_reader=lambda _im: PLAIN_Q,
        has_ocr=True,
        sound=sounds.append,
        list_local_models=lambda: [],
    )
    solver.opts = {"keys": KEYS, "region": None, "model": "Auto (race all)", "mode": MODES[1], "sound": True}
    solver.running.set()
    solver.solve_once()
    solver.flush_post()

    events = list(solver.q.queue)
    kinds = [k for k, _ in events]
    assert "prelim" in kinds and "answer" in kinds
    prelim_idx = kinds.index("prelim")
    final_idx = next(i for i, (k, v) in enumerate(events) if k == "answer" and v not in ("…", "—"))
    assert prelim_idx < final_idx
    assert events[prelim_idx] == ("prelim", "B")
    assert "prelim_changed" not in kinds
    assert sounds == ["ok"]

    # Preliminary answer is never stored in history.answers or cache as a separate entry
    rows = hist.read()
    assert len(rows) == 1
    assert all("#prelim" not in k for k in rows[0]["answers"])
    solver.close()


def test_final_differing_from_prelim_emits_alert_and_sound(tmp_path):
    hist = HistoryStore(str(tmp_path / "h.jsonl"))
    metrics = Metrics(str(tmp_path / "m.json"))
    sounds: list[str] = []

    def llm(provider, key, model, messages, raw=False, json_reply=False, **_):
        if json_reply:
            return f"{provider}/{model}", '{"answer": "A", "explanation": "wrong fast guess"}', 0.01
        time.sleep(0.25)
        if raw:
            return f"{provider}/{model}", PLAIN_Q, 0.25
        return f"{provider}/{model}", "2) Paris", 0.25

    solver = Solver(
        capture=lambda _r: IMG,
        history=hist,
        metrics=metrics,
        llm=llm,
        ocr_reader=lambda _im: PLAIN_Q,
        has_ocr=True,
        sound=sounds.append,
        list_local_models=lambda: [],
    )
    solver.opts = {"keys": KEYS, "region": None, "model": "Auto (race all)", "mode": MODES[1], "sound": True}
    solver.running.set()
    solver.solve_once()
    solver.flush_post()

    events = list(solver.q.queue)
    assert ("prelim", "A") in events
    assert ("prelim_changed", True) in events
    statuses = [v for k, v in events if k == "status"]
    assert any("changed from preliminary (A)" in s for s in statuses)
    assert sounds == ["change"]
    solver.close()


def test_prelim_disabled_via_env_does_not_emit_prelim(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOQUIZ_PRELIM_ENABLED", "0")
    hist = HistoryStore(str(tmp_path / "h.jsonl"))
    metrics = Metrics(str(tmp_path / "m.json"))
    json_calls = [0]

    def llm(provider, key, model, messages, raw=False, json_reply=False, **_):
        if json_reply:
            json_calls[0] += 1
            return f"{provider}/{model}", '{"answer": "B", "explanation": "Paris"}', 0.01
        return f"{provider}/{model}", (PLAIN_Q if raw else "2) Paris"), 0.02

    solver = Solver(
        capture=lambda _r: IMG,
        history=hist,
        metrics=metrics,
        llm=llm,
        ocr_reader=lambda _im: PLAIN_Q,
        has_ocr=True,
        list_local_models=lambda: [],
    )
    solver.opts = {"keys": KEYS, "region": None, "model": "Auto (race all)", "mode": MODES[1], "sound": False}
    solver.running.set()
    solver.solve_once()
    solver.flush_post()

    assert json_calls[0] == 0
    assert all(k != "prelim" for k, _ in list(solver.q.queue))
    solver.close()
