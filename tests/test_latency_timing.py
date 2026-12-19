"""Unit tests for LAT-0 latency timeline, metrics percentiles migration, and benchmarks.latency_live."""

import json
import time
from unittest.mock import MagicMock

import pytest
from PIL import Image

from autoquiz.core.config import MODES
from autoquiz.engine.pipeline import Solver
from autoquiz.engine.timing import Timeline
from autoquiz.providers.base import ChatProvider, GenerateRequest, HttpAttempt
from autoquiz.storage.history_store import HistoryStore
from autoquiz.storage.metrics import MAX_LATENCY_SAMPLES, Metrics, migrate_metrics
from benchmarks import latency_live

KEYS = {"groq": "k", "gemini": "k", "openrouter": "", "cohere": "", "ollama": ""}


def _img(color="white"):
    return Image.new("RGB", (64, 64), color)


def test_timeline_marks_numeric_only_and_summary_line():
    tl = Timeline(t0=time.perf_counter())
    tl.note = "fast"
    tl.mark("capture_done")
    tl.mark("cache_checked")
    tl.mark("ocr_done")
    tl.mark_sent("gemini/gemini-3.5-flash-lite")
    tl.mark_first_byte("gemini/gemini-3.5-flash-lite", header_latency_ms=120.0)
    tl.mark_first_delta("gemini/gemini-3.5-flash-lite")
    tl.mark_model_done("gemini/gemini-3.5-flash-lite", 450.0)
    tl.mark("first_answer_shown")
    tl.mark("first_answer_shown")  # must keep the first timestamp
    tl.mark("final_shown")
    tl.mark("publish_done")

    d = tl.to_dict()
    assert d["path"] == "fast"
    for k in ("capture_ms", "cache_ms", "ocr_ms", "ttfa_ms", "ttf_ms", "publish_ms"):
        assert isinstance(d[k], float) and d[k] >= 0.0
    m = d["models"]["gemini/gemini-3.5-flash-lite"]
    assert m["first_byte_ms"] == pytest.approx(m["sent_ms"] + 120.0, abs=0.2)
    assert m["done_ms"] == 450.0

    line = tl.summary_line()
    assert "capture " in line
    assert "ocr " in line
    assert "gemini/gemini-3.5-flash-lite" in line
    assert "first-token" in line
    assert "TTFA " in line
    assert "TTF " in line


def test_chat_provider_calls_on_first_byte_with_attempt_latency(monkeypatch):
    class Dummy(ChatProvider):
        def __init__(self):
            super().__init__("dummy", "https://example.invalid/chat")

    resp = MagicMock()
    resp.status_code = 200
    resp.headers = {"x-request-id": "req-1"}
    resp.json.return_value = {"choices": [{"message": {"content": "A"}, "finish_reason": "stop"}]}

    prov = Dummy()
    att = HttpAttempt(1, "2026-01-01T00:00:00.000Z", 77.5, 200)
    monkeypatch.setattr(prov, "_post", lambda req, name, body, attempts: (attempts.append(att) or resp))

    seen: list[float] = []
    res = prov.generate(GenerateRequest("m", [{"role": "user", "content": "hi"}], on_first_byte=seen.append))
    assert res.text == "Option 1"
    assert seen == [77.5]


def test_solver_records_timing_in_history_log_and_metrics(tmp_path, caplog):
    hist = HistoryStore(str(tmp_path / "h.jsonl"))
    metrics = Metrics(str(tmp_path / "m.json"))

    def llm(provider, key, model, messages, raw=False, on_first_byte=None, **_):
        if on_first_byte:
            on_first_byte(12.3)
        return f"{provider}/{model}", ("What is 2+2?\nA) 4\nB) 5" if raw else "A) 4"), 0.05

    solver = Solver(
        capture=lambda _r: _img(),
        history=hist,
        metrics=metrics,
        llm=llm,
        list_local_models=lambda: [],
        has_ocr=False,
    )
    solver.opts = {"keys": KEYS, "region": None, "model": "Auto (race all)", "mode": MODES[1], "sound": False}
    solver.running.set()
    with caplog.at_level("INFO", logger="autoquiz.timing"):
        solver.solve_once()
        solver.flush_post()

    rows = hist.read()
    assert len(rows) == 1
    timing = rows[0]["timing"]
    assert timing["path"] == "accurate"
    assert timing["ttfa_ms"] >= timing["capture_ms"] >= 0
    assert timing["ttf_ms"] >= timing["ttfa_ms"]
    assert "models" in timing
    # No prompt/answer content in timing
    serialized = json.dumps(timing)
    assert "What is 2+2" not in serialized

    assert any("TTFA " in r.message and "TTF " in r.message for r in caplog.records if r.name == "autoquiz.timing")

    # Metrics recorded latency samples and computes percentiles
    assert metrics.percentiles("gemini/gemini-3.5-flash-lite") == (50.0, 50.0)
    assert "p50" in metrics.report() and "p95" in metrics.report()

    # Cache hit also records timing & logs summary line
    caplog.clear()
    with caplog.at_level("INFO", logger="autoquiz.timing"):
        solver.solve_once()
    assert solver.last is not None
    assert solver.last["timing"]["path"] == "cache"
    assert any("cache" in r.message and "TTFA " in r.message for r in caplog.records if r.name == "autoquiz.timing")
    solver.close()


def test_metrics_latency_samples_migration_and_bound(tmp_path):
    # Clean schema 2 without latency_samples stays compatible
    m = migrate_metrics({"schema_version": 2, "models": {"groq/m": {"ok": 1}}})
    assert m.latency_samples is None and not m.problem

    # Valid latency_samples preserved
    m2 = migrate_metrics({"schema_version": 2, "models": {"groq/m": {"ok": 2}}, "latency_samples": {"groq/m": [10, 20.5, 30]}})
    assert not m2.problem
    assert m2.latency_samples == {"groq/m": [10.0, 20.5, 30.0]}

    # Invalid entries dropped, valid kept
    m3 = migrate_metrics(
        {"schema_version": 2, "models": {"groq/m": {"ok": 1}}, "latency_samples": {"good": [5.0], "bad": ["x"], "neg": [-1]}}
    )
    assert m3.latency_samples == {"good": [5.0]}
    assert set(m3.dropped) == {"latency_samples.bad", "latency_samples.neg"}

    # Schema 2 with non-dict latency_samples reported
    m4 = migrate_metrics({"schema_version": 2, "models": {}, "latency_samples": [1, 2]})
    assert "latency_samples" in m4.dropped

    # Bound ring buffer on Metrics.record_latency + persist/reload roundtrip
    path = tmp_path / "metrics.json"
    store = Metrics(str(path))
    for i in range(MAX_LATENCY_SAMPLES + 25):
        store.record_latency("groq/m", float(i))
    assert len(store.latency_samples["groq/m"]) == MAX_LATENCY_SAMPLES
    assert store.latency_samples["groq/m"][0] == 25.0
    assert store.save() is True
    reloaded = Metrics(str(path))
    assert reloaded.latency_samples["groq/m"][-1] == float(MAX_LATENCY_SAMPLES + 24)
    p50, p95 = reloaded.percentiles("groq/m") or (0.0, 0.0)
    assert p50 > 0 and p95 >= p50


def test_latency_live_plan_confirmation_and_mock_run(tmp_path, capsys):
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    _img().save(img_dir / "q1.png")

    plan = latency_live.build_latency_plan([img_dir / "q1.png"], runs=1, paths=["cache", "fast"], keys=KEYS, out_dir=tmp_path / "out")
    rendered = latency_live.render_latency_plan(plan)
    assert "nothing has been sent yet" in rendered
    assert plan["plan_id"] in rendered

    ok, _ = latency_live.confirm_latency_plan(plan, "", ask=lambda _: "no", interactive=lambda: True)
    assert not ok
    ok, _ = latency_live.confirm_latency_plan(plan, "", ask=lambda _: "yes", interactive=lambda: True)
    assert ok
    ok, _ = latency_live.confirm_latency_plan(plan, plan["plan_id"], interactive=lambda: False)
    assert ok

    # --plan-only exits 0 without sending anything
    assert latency_live.main(["--images", str(img_dir), "--live", "--plan-only"]) == 0
    assert "LIVE LATENCY PLAN" in capsys.readouterr().out

    # --mock produces labeled JSON + Markdown report
    out_dir = tmp_path / "report"
    rc = latency_live.main(["--images", str(img_dir), "--runs", "1", "--paths", "cache,fast", "--mock", "--out-dir", str(out_dir)])
    assert rc == 0
    data = json.loads((out_dir / "latency_report.json").read_text(encoding="utf-8"))
    assert data["source"] == "mock"
    assert data["label"] == "[mô phỏng]"
    assert data["paths"]["cache"]["ttfa_ms"]["count"] == 1
    assert data["paths"]["fast"]["ttfa_ms"]["count"] == 1
    md = (out_dir / "latency_report.md").read_text(encoding="utf-8")
    assert "[mô phỏng]" in md
