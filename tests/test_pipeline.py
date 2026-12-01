import threading

import pytest
from helpers import KEYS, aq, make_app, outputs


@pytest.fixture
def llm(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    calls = []

    def call(provider, key, model, messages, raw=False, min_timeout=0, **_):
        calls.append(provider)
        if raw:
            return f"{provider}/{model}", "Capital of Japan, which one?\n1) Osaka\n2) Kyoto\n3) Tokyo\n4) Nara", 0.0
        return f"{provider}/{model}", "3) Tokyo", 0.0

    monkeypatch.setattr(aq, "call_llm", call)
    return calls


def test_nothing_is_sent_to_a_provider_without_consent(llm):
    app = make_app(allowed=["gemini"])
    app.solve_once()
    assert llm and set(llm) == {"gemini"}


def test_no_consent_means_no_request(llm):
    app = make_app(allowed=[])
    app.solve_once()
    assert llm == [] and outputs(app)["status"] == "No model is available right now."


def test_cache_is_separate_per_allowed_provider_set(llm):
    app = make_app(allowed=["gemini", "groq"])
    app.solve_once()
    llm.clear()
    app.opts["allowed"] = ["gemini"]
    app.solve_once()
    assert llm and set(llm) == {"gemini"}


def test_metrics_history_and_grading(llm):
    app = make_app()
    assert app.mark(True) is False
    app.solve_once()
    assert any(r.get("ok") for r in app.metrics.data.values())
    assert app.history.read()[-1]["final"] == "3) Tokyo"
    assert app.mark(False) is True
    assert app.history.read()[-1]["correct"] is False and len(app.cache) == 0


def test_run_loops_until_stopped_and_always_reports_done(llm):
    app = make_app()
    threading.Timer(0.4, app.running.clear).start()
    worker = threading.Thread(target=app.run, args=(True, 0.1))
    worker.start()
    worker.join(5)
    assert not worker.is_alive() and "done" in outputs(app)


def test_run_survives_a_capture_error(llm):
    app = make_app()

    def broken(region):
        raise OSError("no screen")

    app.capture = broken
    app.run()
    assert "no screen" in outputs(app)["log"] and not app.running.is_set()


def test_stopped_solver_refuses_to_call(llm):
    app = make_app()
    app.running.clear()
    with pytest.raises(aq.Cancelled):
        app._call("groq", "k", "m", [])
    assert llm == []


def test_concurrent_solvers(llm):
    apps = [make_app() for _ in range(4)]
    threads = [threading.Thread(target=a.solve_once) for a in apps]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert [outputs(a)["answer"] for a in apps] == ["3) Tokyo"] * 4


def test_local_cloud_models_are_not_local(monkeypatch):
    from autoquiz.providers import ollama_models

    class Reply:
        def json(self):
            return {"models": [{"name": "gemma3"}, {"name": "gpt-oss:120b-cloud"}, {"name": "x:cloud"}]}

    monkeypatch.setattr(ollama_models.requests, "get", lambda *a, **k: Reply())
    assert ollama_models.ollama_models() == ["gemma3"]


def test_ocr_is_the_fallback_when_nothing_can_copy_the_question(llm):
    app = make_app(keys={**KEYS, "gemini": ""})
    app.has_ocr = True
    app.ocr_reader = lambda img: "Q?\n1) a\n2) b"
    app.opts["model"] = "GPT OSS 120B"
    app.solve_once()
    assert outputs(app)["answer"].startswith("3")
