import threading

import pytest
from helpers import KEYS, aq, make_app, outputs, settle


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
    settle()  # the slower provider of the first solve may still be running
    llm.clear()
    app.opts["allowed"] = ["gemini"]
    app.solve_once()
    assert llm and set(llm) == {"gemini"}


def test_metrics_history_and_grading(llm):
    app = make_app()
    assert app.mark(True) is False
    app.solve_once()
    app.flush_post()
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


def test_tie_vote_warns_and_is_not_cached(llm):
    app = make_app()
    reading = aq.Reading("Q?\n1) a\n2) b", True)
    # Give equal weights so it's an exact tie
    app.opts["keys"] = {**KEYS, "groq": ""}
    winner, note, top, agree, _kbm, _doubtful, tied, conf = app._decide_winner(
        [("groq/openai/gpt-oss-20b", "1) a"), ("openrouter/openrouter/free", "2) b")],
        {"groq/openai/gpt-oss-20b": "1) a", "openrouter/openrouter/free": "2) b"},
        reading,
        {**KEYS, "groq": ""},
        set(),
        [],
        [],
        None,
        None,
    )
    assert tied is True and "⚠ tie vote" in note and winner in ("1) a", "2) b") and conf <= 50
    # Also verify non-tie path from _decide_winner works independently (without close-vote verify)
    winner2, note2, top2, agree2, *_rest, tied2, conf2 = app._decide_winner(
        [("gemini/gemini-3.5-flash-lite", "1) a"), ("gemini/gemini-3.1-flash-lite", "1) a"), ("groq/qwen/qwen3.8-27b", "2) b")],
        {"gemini/gemini-3.5-flash-lite": "1) a", "gemini/gemini-3.1-flash-lite": "1) a", "groq/qwen/qwen3.8-27b": "2) b"},
        reading,
        KEYS,
        set(),
        [],
        [],
        None,
        None,
    )
    assert tied2 is False and top2 == "1" and winner2 == "1) a" and agree2 == 2 and f"Confidence: {conf2}%" in note2


def test_mark_when_history_disabled(llm):
    app = make_app()
    app.solve_once()
    app.flush_post()
    before = len(app.history.read())
    app.history.enabled = False
    assert app.mark(True) is False
    assert "History is disabled" in outputs(app)["log"]
    assert len(app.history.read()) == before


def test_auto_loop_skips_unchanged_screen(llm):
    app = make_app(mode=0)  # Fastest mode normally does not cache
    captures, submits = [0], [0]
    orig_capture, orig_submit = app.capture, app._submit_requests

    def wrap_capture(region):
        captures[0] += 1
        return orig_capture(region)

    def wrap_submit(*a, **kw):
        submits[0] += 1
        return orig_submit(*a, **kw)

    app.capture = wrap_capture
    app._submit_requests = wrap_submit
    threading.Timer(0.35, app.running.clear).start()
    worker = threading.Thread(target=app.run, args=(True, 0.05))
    worker.start()
    worker.join(5)
    assert not worker.is_alive()
    assert captures[0] >= 2 and submits[0] == 1


def test_verify_overrides_stale_early_top(monkeypatch):
    app = make_app()
    reading = aq.Reading("Q?\n1) Osaka\n2) Kyoto\n3) Tokyo", True)
    # 1) leads by 0.1 (< 1.2), so #verify runs and votes 2) Kyoto -> 2) must win, NOT early_top "1"!
    monkeypatch.setattr(
        aq,
        "call_llm",
        lambda p, k, m, msgs, raw=False, min_timeout=0, **_: (f"{p}/{m}", "2) Kyoto", 0.01),
    )
    winner, _note, top, _agree, *_rest, _tied, _conf = app._decide_winner(
        [("gemini/gemini-3.5-flash-lite", "1) Osaka"), ("gemini/gemini-3.1-flash-lite", "2) Kyoto")],
        {"gemini/gemini-3.5-flash-lite": "1) Osaka", "gemini/gemini-3.1-flash-lite": "2) Kyoto"},
        reading,
        KEYS,
        set(),
        [],
        [],
        None,
        "1",
    )
    assert top == "2" and winner == "2) Kyoto"


def test_verify_never_lets_an_already_voted_model_vote_twice(monkeypatch):
    app = make_app()
    reading = aq.Reading("Q?\n1) Osaka\n2) Kyoto\n3) Tokyo", True)
    verify_calls = []

    def fake_call(p, k, m, msgs, raw=False, min_timeout=0, **_):
        verify_calls.append(f"{p}/{m}")
        return f"{p}/{m}", "3) Tokyo", 0.01

    monkeypatch.setattr(aq, "call_llm", fake_call)
    # 2 Geminis vote 2 (2.7) and gpt-oss-120b already voted 3 (1.6); only those 3 have keys (groq + gemini)
    # Note: groq/qwen3.8-27b and groq/openai/gpt-oss-20b have NOT voted yet, so if a verifier runs it must NOT be 120b!
    winner, _note, top, _agree, *_rest = app._decide_winner(
        [
            ("gemini/gemini-3.5-flash-lite", "2) Kyoto"),
            ("gemini/gemini-3.1-flash-lite", "2) Kyoto"),
            ("groq/openai/gpt-oss-120b", "3) Tokyo"),
        ],
        {
            "gemini/gemini-3.5-flash-lite": "2) Kyoto",
            "gemini/gemini-3.1-flash-lite": "2) Kyoto",
            "groq/openai/gpt-oss-120b": "3) Tokyo",
        },
        reading,
        KEYS,
        set(),
        [],
        [],
        None,
        None,
    )
    assert aq.STRONG not in verify_calls
    # And if ALL enabled models already voted, no verify runs at all and 2) Kyoto wins (2.7 > 1.6)
    verify_calls.clear()
    winner2, _note2, top2, *_rest2 = app._decide_winner(
        [
            ("gemini/gemini-3.5-flash-lite", "2) Kyoto"),
            ("gemini/gemini-3.1-flash-lite", "2) Kyoto"),
            ("groq/openai/gpt-oss-120b", "3) Tokyo"),
            ("groq/openai/gpt-oss-20b", "1) Osaka"),
            ("groq/qwen/qwen3.8-27b", "1) Osaka"),
        ],
        {
            "gemini/gemini-3.5-flash-lite": "2) Kyoto",
            "gemini/gemini-3.1-flash-lite": "2) Kyoto",
            "groq/openai/gpt-oss-120b": "3) Tokyo",
            "groq/openai/gpt-oss-20b": "1) Osaka",
            "groq/qwen/qwen3.8-27b": "1) Osaka",
        },
        reading,
        KEYS,
        set(),
        [],
        [],
        None,
        None,
    )
    assert verify_calls == [] and top2 == "2" and winner2 == "2) Kyoto"


def test_failed_solve_clears_previous_last_so_wrong_cannot_misgrade(llm):
    app = make_app()
    app.solve_once()
    assert app.last is not None
    # Next capture has no usable models -> must clear app.last so mark(False) cannot grade the old question
    app.opts["allowed"] = []
    app.solve_once()
    assert app.last is None and app.mark(False) is False


def test_auto_loop_retries_after_failure(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    attempt = [0]

    def flaky_call(provider, key, model, messages, raw=False, min_timeout=0, **_):
        if attempt[0] == 0:
            raise RuntimeError("temporary outage")
        if raw:
            return f"{provider}/{model}", "Q?\n1) a\n2) b", 0.0
        return f"{provider}/{model}", "1) a", 0.0

    monkeypatch.setattr(aq, "call_llm", flaky_call)
    app = make_app(mode=0)
    app.solve_once(skip_if_unchanged=True)
    assert app.last is None  # first attempt failed -> must NOT set _loop_key
    attempt[0] = 1
    app.solve_once(skip_if_unchanged=True)
    assert app.last is not None and app.last["final"] == "1) a"


def test_fast_mode_uses_jpeg_5s_timeout_and_async_solve(monkeypatch, tmp_path):
    import asyncio

    monkeypatch.chdir(tmp_path)
    seen = []

    def inspect_call(provider, key, model, messages, raw=False, min_timeout=0, max_timeout=None, max_retries=None, **_):
        if not raw:
            content = messages[0]["content"]
            img_url = (
                next((x["image_url"]["url"] for x in content if isinstance(x, dict) and x.get("type") == "image_url"), None)
                if isinstance(content, list)
                else None
            )
            seen.append((provider, max_timeout, max_retries, img_url))
        return f"{provider}/{model}", "1) a", 0.01

    monkeypatch.setattr(aq, "call_llm", inspect_call)
    from PIL import Image

    app = make_app(mode=0)
    app.capture = lambda _r: Image.new("RGB", (2048, 1024), "white")
    asyncio.run(app.solve_once_async())
    app.close()
    assert seen
    assert all(mt == 5.0 and mr == 0 for _p, mt, mr, _u in seen)
    assert any(u and u.startswith("data:image/jpeg;base64,") for _p, _mt, _mr, u in seen)


def test_phash_cache_hits_beyond_ttl_and_invalidates_on_wrong(llm):
    from pathlib import Path

    from PIL import Image, ImageDraw

    img_dir = Path(__file__).resolve().parent.parent / "benchmarks" / "images"
    fc1 = Image.open(img_dir / "fc_001_loop_sum.png").convert("RGB")
    fc1_cursor = fc1.copy()
    ImageDraw.Draw(fc1_cursor).line((700, 150, 700, 175), fill=(0, 0, 0), width=2)
    fc2 = Image.open(img_dir / "fc_002_branching.png").convert("RGB")

    cur_img = [fc1]
    texts = {
        id(fc1): "Which value does the loop print at the end? A. 10 B. 20 C. 30 D. 40",
        id(fc1_cursor): "Which value does the loop print at the end? A. 10 B. 20 C. 30 D. 40",
        id(fc2): "Which value does the branch print at the end? A. 1 B. 2 C. 3 D. 4",
    }
    app = make_app()
    app.has_ocr, app.ocr_reader = True, lambda im: texts[id(im)]  # pHash hits need an OCR proof of the same text
    app.capture = lambda _r: cur_img[0]
    app.solve_once()
    app.flush_post()
    calls_after_first = len(llm)
    assert calls_after_first > 0

    # Simulate 10-minute TTLCache expiry + subtle cursor redraw -> pHash candidate, same OCR text -> verified hit
    app.cache.clear()
    cur_img[0] = fc1_cursor
    app.solve_once()
    assert len(llm) == calls_after_first
    assert "from pHash cache" in outputs(app)["status"]

    # Grading Wrong invalidates pHash cache entry; switching to a different image misses cache
    assert app.mark(False) is True
    assert len(app.phash_cache) == 0
    cur_img[0] = fc2
    app.solve_once()
    assert len(llm) > calls_after_first
