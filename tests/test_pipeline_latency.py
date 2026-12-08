"""Latency and behaviour of the hybrid pipeline. Plain pytest + asyncio.run, so no pytest-asyncio plugin is needed."""

import asyncio
import shutil
import time

import pytest
from helpers import KEYS, make_app, outputs
from PIL import Image, ImageDraw, ImageFont

from autoquiz import triage as triage_mod
from autoquiz.engine import pipeline as engine_pipeline
from autoquiz.image_utils import encode_jpeg
from autoquiz.pipeline import execute_hybrid_pipeline, parse_json_answer, pick_targets, run_sync
from autoquiz.triage import TriageResult, classify_text, run_fast_ocr_triage

MCQ_TEXT = "What is the capital of France?\nA. Berlin\nB. Paris\nC. Madrid\nD. Rome"
GOOD = '{"answer": "B", "explanation": "Paris"}'
IMG = Image.new("RGB", (1200, 700), "white")
FAST, VISION = "groq/openai/gpt-oss-20b", "gemini/gemini-3.5-flash-lite"


def ms_since(t: float) -> float:
    return (time.perf_counter() - t) * 1000


def fast_triage(img):
    async def run():
        return TriageResult(True, MCQ_TEXT, 5.0)

    return run()


def vision_triage(img):
    async def run():
        return TriageResult(False, "", 5.0, "no choices")

    return run()


def scripted(replies: dict, log: dict | None = None):
    """Async fake provider: replies[name] = (delay seconds, text | Exception). Records cancellations in `log`."""

    async def call(prov, key, model, messages, **kw):
        name = f"{prov}/{model}"
        delay, reply = replies.get(name, (10, GOOD))
        if log is not None:
            log.setdefault("started", []).append(name)
            log.setdefault("kwargs", {})[name] = kw
        try:
            await asyncio.sleep(delay)
        except asyncio.CancelledError:
            if log is not None:
                log.setdefault("cancelled", {})[name] = time.perf_counter()
            raise
        if isinstance(reply, Exception):
            raise reply
        return name, reply, delay

    return call


# ---- triage -------------------------------------------------------------------------------------------------
def test_ocr_triage_latency():
    """A fast reader finishes far inside the 80 ms budget; a slow one is cut off at the budget."""
    t = time.perf_counter()
    res = run_sync(run_fast_ocr_triage(IMG, reader=lambda im: MCQ_TEXT, budget=0.08))
    assert res.is_fast_path and ms_since(t) < 80

    t = time.perf_counter()
    slow = run_sync(run_fast_ocr_triage(IMG, reader=lambda im: time.sleep(0.5) or MCQ_TEXT, budget=0.08))
    assert not slow.is_fast_path and slow.reason == "ocr timeout" and ms_since(t) < 200


def test_ocr_triage_never_raises():
    def boom(im):
        raise MemoryError

    res = run_sync(run_fast_ocr_triage(IMG, reader=boom, budget=0.08))
    assert not res.is_fast_path and "MemoryError" in res.reason


def test_ocr_triage_without_tesseract(monkeypatch):
    monkeypatch.setattr(triage_mod.ocr, "HAS_OCR", False)
    res = run_sync(run_fast_ocr_triage(IMG, budget=0.08))
    assert not res.is_fast_path and res.reason == "ocr unavailable"


@pytest.mark.parametrize(
    "text,ok",
    [
        (MCQ_TEXT, True),
        ("Pick one?\n1) red\n2) blue", True),
        ("Capital of France is Paris\nA. Berlin\nB. Paris", True),  # no "?", but >= 15 characters
        ("Q?\nA. only one choice", False),
        # real Tesseract output for the flowchart benchmark images: the word "flowchart" was lost, the diagram labels leaked in
        ("Question\nWhat value does the\nA.21\nNo B.10\nC.15\nYes D.5", False),
        ("Question\nWhat value does the\nA3\nB.2\nYes\nNo\nC.4\nD.5?", False),
        ("Which output does the flowchart give?\nA. 1\nB. 2", False),  # a text-only model cannot see the figure
        ("Pick one?\nA.4\nB.6", True),  # Tesseract often drops the space after the label
        ("hi A. x B. y", False),  # shorter than 15 characters and no question mark
        ("Plain paragraph with no options at all?", False),
    ],
)
def test_fast_path_criteria(text, ok):
    assert (classify_text(text) == "") is ok


@pytest.mark.skipif(not triage_mod.ocr.HAS_OCR, reason="Tesseract not installed")
def test_real_tesseract_reads_a_question():
    font = ImageFont.truetype("DejaVuSans.ttf", 22) if shutil.which("fc-list") is not None else ImageFont.load_default(22)
    img = Image.new("RGB", (700, 300), "white")
    draw = ImageDraw.Draw(img)
    draw.text((20, 20), "Which of these is a prime number?", font=font, fill="black")
    for i, line in enumerate(["A. 4", "B. 6", "C. 7", "D. 9"]):
        draw.text((40, 80 + 45 * i), line, font=font, fill="black")
    res = run_sync(run_fast_ocr_triage(img, budget=5.0))  # generous: machines differ, the 80 ms budget is mocked above
    assert res.is_fast_path, res


# ---- image encoding -----------------------------------------------------------------------------------------
def test_encode_jpeg_is_small_and_in_memory():
    from autoquiz.capture.image_processor import to_fast_bytes

    img = Image.new("RGB", (1920, 1080), (24, 26, 30))  # dark theme
    ImageDraw.Draw(img).text((60, 60), "Question text on a dark page\nA. one\nB. two", fill=(230, 230, 230))
    raw = encode_jpeg(img)
    decoded = Image.open(__import__("io").BytesIO(raw))
    assert raw[:2] == b"\xff\xd8" and max(decoded.size) == 720 and len(raw) < 40_000
    assert decoded.size == (720, 405)  # aspect ratio kept

    noisy = Image.effect_noise((1600, 900), 40).convert("RGB")
    assert len(encode_jpeg(noisy)) < 40_000
    assert len(to_fast_bytes(noisy)) < 40_000


def test_prompts_require_flowchart_dry_run_trace():
    from autoquiz.engine.prompts import FLOWCHART_VISION_PROMPT, VISION_PROMPT

    assert "Dry-Run Execution Trace" in FLOWCHART_VISION_PROMPT
    assert "arrow" in FLOWCHART_VISION_PROMPT.lower()
    assert "dry-run execution trace" in VISION_PROMPT.lower()
    assert "arrow" in VISION_PROMPT.lower()


# ---- race ---------------------------------------------------------------------------------------------------
def test_fast_path_e2e_latency():
    """Text question: OCR triage + text LLM answers well inside 800 ms (mocked network)."""
    log: dict = {}
    t = time.perf_counter()
    res = run_sync(
        execute_hybrid_pipeline(
            IMG,
            KEYS,
            call=scripted({FAST: (0.3, GOOD)}, log),
            triage=fast_triage,
        )
    )
    assert res.ok and res.answer == "B" and res.path == "fast" and res.provider == FAST
    assert ms_since(t) < 800 and res.latency_ms < 800
    assert log["started"] == [FAST]  # no tokens spent on vision models
    assert log["kwargs"][FAST]["json_reply"] is True


def test_task_cancellation_efficiency():
    """When one vision model wins, the others get CancelledError within 200 ms."""
    log: dict = {}
    replies = {VISION: (0.05, GOOD), "gemini/gemini-3.1-flash-lite": (5, GOOD), "groq/qwen/qwen3.8-27b": (5, GOOD)}
    res = run_sync(execute_hybrid_pipeline(IMG, KEYS, call=scripted(replies, log), triage=vision_triage))
    won = time.perf_counter()
    assert res.provider == VISION and res.path == "vision"
    assert set(log["cancelled"]) == {"gemini/gemini-3.1-flash-lite", "groq/qwen/qwen3.8-27b"}
    assert all((ts - won) * 1000 < 200 for ts in log["cancelled"].values())
    assert sorted(res.cancelled) == sorted(log["cancelled"])


def test_fallback_to_vision_latency():
    """OCR finds no valid text: vision models start right away, with no text-only call."""
    log: dict = {}
    t = time.perf_counter()
    res = run_sync(
        execute_hybrid_pipeline(
            IMG,
            KEYS,
            call=scripted({VISION: (0.1, GOOD)}, log),
            triage=vision_triage,
        )
    )
    assert res.path == "vision" and FAST not in log["started"]
    assert ms_since(t) < 400


@pytest.mark.parametrize(
    "fast_reply",
    [
        (0.02, "I think it is B"),  # malformed JSON
        (0.02, '{"answer": "CANNOT", "explanation": "needs image"}'),
        (0.02, RuntimeError("boom")),
    ],
)
def test_failover_is_instant_on_bad_fast_reply(fast_reply):
    t = time.perf_counter()
    res = run_sync(
        execute_hybrid_pipeline(
            IMG,
            KEYS,
            call=scripted({FAST: fast_reply, VISION: (0.05, GOOD)}),
            triage=fast_triage,
        )
    )
    assert res.path == "vision" and FAST in res.errors
    assert ms_since(t) < 300  # far below the 1.5 s fast-path timeout


def test_failover_after_fast_timeout_and_late_fast_answer_can_still_win():
    log: dict = {}
    t = time.perf_counter()
    res = run_sync(
        execute_hybrid_pipeline(
            IMG,
            KEYS,
            call=scripted({FAST: (0.5, GOOD), VISION: (5, GOOD)}, log),
            triage=fast_triage,
            fast_timeout=0.1,
        )
    )
    assert VISION in log["started"]  # vision joined at 0.1 s
    assert res.path == "fast" and ms_since(t) < 800  # the slow fast request still returned first
    assert VISION in log["cancelled"]


def test_no_winner_returns_empty_result_without_raising():
    res = run_sync(
        execute_hybrid_pipeline(
            IMG,
            KEYS,
            call=scripted({k: (0.01, "garbage") for k in (FAST, VISION)}),
            triage=vision_triage,
            deadline=1,
        )
    )
    assert not res.ok and res.errors


def test_stop_button_cancels_everything():
    log: dict = {}
    t = time.perf_counter()
    res = run_sync(
        execute_hybrid_pipeline(
            IMG,
            KEYS,
            call=scripted({}, log),
            triage=vision_triage,
            cancelled=lambda: ms_since(t) > 150,
        )
    )
    assert not res.ok and len(log["cancelled"]) == len(log["started"]) and ms_since(t) < 500


def test_no_keys_no_tasks():
    res = run_sync(execute_hybrid_pipeline(IMG, {}, call=scripted({}), triage=fast_triage))
    assert not res.ok and not res.cancelled


def test_pick_targets_respects_cooldown_and_backup():
    fast, vision = pick_targets({"groq": "k", "openrouter": "k"}, {"groq/qwen/qwen3.8-27b": time.time() + 60})
    assert [t[1] for t in fast] == ["openai/gpt-oss-20b"]
    assert [t[0] for t in vision] == ["openrouter", "openrouter"]  # only the free backups can see
    _fast, vision = pick_targets({"groq": "k", "ollama": "local"}, local=("ollama", "qwen2.5vl", "vision"))
    assert vision[-1][0] == "ollama"


def test_parse_json_answer():
    assert parse_json_answer('```json\n{"answer": "b) 15", "explanation": "x"}\n```') == ("B", "x")
    assert parse_json_answer('Sure! {"answer": 3, "explanation": "y"} done') == ("C", "y")
    assert parse_json_answer('{"answer": "Paris", "explanation": ""}') == ("Paris", "")
    for bad in ("", "B", '{"answer": ""}', '{"answer": "CANNOT"}', '{"explanation": "no answer"}', "[1]"):
        assert parse_json_answer(bad) is None


# ---- Solver integration (Fastest mode) ----------------------------------------------------------------------
def test_solver_fastest_mode_uses_hybrid_then_falls_back(monkeypatch):
    app = make_app(mode=0)
    app.hybrid = True
    monkeypatch.setattr(engine_pipeline, "run_fast_ocr_triage", vision_triage)
    calls = []

    def llm(provider, key, model, messages, **kw):
        calls.append((provider, kw.get("json_reply", False)))
        if kw.get("json_reply"):
            return f"{provider}/{model}", GOOD, 0.01
        return f"{provider}/{model}", "2) Paris", 0.01

    from helpers import aq

    monkeypatch.setattr(aq, "call_llm", llm)
    app.solve_once()
    out = outputs(app)
    assert out["answer"] == "B" and "Done." in out["status"] and calls and all(js for _p, js in calls)
    assert app.last["final"] == "B"

    # nothing valid from the hybrid pipeline -> the classic race still answers
    app2 = make_app(mode=0)
    app2.hybrid = True
    monkeypatch.setattr(aq, "call_llm", lambda p, k, m, msgs, **kw: (f"{p}/{m}", "garbage" if kw.get("json_reply") else "2) Paris", 0.01))
    app2.solve_once()
    assert outputs(app2)["answer"].startswith("2")
