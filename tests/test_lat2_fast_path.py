"""Unit tests for LAT-2: unified OCR, no 80ms cliff, backup fast model, effort param, and stream early-stop."""

import asyncio
import time

from PIL import Image

from autoquiz.core.config import FAST_PATH_TIMEOUT, FAST_TEXT_TARGETS, MODES, OCR_BUDGET
from autoquiz.core.exceptions import RateLimited
from autoquiz.engine.pipeline import Solver
from autoquiz.pipeline import execute_hybrid_pipeline, run_sync
from autoquiz.providers.base import ChatProvider, GenerateRequest
from autoquiz.providers.gemini import GeminiProvider
from autoquiz.providers.groq import GroqProvider
from autoquiz.storage.cache import CACHE_SCHEMA
from autoquiz.storage.history_store import HistoryStore
from autoquiz.storage.metrics import Metrics
from autoquiz.triage import TriageResult

KEYS = {"groq": "k", "gemini": "k", "openrouter": "", "cohere": "", "ollama": ""}
FAST = "groq/openai/gpt-oss-20b"
FAST_BACKUP = "groq/openai/gpt-oss-120b"
VISION = "gemini/gemini-3.5-flash-lite"
IMG = Image.new("RGB", (128, 128), "white")
GOOD = '{"answer": "B", "explanation": "ok"}'


def test_lat2_defaults_and_cache_schema():
    assert CACHE_SCHEMA == 3
    assert OCR_BUDGET >= 0.4
    assert FAST_PATH_TIMEOUT == 0.7
    assert ("groq", "openai/gpt-oss-20b", "text") in FAST_TEXT_TARGETS
    assert ("groq", "openai/gpt-oss-120b", "text") in FAST_TEXT_TARGETS


def test_ocr_150ms_plus_fast_400ms_beats_slow_vision_and_cancels_it():
    started: list[str] = []
    cancelled: list[str] = []

    async def slow_ocr(_img):
        await asyncio.sleep(0.15)
        return TriageResult(True, "Q?\nA. 1\nB. 2\nC. 3\nD. 4", 150.0, "")

    async def call(prov, key, model, messages, **_kw):
        name = f"{prov}/{model}"
        started.append(name)
        try:
            if name == FAST:
                await asyncio.sleep(0.4)
                return name, GOOD, 0.4
            await asyncio.sleep(1.5)
            return name, '{"answer": "A", "explanation": "slow"}', 1.5
        except asyncio.CancelledError:
            cancelled.append(name)
            raise

    t0 = time.perf_counter()
    res = run_sync(execute_hybrid_pipeline(IMG, KEYS, call=call, triage=slow_ocr, head_start=0.08, early_stream_stop=False))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert res.ok and res.path == "fast" and res.provider == FAST and res.answer == "B"
    assert 450 <= elapsed_ms < 950
    assert VISION in started
    assert VISION in cancelled


def test_ocr_exceeding_ceiling_still_lets_vision_win():
    async def timeout_ocr(_img):
        await asyncio.sleep(0.2)
        return TriageResult(False, "", 200.0, "ocr timeout")

    async def call(prov, key, model, messages, **_kw):
        name = f"{prov}/{model}"
        await asyncio.sleep(0.05)
        return name, GOOD, 0.05

    res = run_sync(execute_hybrid_pipeline(IMG, KEYS, call=call, triage=timeout_ocr, head_start=0.08, deadline=2.0))
    assert res.ok and res.path == "vision" and res.answer == "B"


def test_primary_fast_429_promotes_backup_fast_target_and_records_error():
    started: list[str] = []

    async def fast_ocr(_img):
        return TriageResult(True, "Q?\nA. 1\nB. 2\nC. 3\nD. 4", 5.0, "")

    async def call(prov, key, model, messages, **_kw):
        name = f"{prov}/{model}"
        started.append(name)
        if name == FAST:
            raise RateLimited(name, 30.0)
        if name == FAST_BACKUP:
            await asyncio.sleep(0.03)
            return name, '{"answer": "C", "explanation": "backup"}', 0.03
        await asyncio.sleep(1.0)
        return name, GOOD, 1.0

    res = run_sync(execute_hybrid_pipeline(IMG, KEYS, call=call, triage=fast_ocr, fast_timeout=0.7, early_stream_stop=False))
    assert res.ok and res.provider == FAST_BACKUP and res.answer == "C"
    assert FAST in res.errors and isinstance(res.errors[FAST], RateLimited)
    assert FAST_BACKUP in started


def test_fast_stream_early_stop_closes_stream_before_closing_brace():
    stopped_flag = [False]

    async def fast_ocr(_img):
        return TriageResult(True, "Q?\nA. 1\nB. 2\nC. 3\nD. 4", 5.0, "")

    async def call(prov, key, model, messages, on_delta=None, cancelled=None, **_kw):
        name = f"{prov}/{model}"
        if name == FAST:
            await asyncio.sleep(0.02)
            assert on_delta is not None
            on_delta('{"answer": "D"')
            # Wait up to 1s pretending explanation is still streaming; early-stop must cancel us quickly.
            for _ in range(50):
                if cancelled and cancelled():
                    stopped_flag[0] = True
                    break
                await asyncio.sleep(0.02)
            return name, '{"answer": "D", "explanation": "very slow tail"}', 1.0
        await asyncio.sleep(2.0)
        return name, GOOD, 2.0

    t0 = time.perf_counter()
    res = run_sync(execute_hybrid_pipeline(IMG, KEYS, call=call, triage=fast_ocr, early_stream_stop=True))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert res.ok and res.path == "fast" and res.answer == "D" and res.provider == FAST
    assert elapsed_ms < 300.0


def test_effort_none_preserves_default_bodies_and_low_caps_tokens():
    msgs = [{"role": "user", "content": "hi"}]

    chat = ChatProvider("chat", "https://example.invalid")
    assert chat.build_body(GenerateRequest("openai/gpt-oss-120b", msgs, effort=None)) == {
        "model": "openai/gpt-oss-120b",
        "messages": msgs,
        "temperature": 0,
        "max_tokens": 4000,
        "reasoning_effort": "high",
    }
    low_chat = chat.build_body(GenerateRequest("openai/gpt-oss-120b", msgs, effort="low"))
    assert low_chat["reasoning_effort"] == "low" and low_chat["max_tokens"] == 512

    groq = GroqProvider("groq", "https://example.invalid")
    qwen_default = groq.build_body(GenerateRequest("qwen/qwen3.8-27b", msgs, effort=None))
    assert qwen_default["reasoning_effort"] == "medium" and qwen_default["max_tokens"] == 6000
    qwen_low = groq.build_body(GenerateRequest("qwen/qwen3.8-27b", msgs, effort="low"))
    assert qwen_low["reasoning_effort"] == "low" and qwen_low["max_tokens"] == 512

    gem = GeminiProvider("gemini", "https://example.invalid")
    gem_default = gem.build_body(GenerateRequest("gemini-3.5-flash-lite", msgs, effort=None))
    assert gem_default["reasoning_effort"] == "medium" and gem_default["max_tokens"] == 4096
    gem_low = gem.build_body(GenerateRequest("gemini-3.5-flash-lite", msgs, effort="low"))
    assert gem_low["reasoning_effort"] == "low" and gem_low["max_tokens"] == 512


def test_triage_ocr_text_is_reused_by_solver_screen_text(tmp_path, monkeypatch):
    import autoquiz.engine.pipeline as ep

    ocr_calls = [0]

    async def fake_triage(_img):
        return TriageResult(True, "Which planet is red?\nA. Earth\nB. Mars\nC. Venus\nD. Jupiter", 10.0, "")

    monkeypatch.setattr(ep, "run_fast_ocr_triage", fake_triage)

    def counting_ocr(_img):
        ocr_calls[0] += 1
        return "should not be called"

    solver = Solver(
        capture=lambda _r: IMG,
        history=HistoryStore(str(tmp_path / "h.jsonl")),
        metrics=Metrics(str(tmp_path / "m.json")),
        ocr_reader=counting_ocr,
        has_ocr=True,
        hybrid=True,
        list_local_models=lambda: [],
    )
    solver.opts = {"keys": KEYS, "region": None, "model": "Auto (race all)", "mode": MODES[0], "sound": False}

    tri = run_sync(solver._triage(IMG))
    assert tri.is_fast_path
    assert solver._screen_text(IMG) == tri.text
    assert ocr_calls[0] == 0
    solver.close()
