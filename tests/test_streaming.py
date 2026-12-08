"""Streaming: the answer is readable from the first tokens, and cancelling closes the connection."""

import asyncio
import json
import time

import pytest
from helpers import KEYS, aq, make_app
from PIL import Image

from autoquiz.core.exceptions import Cancelled
from autoquiz.pipeline import execute_hybrid_pipeline, partial_answer, run_sync
from autoquiz.providers import base, registry
from autoquiz.triage import TriageResult

MSG = [{"role": "user", "content": "q"}]


def sse(*pieces, finish="stop"):
    lines = [b"data: " + json.dumps({"choices": [{"delta": {"content": p}}]}).encode() for p in pieces]
    lines += [b"", b"data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": finish}]}).encode(), b"data: [DONE]"]
    return lines


class StreamReply:
    status_code = 200
    text = ""
    headers: dict = {}

    def __init__(self, lines):
        self.lines, self.closed = lines, False

    def iter_lines(self, chunk_size=512):
        assert chunk_size == 1  # small events must not wait for a full buffer
        yield from self.lines

    def close(self):
        self.closed = True


def patch_post(monkeypatch, reply):
    seen = {}

    def post(url, headers=None, json=None, timeout=None, stream=False):
        seen.update(body=json, stream=stream)
        return reply

    monkeypatch.setattr(base.SESSION, "post", post)
    return seen


def test_provider_streams_and_reports_growing_text(monkeypatch):
    reply = StreamReply(sse('{"answer": "B"', ', "explanation": "Paris"}'))
    seen = patch_post(monkeypatch, reply)
    deltas = []
    name, text, _s = registry.call_llm("groq", "k", "m", MSG, json_reply=True, on_delta=deltas.append)
    assert seen["stream"] is True and seen["body"]["stream"] is True
    assert deltas == ['{"answer": "B"', '{"answer": "B", "explanation": "Paris"}'] and text == deltas[-1]
    assert reply.closed


def test_cohere_is_never_streamed(monkeypatch):
    seen = {}

    def post(url, headers=None, json=None, timeout=None):
        seen.update(body=json)
        return type("R", (), {"status_code": 200, "text": "", "headers": {}, "json": lambda self: {"message": {"content": [{"text": "3) x"}]}}})()

    monkeypatch.setattr(base.SESSION, "post", post)
    registry.call_llm("cohere", "k", "m", MSG, on_delta=lambda t: None)
    assert "stream" not in seen["body"]


def test_cancel_closes_the_connection_mid_stream(monkeypatch):
    reply = StreamReply(sse("a", "b", "c"))
    patch_post(monkeypatch, reply)
    calls = []
    with pytest.raises(Cancelled):
        registry.call_llm("groq", "k", "m", MSG, raw=True, on_delta=calls.append, cancelled=lambda: len(calls) >= 1)
    assert reply.closed and len(calls) == 1


def test_stream_cut_off_by_token_limit_is_rejected(monkeypatch):
    patch_post(monkeypatch, StreamReply(sse("half an ans", finish="length")))
    with pytest.raises(RuntimeError, match="cut-off"):
        registry.call_llm("groq", "k", "m", MSG, json_reply=True, on_delta=lambda t: None)


@pytest.mark.parametrize(
    "text,want",
    [
        ('{"answer": "B"', "B"),
        ('{"answer": "', None),
        ('{"answer": "C) 15", "expl', "C"),
        ('{"answer": "CANNOT"', None),
        ('{"explanation": "x"', None),
        ('{"answer": "Paris"', "Paris"),
    ],
)
def test_partial_answer(text, want):
    assert partial_answer(text) == want


def test_pipeline_reports_the_answer_before_the_reply_is_complete():
    events = []

    async def call(prov, key, model, messages, **kw):
        on_delta = kw["on_delta"]
        on_delta('{"answer": "B"')
        await asyncio.sleep(0.2)  # the explanation still has to be generated
        on_delta('{"answer": "B", "explanation": "Paris"}')
        return f"{prov}/{model}", '{"answer": "B", "explanation": "Paris"}', 0.2

    async def triage(img):
        return TriageResult(False)

    t0 = time.perf_counter()
    res = run_sync(
        execute_hybrid_pipeline(
            Image.new("RGB", (100, 50)),
            {"gemini": "k"},
            call=call,
            triage=triage,
            on_partial=lambda name, a: events.append((name, a, time.perf_counter() - t0)),
        )
    )
    assert res.answer == "B" and events and {a for _n, a, _t in events} == {"B"}
    assert events[0][2] < 0.1 < res.latency_ms / 1000  # visible long before the pipeline finished


def test_solver_shows_the_first_streamed_answer_then_the_final_one(monkeypatch):
    def llm(provider, key, model, messages, **kw):
        if kw.get("on_delta") and provider == "gemini":
            kw["on_delta"]('{"answer": "B"')
            time.sleep(0.05)
        return f"{provider}/{model}", '{"answer": "B", "explanation": "ok"}', 0.01

    monkeypatch.setattr(aq, "call_llm", llm)
    from autoquiz.engine import pipeline as engine_pipeline

    async def vision(img):
        return TriageResult(False)

    monkeypatch.setattr(engine_pipeline, "run_fast_ocr_triage", vision)
    app = make_app(mode=0, keys={**KEYS, "groq": ""})
    app.hybrid = True
    app.solve_once()
    events = list(app.q.queue)
    answers = [v for k, v in events if k == "answer"]
    assert "B …" in answers and answers[-1] == "B"
