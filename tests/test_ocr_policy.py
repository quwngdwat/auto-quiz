"""has_ocr=False must switch every local OCR path off; has_ocr=True keeps the old behaviour. No Tesseract needed."""

import asyncio

import pytest
from helpers import aq, make_app, outputs
from PIL import Image

from autoquiz.capture import ocr as ocr_module
from autoquiz.engine import pipeline as engine_pipeline
from autoquiz.providers.base import GenerateResult
from autoquiz.triage import TriageResult

QUESTION = "Capital of Japan, which one?\n1) Osaka\n2) Kyoto\n3) Tokyo\n4) Nara"


@pytest.fixture
def no_transcription(monkeypatch, tmp_path):
    """Vision transcription always fails, so text models can only get the question from local OCR."""
    monkeypatch.chdir(tmp_path)

    def call(provider, key, model, messages, raw=False, min_timeout=0, **_):
        if raw:
            raise RuntimeError("no transcription")
        return f"{provider}/{model}", "3) Tokyo", 0.0

    monkeypatch.setattr(aq, "call_llm", call)


class Reader:
    def __init__(self, result):
        self.result, self.calls = result, 0

    def __call__(self, _img):
        self.calls += 1
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def solve(has_ocr, reader, **options):
    app = make_app(**options)
    app.has_ocr, app.ocr_reader = has_ocr, reader
    app.solve_once()
    return app, outputs(app)


def test_ocr_disabled_never_reads_the_screen(no_transcription):
    reader = Reader(QUESTION)
    _app, out = solve(False, reader)
    assert reader.calls == 0
    assert "Done." in out["status"]  # the vision models still answer from the picture


def test_ocr_enabled_reads_once_for_all_text_models(no_transcription):
    reader = Reader(QUESTION)
    _app, out = solve(True, reader)
    assert reader.calls == 1  # several text models share one read
    assert "Done." in out["status"] and out["answer"].startswith("3")


@pytest.mark.parametrize(
    "result",
    ["", RuntimeError("tesseract crashed"), OSError("tesseract missing"), ValueError("bad image")],
    ids=["empty", "runtime-error", "os-error", "value-error"],
)
def test_empty_or_failing_ocr_does_not_crash_the_pipeline(no_transcription, result):
    reader = Reader(result)
    _app, out = solve(True, reader)
    assert reader.calls == 1 and "Done." in out["status"]  # the text models fail, the vision models carry on


def test_hybrid_triage_does_not_start_ocr_when_disabled(monkeypatch):
    started = []

    async def triage(_img, **_kw):
        started.append(1)
        return TriageResult(False, "", 0.0, "stub")

    monkeypatch.setattr(engine_pipeline, "run_fast_ocr_triage", triage)
    for has_ocr, expected in ((False, 0), (True, 1)):
        started.clear()
        app = make_app(mode=0)
        app.hybrid, app.has_ocr = True, has_ocr
        monkeypatch.setattr(aq, "call_llm", lambda p, k, m, msgs, **kw: (f"{p}/{m}", "2) Paris", 0.01))
        app.solve_once()
        assert len(started) == expected


def test_triage_result_when_disabled_is_not_fast_path():
    app = make_app()
    app.has_ocr = False
    result = asyncio.run(app._triage(Image.new("RGB", (10, 10))))
    assert result.is_fast_path is False and result.reason == "ocr disabled"


def test_full_pipeline_strategy_never_touches_tesseract_when_ocr_is_disabled(monkeypatch):
    """Even on a machine where Tesseract is installed: the strategy asks for has_ocr=False."""
    from benchmarks.loader import load_dataset
    from benchmarks.strategies import FullPipelineStrategy

    class Tesseract:
        calls = 0

        def image_to_string(self, *_a, **_k):
            Tesseract.calls += 1
            return "should never be read"

    monkeypatch.setattr(ocr_module, "HAS_OCR", True)
    monkeypatch.setattr(ocr_module, "pytesseract", Tesseract(), raising=False)
    ds = load_dataset("benchmarks/datasets/v2")
    q = ds.by_split("test")[0]

    def executor(provider, model, messages, raw, min_timeout):
        if raw:
            raise RuntimeError("no transcription")  # forces the text models towards local OCR
        return GenerateResult(f"{provider}/{model}", "1) a", 0.01, 10, 2)

    FullPipelineStrategy(keys={"groq": "k", "gemini": "k"}).evaluate_question(q, executor)
    assert Tesseract.calls == 0
