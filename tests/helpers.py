"""Shared fakes. `aq` gathers the public names; patching aq.call_llm reaches new Solvers."""

import types
from concurrent.futures import Future, wait

from PIL import Image

from autoquiz.capture import image_processor
from autoquiz.core import config, exceptions
from autoquiz.engine import mathtext, normalization, pipeline, stats, transcription, voting
from autoquiz.providers import base, ollama_models, registry
from autoquiz.storage import history_store

PENDING: list[Future] = []  # model calls a Solver started in this test (filled by conftest)


def settle(timeout: float = 5.0) -> None:
    """Wait for model calls that are still running after a Solver has answered, so they cannot be counted by the next step."""
    wait(list(PENDING), timeout=timeout)


aq = types.SimpleNamespace()
for module in (
    config,
    exceptions,
    mathtext,
    normalization,
    voting,
    transcription,
    stats,
    image_processor,
    base,
    ollama_models,
    registry,
    pipeline,
    history_store,
):
    vars(aq).update({k: v for k, v in vars(module).items() if not k.startswith("__")})

KEYS = {"groq": "k", "gemini": "k", "openrouter": "", "cohere": "", "ollama": "local"}


def make_app(mode=1, keys=KEYS, **options):
    app = pipeline.Solver(
        capture=lambda region: Image.new("RGB", (200, 100), "white"),
        llm=lambda *a, **k: aq.call_llm(*a, **k),
        list_local_models=lambda: [],
        has_ocr=False,
    )
    app.running.set()
    app.ollama_target = lambda: None
    app.opts = {"keys": keys, "region": None, "model": "Auto (race all)", "mode": aq.MODES[mode], "sound": False, **options}
    return app


def outputs(app):
    out = {}
    while not app.q.empty():
        kind, val = app.q.get()
        out[kind] = val
    return out
