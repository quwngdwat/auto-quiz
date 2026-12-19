"""Unit tests for LAT-3: content-free keep-warm, allowed-only filtering, and clean stop on Solver.close()."""

import threading

from PIL import Image

from autoquiz.engine.pipeline import Solver
from autoquiz.providers import base
from autoquiz.providers.base import ChatProvider
from autoquiz.providers.registry import warm_allowed_providers


def test_warm_allowed_providers_only_touches_allowed_with_keys():
    called: list[tuple[str, str]] = []

    class FakeProvider:
        def __init__(self, name: str):
            self.name = name

        def health_check(self, key: str = "") -> bool:
            called.append((self.name, key))
            return True

    keys = {"groq": "k-groq", "gemini": "k-gem", "openrouter": "k-or", "cohere": ""}
    warmed = warm_allowed_providers(
        allowed={"groq", "cohere"},
        keys=keys,
        get_provider=FakeProvider,
    )
    assert warmed == ["groq"]
    assert called == [("groq", "k-groq")]


def test_warm_allowed_providers_stops_when_solver_closes():
    called: list[str] = []
    solver = Solver(capture=lambda _r: Image.new("RGB", (8, 8)), list_local_models=lambda: [], has_ocr=False)

    class FakeProvider:
        def __init__(self, name: str):
            self.name = name

        def health_check(self, key: str = "") -> bool:
            called.append(self.name)
            solver.close()
            return True

    keys = {"groq": "k-groq", "gemini": "k-gem", "openrouter": "k-or", "cohere": "k-co"}
    warmed = warm_allowed_providers(
        allowed={"groq", "gemini", "openrouter", "cohere"},
        keys=keys,
        get_provider=FakeProvider,
        stop=solver._closed,
    )
    assert solver._closed.is_set()
    assert warmed == ["groq"]
    assert called == ["groq"]


def test_chat_provider_health_check_sends_head_without_body(monkeypatch):
    events: list[tuple[str, str, dict]] = []

    def fake_head(url, headers=None, timeout=None):
        events.append(("HEAD", url, {"headers": headers, "timeout": timeout}))
        return object()

    def fake_post(*args, **kwargs):
        raise AssertionError("health_check must never send POST or content")

    monkeypatch.setattr(base.SESSION, "head", fake_head)
    monkeypatch.setattr(base.SESSION, "post", fake_post)

    prov = ChatProvider("groq", "https://example.invalid/v1/chat/completions")
    assert prov.health_check("secret-key") is True
    assert len(events) == 1
    method, url, meta = events[0]
    assert method == "HEAD"
    assert url == "https://example.invalid/v1/chat/completions"
    assert "Authorization" in meta["headers"]


def test_warm_stops_immediately_if_event_already_set():
    stop = threading.Event()
    stop.set()
    called: list[str] = []

    class FakeProvider:
        def __init__(self, name: str):
            self.name = name

        def health_check(self, key: str = "") -> bool:
            called.append(self.name)
            return True

    warmed = warm_allowed_providers(
        allowed={"groq", "gemini"},
        keys={"groq": "k", "gemini": "k"},
        get_provider=FakeProvider,
        stop=stop,
    )
    assert warmed == [] and called == []
