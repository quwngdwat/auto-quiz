import threading

import pytest
import requests

from autoquiz.core.exceptions import Cancelled, RateLimited
from autoquiz.core.logger import redact
from autoquiz.providers import base, registry
from autoquiz.providers.base import AIProvider, ChatProvider, GenerateRequest, parse_wait

MSG = [{"role": "user", "content": "x"}]


class Reply:
    def __init__(self, status=200, data=None, text="", headers=None):
        self.status_code, self.text, self.headers = status, text, headers or {}
        self._data = data or {"choices": [{"finish_reason": "stop", "message": {"content": "3) x"}}]}

    def json(self):
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


def script(monkeypatch, *steps):
    """Each call to SESSION.post takes the next step: a Reply to return or an exception to raise."""
    calls, queue = [], list(steps)

    def post(url, headers=None, json=None, timeout=None, **kw):
        calls.append({"url": url, "headers": headers, "body": json, "timeout": timeout, **kw})
        step = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(step, Exception):
            raise step
        return step

    monkeypatch.setattr(base.SESSION, "post", post)
    monkeypatch.setattr(ChatProvider, "backoff_base", 0.001)
    return calls


@pytest.mark.parametrize("provider", ["groq", "gemini", "openrouter", "ollama"])
def test_each_provider_answers(monkeypatch, provider):
    calls = script(monkeypatch, Reply())
    name, answer, _s = registry.call_llm(provider, "k", "m", MSG)
    assert (name, answer) == (f"{provider}/m", "3) x")
    assert ("Authorization" in calls[0]["headers"]) == (provider != "ollama")
    assert calls[0]["timeout"] > 0


def test_cohere_format(monkeypatch):
    data = {"message": {"content": [{"type": "text", "text": "ANSWER: 2) y"}]}}
    calls = script(monkeypatch, Reply(data=data))
    msg = [{"role": "user", "content": [{"type": "text", "text": "q"}, {"type": "image_url"}]}]
    assert registry.call_llm("cohere", "k", "c", msg)[1] == "2) y"
    assert calls[0]["body"]["messages"][0]["content"] == "q"
    script(monkeypatch, Reply(data={**data, "finish_reason": "MAX_TOKENS"}))
    with pytest.raises(RuntimeError, match="cut-off"):
        registry.call_llm("cohere", "k", "c", MSG)


@pytest.mark.parametrize("status,wait", [(429, 60), (401, 600), (404, 3600)])
def test_status_cooldowns_are_not_retried(monkeypatch, status, wait):
    calls = script(monkeypatch, Reply(status))
    with pytest.raises(RateLimited) as e:
        registry.call_llm("groq", "k", "m", MSG)
    assert e.value.wait == wait and len(calls) == 1


def test_transient_errors_are_retried_with_backoff(monkeypatch):
    events = []
    calls = script(monkeypatch, Reply(503), requests.exceptions.ConnectionError(), Reply())
    result = registry.call_llm("groq", "k", "m", MSG, observer=lambda n, e: events.append(e))
    assert result[1] == "3) x" and len(calls) == 3 and events == ["retry", "retry"]


def test_retries_are_bounded(monkeypatch):
    calls = script(monkeypatch, Reply(503))
    with pytest.raises(RateLimited, match="overloaded"):
        registry.call_llm("groq", "k", "m", MSG)
    assert len(calls) == 3
    script(monkeypatch, requests.exceptions.ConnectionError())
    with pytest.raises(RuntimeError, match="network"):
        registry.call_llm("groq", "k", "m", MSG)


def test_timeout_is_reported_once(monkeypatch):
    events = []
    calls = script(monkeypatch, requests.exceptions.ReadTimeout())
    with pytest.raises(RuntimeError, match="timed out"):
        registry.call_llm("groq", "k", "m", MSG, observer=lambda n, e: events.append(e))
    assert len(calls) == 1 and events == ["timeout"]
    with pytest.raises(RateLimited, match="too long"):
        registry.call_llm("ollama", "", "m", MSG)


def test_ollama_errors(monkeypatch):
    script(monkeypatch, requests.exceptions.ConnectionError())
    with pytest.raises(RateLimited, match="not running"):
        registry.call_llm("ollama", "", "m", MSG)
    script(monkeypatch, Reply(404))
    with pytest.raises(RateLimited, match="ollama pull"):
        registry.call_llm("ollama", "", "m", MSG)
    script(monkeypatch, Reply(429))
    with pytest.raises(RateLimited):
        registry.call_llm("ollama", "", "m", MSG)
    script(monkeypatch, Reply(500, text="boom"))
    with pytest.raises(RuntimeError, match="HTTP 500"):
        registry.call_llm("ollama", "", "m", MSG)


def test_400_adjustments(monkeypatch):
    calls = script(monkeypatch, Reply(400, text="reasoning not supported"), Reply())
    registry.call_llm("groq", "k", "qwen/q", MSG)
    assert "reasoning_effort" not in calls[1]["body"]
    provider = registry.GeminiProvider("gemini", "u")
    calls = script(monkeypatch, Reply(400), Reply())
    provider.generate(GenerateRequest("g", MSG, "k", raw=True))
    assert calls[1]["body"]["reasoning_effort"] == "low"
    assert provider.build_body(GenerateRequest("g", MSG, raw=True))["reasoning_effort"] == "low"


@pytest.mark.parametrize("data", [{}, {"choices": []}, {"choices": [{"message": {}}]}, {"choices": [{}]}])
def test_json_with_missing_fields(monkeypatch, data):
    reply = Reply()
    reply._data = data
    script(monkeypatch, reply)
    with pytest.raises(RuntimeError, match="empty or blocked"):
        registry.call_llm("groq", "k", "m", MSG)


def test_broken_json_raises(monkeypatch):
    class Broken(Reply):
        def json(self):
            raise ValueError("not json")

    script(monkeypatch, Broken())
    with pytest.raises(ValueError):
        registry.call_llm("groq", "k", "m", MSG)


def test_unclear_answer_is_rejected(monkeypatch):
    script(monkeypatch, Reply(data={"choices": [{"message": {"content": "<think>x</think>"}}]}))
    with pytest.raises(RuntimeError, match="no clear final answer"):
        registry.call_llm("groq", "k", "m", MSG)


def test_cancel_sends_nothing_and_interrupts_backoff(monkeypatch):
    calls = script(monkeypatch, Reply())
    with pytest.raises(Cancelled):
        registry.call_llm("groq", "k", "m", MSG, cancelled=lambda: True)
    assert calls == []
    calls = script(monkeypatch, Reply(503))
    monkeypatch.setattr(ChatProvider, "backoff_base", 30)
    stop = threading.Event()
    threading.Timer(0.1, stop.set).start()
    with pytest.raises(Cancelled):
        registry.call_llm("groq", "k", "m", MSG, cancelled=stop.is_set)
    assert len(calls) == 1


def test_concurrency_is_bounded(monkeypatch):
    monkeypatch.setattr(base, "_SLOTS", threading.BoundedSemaphore(2))
    active, peak, lock = [0], [0], threading.Lock()

    def post(*a, **k):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        threading.Event().wait(0.03)
        with lock:
            active[0] -= 1
        return Reply()

    monkeypatch.setattr(base.SESSION, "post", post)
    threads = [threading.Thread(target=registry.call_llm, args=("groq", "k", "m", MSG)) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert peak[0] == 2


def test_error_text_never_contains_the_key(monkeypatch):
    key = "my-very-secret-key-123"
    script(monkeypatch, Reply(418, text=f"bad key {key}"))
    with pytest.raises(RuntimeError) as e:
        registry.call_llm("groq", key, "m", MSG)
    assert key not in str(e.value)
    for secret in ("gsk_abcdefgh12345678", "AIzaSyA1234567890abcdefg", "sk-or-v1-abcdef123456"):
        assert secret not in redact(f"x {secret} y")
    assert "abcdefghij" not in redact("Authorization: Bearer abcdefghij")
    assert "zzz" not in redact("http://a?key=zzz")


def test_health_check(monkeypatch):
    provider = registry.get("groq")
    monkeypatch.setattr(base.SESSION, "head", lambda *a, **k: Reply())
    assert provider.health_check("k")

    def down(*a, **k):
        raise requests.exceptions.ConnectionError()

    monkeypatch.setattr(base.SESSION, "head", down)
    assert not provider.health_check()


def test_a_new_provider_only_needs_the_interface(monkeypatch):
    class Echo(AIProvider):
        def generate(self, request):
            return base.GenerateResult("echo/" + request.model, "1) ok", 0.0)

        def health_check(self, key=""):
            return True

    monkeypatch.setitem(registry._REGISTRY, "echo", Echo())
    assert registry.call_llm("echo", "", "m", MSG)[:2] == ("echo/m", "1) ok")
    with pytest.raises(TypeError):
        AIProvider()


@pytest.mark.parametrize(
    "reply,want",
    [
        (Reply(429, headers={"retry-after": "7"}), 7),
        (Reply(429, text="try again in 1m30s"), 90),
        (Reply(429, text='"retryDelay": "12s"'), 12),
    ],
)
def test_parse_wait(reply, want):
    assert parse_wait(reply) == want
    assert parse_wait(Reply(429, text="quota per day")) > 0


def test_ollama_warm_up_sends_no_content(monkeypatch):
    calls = script(monkeypatch, Reply())
    monkeypatch.setattr(base.SESSION, "post", lambda url, headers=None, json=None, timeout=None: (calls.append(json), Reply())[1])
    registry.get("ollama").warm_up("m")
    assert calls == [{"model": "m", "keep_alive": "30m"}]
    monkeypatch.setattr(base.SESSION, "post", lambda *a, **k: Reply(404))
    with pytest.raises(requests.HTTPError):
        registry.get("ollama").warm_up("missing")


def test_ollama_stalls_do_not_block_cloud_providers(monkeypatch):
    from autoquiz.providers import ollama

    monkeypatch.setattr(ollama, "_OLLAMA_SLOTS", threading.BoundedSemaphore(2))
    entered, release = threading.Event(), threading.Event()
    count, lock = [0], threading.Lock()

    def post(url, headers=None, json=None, timeout=None, **_kw):
        if "11434" in url:
            with lock:
                count[0] += 1
                if count[0] == 2:
                    entered.set()
            release.wait(2)
        return Reply()

    monkeypatch.setattr(base.SESSION, "post", post)
    ol_threads = [threading.Thread(target=registry.call_llm, args=("ollama", "", "m", MSG)) for _ in range(3)]
    for t in ol_threads:
        t.start()
    assert entered.wait(1)
    assert registry.call_llm("groq", "k", "m", MSG)[1] == "3) x"
    release.set()
    for t in ol_threads:
        t.join(2)


def test_max_timeout_and_max_retries_cap_fast_mode(monkeypatch):
    calls = script(monkeypatch, Reply())
    registry.call_llm("groq", "k", "qwen/qwen3.8-27b", MSG, max_timeout=5.0, max_retries=0)
    assert calls[0]["timeout"] == 5.0
    calls = script(monkeypatch, Reply(503))
    with pytest.raises(RateLimited):
        registry.call_llm("groq", "k", "m", MSG, max_timeout=5.0, max_retries=0)
    assert len(calls) == 1
    assert calls[0]["timeout"] == 5.0


def test_ollama_host_env_override(monkeypatch):
    from autoquiz.providers import ollama_models

    monkeypatch.setenv("OLLAMA_HOST", "192.168.1.50:11434/")
    calls = script(monkeypatch, Reply())
    registry.call_llm("ollama", "", "llava:latest", MSG, max_timeout=5.0)
    assert calls[0]["url"] == "http://192.168.1.50:11434/v1/chat/completions"
    assert calls[0]["body"]["keep_alive"] == "30m"
    assert calls[0]["timeout"] == 5.0

    seen_urls = []

    class Resp:
        def json(self):
            return {"models": [{"name": "llava:latest"}]}

    monkeypatch.setattr(ollama_models.requests, "get", lambda u, timeout=1.0: (seen_urls.append(u), Resp())[1])
    assert ollama_models.ollama_models() == ["llava:latest"]
    assert seen_urls == ["http://192.168.1.50:11434/api/tags"]


def test_only_ollama_refuses_redirects(monkeypatch):
    """A redirect could re-send the screenshot to a host nobody approved: Ollama requests never follow one."""
    calls = script(monkeypatch, Reply())
    registry.call_llm("ollama", "", "llava:latest", MSG, max_timeout=5.0)
    registry.call_llm("groq", "k", "llama", MSG, max_timeout=5.0)
    assert calls[0]["allow_redirects"] is False and "allow_redirects" not in calls[1]


def test_redirect_response_from_ollama_is_an_error_not_an_answer(monkeypatch):
    script(monkeypatch, Reply(307, text="moved"))
    with pytest.raises(RuntimeError, match="HTTP 307"):
        registry.call_llm("ollama", "", "llava:latest", MSG, max_timeout=5.0)
