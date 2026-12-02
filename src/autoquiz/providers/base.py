"""The one interface every AI provider implements."""
import random
import re
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import requests

from autoquiz.core.exceptions import Cancelled, RateLimited
from autoquiz.core.logger import redact
from autoquiz.engine.normalization import parse_answer, strip_thinking

Messages = list[dict[str, Any]]

TRANSIENT = (500, 502, 503, 504)
MAX_CONCURRENT_REQUESTS = 8
_SLOTS = threading.BoundedSemaphore(MAX_CONCURRENT_REQUESTS)

SESSION = requests.Session()
_ADAPTER = requests.adapters.HTTPAdapter(pool_connections=8, pool_maxsize=16)
SESSION.mount("https://", _ADAPTER)
SESSION.mount("http://", _ADAPTER)


def parse_wait(r):
    try:
        return float(r.headers["retry-after"])
    except (KeyError, ValueError):
        pass
    m = re.search(r"try again in\s*((?:\d+(?:\.\d+)?(?:ms|h|m|s)\s*)+)", r.text)
    if m:
        scale = {"h": 3600, "m": 60, "s": 1, "ms": 0.001}
        return sum(
            float(v) * scale[u]
            for v, u in re.findall(r"(\d+(?:\.\d+)?)(ms|h|m|s)", m.group(1))
        )
    m = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', r.text)
    if m:
        return float(m.group(1))
    if "per-day" in r.text.lower() or "per day" in r.text.lower():
        t = time.gmtime()
        return 86400 - (t.tm_hour * 3600 + t.tm_min * 60 + t.tm_sec)
    return 60.0


@dataclass(frozen=True)
class GenerateRequest:
    model: str
    messages: Messages
    key: str = ""
    raw: bool = False  # True: return the text as is (transcription), do not parse an answer
    min_timeout: float = 0
    cancelled: Callable[[], bool] | None = None
    observer: Callable[[str, str], None] | None = None  # (model name, event)
    max_timeout: float | None = None
    max_retries: int | None = None
    json_reply: bool = False  # True: return the model's JSON text unparsed (reasoning stays on, unlike raw)


@dataclass(frozen=True)
class GenerateResult:
    name: str
    text: str
    seconds: float
    input_tokens: int | None = None
    output_tokens: int | None = None


class AIProvider(ABC):
    @abstractmethod
    def generate(self, request: GenerateRequest) -> GenerateResult:
        """Answer one request or raise."""

    @abstractmethod
    def health_check(self, key: str = "") -> bool:
        """True when the endpoint is reachable. Sends no question content."""


class ChatProvider(AIProvider):
    """OpenAI-style chat completions; subclasses change only what differs."""

    max_retries = 2
    backoff_base = 0.5
    timeout = 15.0

    def __init__(self, provider_id: str, url: str):
        self.id = provider_id
        self.url = url

    # ---- hooks ----
    def build_body(self, request: GenerateRequest) -> dict[str, Any]:
        model = request.model
        body: dict[str, Any] = {"model": model, "messages": request.messages, "temperature": 0, "max_tokens": 1024}
        if "gpt-oss" in model:
            body["reasoning_effort"] = "high" if "120b" in model else "medium"
            body["max_tokens"] = 4000 if "120b" in model else 2048
        if request.raw:
            body["max_tokens"] = 3000
            if "reasoning_effort" in body:
                body["reasoning_effort"] = "low"
        return body

    def endpoint(self) -> str:
        return self.url

    def headers(self, key: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {key}"}

    def timeout_for(self, request: GenerateRequest) -> float:
        t = max(self.timeout, request.min_timeout)
        if request.max_timeout is not None:
            t = min(t, request.max_timeout)
        return max(0.5, t)

    def adjust_after_400(self, response: Any, body: dict[str, Any]) -> bool:
        """Change the body and return True to try once more after HTTP 400."""
        return False

    def extract(self, data: dict[str, Any]) -> tuple[str, bool]:
        """-> (text, was cut off)"""
        choice = (data.get("choices") or [{}])[0] or {}
        return (choice.get("message") or {}).get("content") or "", choice.get("finish_reason") == "length"

    def extract_usage(self, data: dict[str, Any]) -> tuple[int | None, int | None]:
        """-> (input_tokens, output_tokens) when reported by the provider, else (None, None)."""
        usage = data.get("usage")
        if not isinstance(usage, dict):
            return None, None
        inp = usage.get("prompt_tokens")
        out = usage.get("completion_tokens")
        return (int(inp) if isinstance(inp, int) else None, int(out) if isinstance(out, int) else None)

    def connection_error(self, name: str) -> Exception:
        return RuntimeError(f"{name}: network connection error")

    def timeout_error(self, name: str) -> Exception:
        return RuntimeError(f"{name}: request timed out")

    def status_error(self, name: str, model: str, response: Any) -> Exception | None:
        code = response.status_code
        if code == 429:
            return RateLimited(name, parse_wait(response))
        if code == 401:
            return RateLimited(name, 600, "API key rejected (401), check Settings")
        if code == 404:
            return RateLimited(name, 3600, "no access to model or it was removed (404)")
        if code in TRANSIENT:
            return RateLimited(name, 15, f"overloaded ({code})")
        return None

    # ---- shared flow ----
    def health_check(self, key: str = "") -> bool:
        try:
            SESSION.head(self.endpoint(), headers=self.headers(key) if key else {}, timeout=2)
            return True
        except requests.exceptions.RequestException:
            return False

    @staticmethod
    def _check_cancel(request: GenerateRequest, name: str) -> None:
        if request.cancelled and request.cancelled():
            raise Cancelled(f"{name}: stopped")

    def _semaphore(self) -> threading.BoundedSemaphore:
        return _SLOTS

    def _post(self, request: GenerateRequest, name: str, body: dict[str, Any]) -> Any:
        """One logical request: bounded concurrency, cancel, retry with exponential backoff and jitter."""
        attempt = 0
        max_retries = self.max_retries if request.max_retries is None else max(0, request.max_retries)
        slots = self._semaphore()
        endpoint = self.endpoint()
        while True:
            while not slots.acquire(timeout=0.1):
                self._check_cancel(request, name)
            try:
                self._check_cancel(request, name)
                response = SESSION.post(
                    endpoint, headers=self.headers(request.key), json=body, timeout=self.timeout_for(request)
                )
            except requests.exceptions.ConnectTimeout:
                response = None
            except requests.exceptions.Timeout:
                self._notify(request, name, "timeout")
                raise self.timeout_error(name) from None
            except requests.exceptions.ConnectionError:
                response = None
            finally:
                slots.release()
            retryable = response is None or response.status_code in TRANSIENT
            if not retryable or attempt >= max_retries:
                if response is None:
                    raise self.connection_error(name)
                return response
            attempt += 1
            self._notify(request, name, "retry")
            delay = self.backoff_base * 2 ** (attempt - 1) * (1 + random.random())  # nosec B311 - jitter only
            end = time.monotonic() + delay
            while time.monotonic() < end:
                self._check_cancel(request, name)
                time.sleep(min(0.05, max(0.0, end - time.monotonic())))

    @staticmethod
    def _notify(request: GenerateRequest, name: str, event: str) -> None:
        if request.observer:
            request.observer(name, event)

    def generate(self, request: GenerateRequest) -> GenerateResult:
        name = f"{self.id}/{request.model}"
        started = time.monotonic()
        body = self.build_body(request)
        response = self._post(request, name, body)
        if response.status_code == 400 and self.adjust_after_400(response, body):
            response = self._post(request, name, body)
        error = self.status_error(name, request.model, response)
        if error:
            raise error
        if response.status_code != 200:
            raise RuntimeError(redact(f"{name}: HTTP {response.status_code} {response.text[:120]}", (request.key,)))
        payload = response.json()
        text, cut = self.extract(payload)
        in_tok, out_tok = self.extract_usage(payload)
        elapsed = time.monotonic() - started
        if cut:  # half a transcript or half an answer misleads the vote
            raise RuntimeError(f"{name}: ran out of tokens, cut-off reply ignored")
        if request.raw or request.json_reply:
            return GenerateResult(name, strip_thinking(text), elapsed, in_tok, out_tok)
        if not (text or "").strip():
            raise RuntimeError(f"{name}: empty or blocked response")
        answer = parse_answer(text)
        if not answer:
            raise RuntimeError(f"{name}: no clear final answer in the reply")
        return GenerateResult(name, answer, elapsed, in_tok, out_tok)
