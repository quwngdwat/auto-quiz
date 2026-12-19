"""The one interface every AI provider implements."""

import json
import random
import re
import threading
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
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
        return sum(float(v) * scale[u] for v, u in re.findall(r"(\d+(?:\.\d+)?)(ms|h|m|s)", m.group(1)))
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
    on_delta: Callable[[str], None] | None = None  # streams: called with the reply so far, from the provider thread
    before_send: Callable[[], None] | None = None  # called before EVERY real HTTP request (retries too); raising stops it from being sent
    on_first_byte: Callable[[float], None] | None = None  # called with HttpAttempt.latency_ms when response headers arrive
    effort: str | None = None  # None = leave default reasoning_effort/max_tokens untouched


PARAMETER_FALLBACK = "http_400_parameter_fallback"  # HTTP 400 answered by re-sending the request without the rejected parameter


@dataclass(frozen=True)
class HttpAttempt:
    """One real HTTP request to a provider. A retry is another attempt; a cache hit is no attempt at all."""

    attempt: int  # 1-based, counted across the whole logical call
    started_utc: str
    latency_ms: float  # until the response arrived (a streamed reply: until its headers arrived)
    status: int | None  # None: no response at all (timeout, connection error)
    request_id: str | None = None  # only what the provider sent for THIS attempt (a response header)
    retry_reason: str = ""  # why another attempt followed this one; "" on the last attempt
    error: str = ""  # connect_timeout | read_timeout | connection_error | ""


@dataclass(frozen=True)
class GenerateResult:
    """What one logical model call returned. Every provenance field is None / empty when the provider did not send it:
    nothing here is ever invented. Fields that differ on every run do not take part in ==."""

    name: str
    text: str
    seconds: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    request_id: str | None = None  # issued by the provider (header or body); None = none was returned
    request_id_source: str | None = None  # where request_id was found, e.g. "body:x_groq.id" or "header:x-request-id"
    response_id: str | None = None  # the provider's id for the completion (body `id`)
    local_correlation_id: str | None = field(default=None, compare=False)  # random, made here: NOT issued by any provider
    provider_model_version: str | None = None  # body `model` as the provider reported it
    provider_usage: dict[str, Any] | None = None  # the provider's own usage numbers (numbers only, nothing else)
    provider_cost_usd: float | None = None  # only when the provider itself reports a cost; never computed here
    response_timestamp: str | None = None  # UTC time the provider says it created the reply (body `created`)
    http_status: int | None = None
    safe_response_metadata: dict[str, str] | None = None  # allow-listed response headers only
    attempts: tuple[HttpAttempt, ...] = field(default=(), compare=False)
    raw_text: str | None = None  # the reply exactly as received, before any answer parsing
    cache_hit: bool = False  # True: this object was served from a benchmark cache, no request was sent for it


_SAFE_HEADERS = {"date", "x-request-id", "request-id", "retry-after", "content-type"}  # nothing that can carry a secret
_ID_HEADERS = ("x-request-id", "request-id")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _lower(headers: Any) -> dict[str, str]:
    try:
        return {str(k).lower(): str(v) for k, v in dict(headers or {}).items()}
    except (TypeError, ValueError):
        return {}


def safe_headers(headers: Any) -> dict[str, str]:
    """The few response headers worth keeping as evidence. Authorization, cookies and everything unknown are dropped."""
    return {k: v[:200] for k, v in _lower(headers).items() if k in _SAFE_HEADERS or k.startswith("x-ratelimit-")}


def clean_id(value: Any) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() and len(value) <= 200 and value.isprintable() else None


def header_request_id(headers: Any) -> tuple[str | None, str | None]:
    low = _lower(headers)
    for name in _ID_HEADERS:
        if clean_id(low.get(name)):
            return clean_id(low[name]), f"header:{name}"
    return None, None


def numbers_only(obj: Any, depth: int = 3) -> Any:
    """Copy of a usage object that keeps numbers and nested objects of numbers; text and lists are dropped."""
    if isinstance(obj, bool):
        return None
    if isinstance(obj, int | float):
        return obj
    if isinstance(obj, dict) and depth > 0:
        out = {str(k): v for k, raw in obj.items() if (v := numbers_only(raw, depth - 1)) not in (None, {})}
        return out or None
    return None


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
    supports_stream = True  # OpenAI-style server-sent events
    follow_redirects = True  # False: a 3xx is an error, so the request body is never re-sent to another host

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
        if request.effort is not None and "reasoning_effort" in body:
            body["reasoning_effort"] = request.effort
            if request.effort in ("none", "minimal", "low"):
                body["max_tokens"] = min(body["max_tokens"], 512)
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

    def usage_object(self, data: dict[str, Any]) -> Any:
        """The provider's own usage object, before it is reduced to numbers."""
        return data.get("usage")

    def extract_request_id(self, data: dict[str, Any], headers: Any) -> tuple[str | None, str | None]:
        """-> (provider-issued request id, where it came from). Only what the provider actually sent."""
        return header_request_id(headers)

    def extract_response_id(self, data: dict[str, Any]) -> str | None:
        return clean_id(data.get("id"))

    def extract_cost(self, data: dict[str, Any]) -> float | None:
        """A cost the provider itself reports (USD). None for providers that do not."""
        return None

    @staticmethod
    def extract_timestamp(data: dict[str, Any]) -> str | None:
        created = data.get("created")
        if isinstance(created, int | float) and not isinstance(created, bool) and 0 < created < 4_102_444_800:
            return datetime.fromtimestamp(created, timezone.utc).isoformat().replace("+00:00", "Z")
        return None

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

    @staticmethod
    def _record(attempts: list[HttpAttempt], started: str, t0: float, response: Any, retry_reason: str, error: str) -> None:
        attempts.append(
            HttpAttempt(
                len(attempts) + 1,
                started,
                round((time.monotonic() - t0) * 1000, 1),
                None if response is None else response.status_code,
                header_request_id(getattr(response, "headers", None))[0],
                retry_reason,
                error,
            )
        )

    def _post(self, request: GenerateRequest, name: str, body: dict[str, Any], attempts: list[HttpAttempt] | None = None) -> Any:
        """One logical request: bounded concurrency, cancel, retry with exponential backoff and jitter.
        Every real HTTP request is appended to `attempts`."""
        attempts = [] if attempts is None else attempts
        attempt = 0
        max_retries = self.max_retries if request.max_retries is None else max(0, request.max_retries)
        slots = self._semaphore()
        endpoint = self.endpoint()
        while True:
            while not slots.acquire(timeout=0.1):
                self._check_cancel(request, name)
            error = ""
            t0, started = time.monotonic(), _utc_now()
            try:
                self._check_cancel(request, name)
                if request.before_send:
                    request.before_send()
                extra: dict[str, Any] = {"stream": True} if body.get("stream") else {}
                if not self.follow_redirects:
                    extra["allow_redirects"] = False
                t0, started = time.monotonic(), _utc_now()
                response = SESSION.post(endpoint, headers=self.headers(request.key), json=body, timeout=self.timeout_for(request), **extra)
            except requests.exceptions.ConnectTimeout:
                response, error = None, "connect_timeout"
            except requests.exceptions.Timeout:
                self._record(attempts, started, t0, None, "", "read_timeout")
                self._notify(request, name, "timeout")
                raise self.timeout_error(name) from None
            except requests.exceptions.ConnectionError:
                response, error = None, "connection_error"
            finally:
                slots.release()
            status = None if response is None else response.status_code
            will_retry = (status is None or status in TRANSIENT) and attempt < max_retries
            self._record(attempts, started, t0, response, (error or f"http_{status}") if will_retry else "", error)
            if not will_retry:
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

    def _read_stream(self, response: Any, request: GenerateRequest, name: str, seen: dict[str, Any] | None = None) -> tuple[str, bool]:
        """Collect server-sent events, telling request.on_delta the reply so far. -> (text, was cut off).
        Cancelling closes the connection, so the provider stops generating (and billing) at once.
        `seen` collects the id, model, created, usage and x_groq fields the chunks carry, whichever chunk has them."""
        parts: list[str] = []
        cut = False
        try:
            for line in response.iter_lines(chunk_size=1):  # a bigger chunk would hold small events back
                self._check_cancel(request, name)
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                    choice = (chunk.get("choices") or [{}])[0] or {}
                except (ValueError, AttributeError):
                    continue
                if seen is not None:
                    for k in ("id", "model", "created"):
                        if chunk.get(k) and k not in seen:
                            seen[k] = chunk[k]
                    for k in ("usage", "x_groq"):  # the id and the usage may come in different chunks: merge, the last word wins
                        if isinstance(chunk.get(k), dict):
                            seen[k] = {**seen.get(k, {}), **chunk[k]}
                piece = (choice.get("delta") or {}).get("content") or ""
                if piece:
                    parts.append(piece)
                    if request.on_delta:
                        request.on_delta("".join(parts))
                cut = cut or choice.get("finish_reason") == "length"
        except requests.exceptions.RequestException:
            raise RuntimeError(f"{name}: stream interrupted") from None
        finally:
            response.close()
        return "".join(parts), cut

    def generate(self, request: GenerateRequest) -> GenerateResult:
        attempts: list[HttpAttempt] = []
        correlation = uuid.uuid4().hex
        try:
            return self._generate(request, attempts, correlation)
        except BaseException as e:  # Cancelled and Ctrl+C too: whatever was sent before they stopped the call is still evidence
            e.attempts = tuple(attempts)  # type: ignore[attr-defined]
            e.local_correlation_id = correlation  # type: ignore[attr-defined]
            raise

    def _generate(self, request: GenerateRequest, attempts: list[HttpAttempt], correlation: str) -> GenerateResult:
        name = f"{self.id}/{request.model}"
        started = time.monotonic()
        body = self.build_body(request)
        if request.on_delta and self.supports_stream:
            body["stream"] = True
        response = self._post(request, name, body, attempts)
        if response.status_code == 400 and self.adjust_after_400(response, body):
            if attempts:  # the 400 is not the last word: say why the next request was sent
                attempts[-1] = replace(attempts[-1], retry_reason=PARAMETER_FALLBACK)
            response = self._post(request, name, body, attempts)
        error = self.status_error(name, request.model, response)
        if request.on_first_byte and attempts:
            request.on_first_byte(attempts[-1].latency_ms)
        if error:
            raise error
        if response.status_code != 200:
            raise RuntimeError(redact(f"{name}: HTTP {response.status_code} {response.text[:120]}", (request.key,)))
        headers = getattr(response, "headers", None)
        if body.get("stream"):
            payload: dict[str, Any] = {}
            text, cut = self._read_stream(response, request, name, payload)
        else:
            payload = response.json()
            text, cut = self.extract(payload)
        in_tok, out_tok = self.extract_usage(payload)
        elapsed = time.monotonic() - started
        if cut:  # half a transcript or half an answer misleads the vote
            raise RuntimeError(f"{name}: ran out of tokens, cut-off reply ignored")
        request_id, source = self.extract_request_id(payload, headers)
        model = payload.get("model")
        provenance: dict[str, Any] = {
            "request_id": request_id,
            "request_id_source": source,
            "response_id": self.extract_response_id(payload),
            "local_correlation_id": correlation,
            "provider_model_version": clean_id(model),
            "provider_usage": numbers_only(self.usage_object(payload)),
            "provider_cost_usd": self.extract_cost(payload),
            "response_timestamp": self.extract_timestamp(payload),
            "http_status": response.status_code,
            "safe_response_metadata": safe_headers(headers) or None,
            "raw_text": text,
            "attempts": (*attempts[:-1], replace(attempts[-1], request_id=request_id or attempts[-1].request_id)) if attempts else (),
        }
        if request.raw or request.json_reply:
            return GenerateResult(name, strip_thinking(text), elapsed, in_tok, out_tok, **provenance)
        if not (text or "").strip():
            raise RuntimeError(f"{name}: empty or blocked response")
        answer = parse_answer(text)
        if not answer:
            raise RuntimeError(f"{name}: no clear final answer in the reply")
        return GenerateResult(name, answer, elapsed, in_tok, out_tok, **provenance)
