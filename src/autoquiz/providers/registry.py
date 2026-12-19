"""Adding a provider = one AIProvider subclass + one register() call."""

import asyncio

from autoquiz.core.config import PROVIDERS
from autoquiz.providers.base import AIProvider, GenerateRequest
from autoquiz.providers.cohere import CohereProvider
from autoquiz.providers.gemini import GeminiProvider
from autoquiz.providers.groq import GroqProvider
from autoquiz.providers.ollama import OllamaProvider
from autoquiz.providers.openrouter import OpenRouterProvider

_REGISTRY: dict[str, AIProvider] = {}


def register(provider_id: str, provider: AIProvider) -> None:
    _REGISTRY[provider_id] = provider


def get(provider_id: str) -> AIProvider:
    return _REGISTRY[provider_id]


for _id, _cls in (
    ("groq", GroqProvider),
    ("gemini", GeminiProvider),
    ("openrouter", OpenRouterProvider),
    ("ollama", OllamaProvider),
    ("cohere", CohereProvider),
):
    register(_id, _cls(_id, PROVIDERS[_id]["url"]))


def call_llm(
    provider,
    key,
    model,
    messages,
    raw=False,
    min_timeout=0,
    cancelled=None,
    observer=None,
    max_timeout=None,
    max_retries=None,
    json_reply=False,
    on_delta=None,
    on_first_byte=None,
    effort=None,
):
    """-> (name, answer or raw text, seconds)"""
    result = get(provider).generate(
        GenerateRequest(
            model,
            messages,
            key,
            raw,
            min_timeout,
            cancelled,
            observer,
            max_timeout,
            max_retries,
            json_reply,
            on_delta,
            on_first_byte=on_first_byte,
            effort=effort,
        )
    )
    return result.name, result.text, result.seconds


async def acall_llm(provider, key, model, messages, **kwargs):
    """call_llm without blocking the event loop. Cancelling the task stops the wait at once; pass `cancelled=`
    so retries, backoff and streams stop too (a non-streaming request already on the wire still finishes in its thread)."""
    return await asyncio.to_thread(call_llm, provider, key, model, messages, **kwargs)


def warm_allowed_providers(
    allowed: set[str] | list[str] | tuple[str, ...],
    keys: dict[str, str],
    *,
    providers: tuple[str, ...] = ("groq", "gemini", "openrouter", "cohere"),
    get_provider=get,
    stop: object | None = None,
) -> list[str]:
    """Send content-free HEAD health checks only to allowed cloud providers with a key.
    Never warms disallowed providers and stops immediately if `stop.is_set()` becomes True."""
    warmed: list[str] = []
    allowed_set = set(allowed)
    is_set = getattr(stop, "is_set", None)
    for pid in providers:
        if callable(is_set) and is_set():
            break
        if pid not in allowed_set or not keys.get(pid):
            continue
        try:
            get_provider(pid).health_check(keys[pid])
            warmed.append(pid)
        except Exception:
            pass
    return warmed
