"""Adding a provider = one AIProvider subclass + one register() call."""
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
    ("groq", GroqProvider), ("gemini", GeminiProvider), ("openrouter", OpenRouterProvider),
    ("ollama", OllamaProvider), ("cohere", CohereProvider),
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
):
    """-> (name, answer or raw text, seconds)"""
    result = get(provider).generate(
        GenerateRequest(model, messages, key, raw, min_timeout, cancelled, observer, max_timeout, max_retries)
    )
    return result.name, result.text, result.seconds
