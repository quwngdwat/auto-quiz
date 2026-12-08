import threading
from typing import Any

from autoquiz.core.config import PROVIDERS, ollama_base
from autoquiz.core.exceptions import RateLimited
from autoquiz.providers.base import SESSION, ChatProvider, GenerateRequest

MAX_CONCURRENT_OLLAMA = 2
_OLLAMA_SLOTS = threading.BoundedSemaphore(MAX_CONCURRENT_OLLAMA)


class OllamaProvider(ChatProvider):
    timeout = 30.0
    follow_redirects = False  # a redirect could carry the screenshot to a host the user never approved
    max_retries = 0  # a local server that is down will not come back within a backoff

    def _semaphore(self) -> threading.BoundedSemaphore:
        return _OLLAMA_SLOTS

    def endpoint(self) -> str:
        if self.url == PROVIDERS["ollama"]["url"]:
            return ollama_base() + "/v1/chat/completions"
        return self.url

    def warm_up(self, model: str) -> None:
        """Load a local model into RAM; sends no content."""
        r = SESSION.post(ollama_base() + "/api/generate", json={"model": model, "keep_alive": "30m"}, timeout=180)
        r.raise_for_status()

    def build_body(self, request: GenerateRequest) -> dict[str, Any]:
        body = super().build_body(request)
        body.pop("reasoning_effort", None)
        body.setdefault("keep_alive", "30m")
        return body

    def headers(self, key: str) -> dict[str, str]:
        return {}

    def connection_error(self, name: str) -> Exception:
        return RateLimited(name, 20, "Ollama is not running, open the Ollama app")

    def timeout_error(self, name: str) -> Exception:
        return RateLimited(name, 60, "Ollama took too long (heavy model or overloaded machine)")

    def status_error(self, name: str, model: str, response: Any) -> Exception | None:
        if response.status_code == 404:
            return RateLimited(name, 300, f"{model} is not installed, run: ollama pull {model}")
        if response.status_code in (429, 401):
            return super().status_error(name, model, response)
        return None

    def extract_request_id(self, data: dict[str, Any], headers: Any) -> tuple[str | None, str | None]:
        return None, None  # a local server issues nothing a third party could check

    def extract_response_id(self, data: dict[str, Any]) -> str | None:
        return None  # Ollama's body `id` is made up by the local server; only the local correlation id is kept
