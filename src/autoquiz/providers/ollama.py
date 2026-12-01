from typing import Any

from autoquiz.core.config import OLLAMA_BASE
from autoquiz.core.exceptions import RateLimited
from autoquiz.providers.base import SESSION, ChatProvider, GenerateRequest


class OllamaProvider(ChatProvider):
    timeout = 120.0
    max_retries = 0  # a local server that is down will not come back within a backoff

    def warm_up(self, model: str) -> None:
        """Load a local model into RAM; sends no content."""
        SESSION.post(OLLAMA_BASE + "/api/generate", json={"model": model, "keep_alive": "30m"}, timeout=180)

    def build_body(self, request: GenerateRequest) -> dict[str, Any]:
        body = super().build_body(request)
        body.pop("reasoning_effort", None)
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
