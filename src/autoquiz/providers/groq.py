from typing import Any

from autoquiz.core.config import QWEN_EFFORT
from autoquiz.providers.base import ChatProvider, GenerateRequest


class GroqProvider(ChatProvider):
    def build_body(self, request: GenerateRequest) -> dict[str, Any]:
        body = super().build_body(request)
        if request.model.startswith("qwen/"):
            body["reasoning_format"] = "hidden"
            body["reasoning_effort"] = "none" if request.raw else QWEN_EFFORT
            body["temperature"] = 0 if request.raw else 0.6  # copying text must not be creative
            body["max_tokens"] = 3000 if request.raw else 6000
        return body

    def timeout_for(self, request: GenerateRequest) -> float:
        slow = request.model.startswith("qwen/") and not request.raw
        t = max(30.0 if slow else self.timeout, request.min_timeout)
        if request.max_timeout is not None:
            t = min(t, request.max_timeout)
        return max(0.5, t)

    def adjust_after_400(self, response: Any, body: dict[str, Any]) -> bool:
        if not body.get("model", "").startswith("qwen/") or "reasoning" not in response.text.lower():
            return False
        body.pop("reasoning_effort", None)
        body.pop("reasoning_format", None)
        return True
