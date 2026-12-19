from typing import Any

from autoquiz.providers.base import ChatProvider, GenerateRequest


class GeminiProvider(ChatProvider):
    def __init__(self, provider_id: str, url: str):
        super().__init__(provider_id, url)
        self._minimal_rejected = False

    def build_body(self, request: GenerateRequest) -> dict[str, Any]:
        body = super().build_body(request)
        del body["temperature"]  # Gemini 3.x: Google says to keep the default sampling settings
        body["reasoning_effort"] = "medium"
        body["max_tokens"] = 4096
        if request.raw:
            body["reasoning_effort"] = "low" if self._minimal_rejected else "minimal"
        if request.effort is not None:
            eff = "low" if (request.effort == "minimal" and self._minimal_rejected) else request.effort
            body["reasoning_effort"] = eff
            if eff in ("none", "minimal", "low"):
                body["max_tokens"] = min(body["max_tokens"], 512)
        return body

    def adjust_after_400(self, response: Any, body: dict[str, Any]) -> bool:
        if body.get("reasoning_effort") != "minimal":
            return False
        self._minimal_rejected = True
        body["reasoning_effort"] = "low"
        return True
