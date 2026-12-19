from typing import Any

from autoquiz.core.config import QWEN_EFFORT
from autoquiz.providers.base import ChatProvider, GenerateRequest, clean_id, header_request_id


class GroqProvider(ChatProvider):
    def build_body(self, request: GenerateRequest) -> dict[str, Any]:
        body = super().build_body(request)
        if request.model.startswith("qwen/"):
            body["reasoning_format"] = "hidden"
            body["reasoning_effort"] = "none" if request.raw else QWEN_EFFORT
            body["temperature"] = 0 if request.raw else 0.6  # copying text must not be creative
            body["max_tokens"] = 3000 if request.raw else 6000
            if request.effort is not None:
                body["reasoning_effort"] = request.effort
                if request.effort in ("none", "minimal", "low"):
                    body["max_tokens"] = min(body["max_tokens"], 512)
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

    def usage_object(self, data: dict[str, Any]) -> Any:
        return data.get("usage") or (data.get("x_groq") or {}).get("usage")  # chunks of a stream carry it under x_groq

    def extract_usage(self, data: dict[str, Any]) -> tuple[int | None, int | None]:
        usage = self.usage_object(data)
        if not isinstance(usage, dict):
            return None, None
        inp, out = usage.get("prompt_tokens"), usage.get("completion_tokens")
        return (inp if isinstance(inp, int) else None, out if isinstance(out, int) else None)

    def extract_request_id(self, data: dict[str, Any], headers: Any) -> tuple[str | None, str | None]:
        """Groq documents `x_groq.id` in the body (non-streaming). No request-id header is documented; one is used only if present."""
        x = data.get("x_groq")
        rid = clean_id(x.get("id")) if isinstance(x, dict) else None
        return (rid, "body:x_groq.id") if rid else header_request_id(headers)
