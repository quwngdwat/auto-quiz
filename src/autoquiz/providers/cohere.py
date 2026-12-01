from typing import Any

from autoquiz.providers.base import ChatProvider, GenerateRequest


class CohereProvider(ChatProvider):
    timeout = 25.0

    def build_body(self, request: GenerateRequest) -> dict[str, Any]:
        messages = []
        for message in request.messages:
            content = message["content"]
            if isinstance(content, list):
                content = "\n".join(x.get("text", "") for x in content if x.get("type") == "text")
            messages.append({"role": message["role"], "content": content})
        return {"model": request.model, "messages": messages, "temperature": 0, "max_tokens": 2048}

    def extract(self, data: dict[str, Any]) -> tuple[str, bool]:
        blocks = (data.get("message") or {}).get("content") or []
        text = "".join(b.get("text", "") for b in blocks if b.get("type", "text") == "text")
        return text, data.get("finish_reason") == "MAX_TOKENS"
