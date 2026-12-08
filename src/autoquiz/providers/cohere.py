from typing import Any

from autoquiz.providers.base import ChatProvider, GenerateRequest


class CohereProvider(ChatProvider):
    timeout = 25.0
    supports_stream = False  # Cohere's event format differs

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
        if isinstance(blocks, str):
            return blocks, data.get("finish_reason") == "MAX_TOKENS"
        text = "".join(b.get("text", "") for b in blocks if b.get("type", "text") == "text")
        return text, data.get("finish_reason") == "MAX_TOKENS"

    def usage_object(self, data: dict[str, Any]) -> Any:
        """v2 reference: `usage` with `billed_units` and `tokens`. The older chat guide still shows the same two inside `meta`."""
        return data.get("usage") or data.get("meta")

    def extract_usage(self, data: dict[str, Any]) -> tuple[int | None, int | None]:
        """Processed tokens (`tokens`), not billed units: billed units are kept apart in provider_usage."""
        usage = self.usage_object(data)
        tokens = usage.get("tokens") if isinstance(usage, dict) else None
        if not isinstance(tokens, dict):
            return None, None
        inp, out = tokens.get("input_tokens"), tokens.get("output_tokens")
        return (inp if isinstance(inp, int) else None, out if isinstance(out, int) else None)
