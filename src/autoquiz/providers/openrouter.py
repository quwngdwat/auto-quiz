from typing import Any

from autoquiz.providers.base import ChatProvider


class OpenRouterProvider(ChatProvider):
    """OpenAI-compatible endpoint. The body `id` is the generation id that GET /api/v1/generation?id= accepts."""

    def extract_cost(self, data: dict[str, Any]) -> float | None:
        """`usage.cost` is the amount OpenRouter charged for this request, as reported (0 for a free model is a real value)."""
        cost = (data.get("usage") or {}).get("cost") if isinstance(data.get("usage"), dict) else None
        return float(cost) if isinstance(cost, int | float) and not isinstance(cost, bool) and cost >= 0 else None
