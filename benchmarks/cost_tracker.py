import json
from pathlib import Path
from typing import Any

from benchmarks.schemas.result import QuestionEvaluation

DEFAULT_PRICING_PATH = Path(__file__).parent / "pricing.json"


def load_pricing(path: str | Path | None = None) -> dict[str, Any]:
    target = Path(path) if path else DEFAULT_PRICING_PATH
    with open(target, encoding="utf-8") as f:
        data = json.load(f)
    return dict(data)


def compute_request_cost(
    model_name: str,
    input_tokens: int | None,
    output_tokens: int | None,
    pricing: dict[str, Any],
) -> float | None:
    """Return USD cost or None ('unknown') if usage or non-null rate is unavailable."""
    if input_tokens is None or output_tokens is None:
        return None
    models = pricing.get("models") or {}
    rates = models.get(model_name)
    if not isinstance(rates, dict):
        return None
    in_rate = rates.get("input_per_1m")
    out_rate = rates.get("output_per_1m")
    if in_rate is None or out_rate is None:
        return None
    return (input_tokens * float(in_rate) + output_tokens * float(out_rate)) / 1_000_000.0


def aggregate_costs(evals: list[QuestionEvaluation]) -> dict[str, Any]:
    n = len(evals)
    if n == 0:
        return {
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
            "total_cost_usd": None,
            "known_cost_usd": None,
            "cost_per_question_usd": None,
            "cost_per_correct_answer_usd": None,
            "unknown_cost_questions": 0,
        }

    known_in = [e.input_tokens for e in evals if e.input_tokens is not None]
    known_out = [e.output_tokens for e in evals if e.output_tokens is not None]
    in_sum = sum(known_in) if len(known_in) == n else None
    out_sum = sum(known_out) if len(known_out) == n else None
    tot_sum = (in_sum + out_sum) if (in_sum is not None and out_sum is not None) else None

    known_costs = [e.cost_usd for e in evals if e.cost_usd is not None]
    unknown_q = n - len(known_costs)
    known_total = round(sum(known_costs), 8) if known_costs else None
    full_total = known_total if unknown_q == 0 and known_total is not None else None
    correct_n = sum(1 for e in evals if e.correct)

    return {
        "input_tokens": in_sum,
        "output_tokens": out_sum,
        "total_tokens": tot_sum,
        "known_input_tokens": sum(known_in) if known_in else None,
        "known_output_tokens": sum(known_out) if known_out else None,
        "total_cost_usd": full_total,
        "known_cost_usd": known_total,
        "cost_per_question_usd": round(full_total / n, 8) if full_total is not None else None,
        "cost_per_correct_answer_usd": (
            round(full_total / correct_n, 8) if (full_total is not None and correct_n > 0) else None
        ),
        "unknown_cost_questions": unknown_q,
    }
