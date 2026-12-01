import statistics
from typing import Any

from benchmarks.schemas.result import QuestionEvaluation


def percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = k - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def summarize_latencies(evals: list[QuestionEvaluation]) -> dict[str, Any]:
    if not evals:
        return {
            "mean_s": 0.0,
            "median_s": 0.0,
            "p95_s": 0.0,
            "min_s": 0.0,
            "max_s": 0.0,
            "requests_per_question": 0.0,
            "timeout_rate": 0.0,
            "error_rate": 0.0,
        }
    lats = sorted(e.latency_s for e in evals)
    total_reqs = sum(e.requests_count for e in evals)
    total_timeouts = sum(e.timeout_count for e in evals)
    total_errors = sum(e.error_count for e in evals)
    return {
        "mean_s": round(statistics.mean(lats), 4),
        "median_s": round(statistics.median(lats), 4),
        "p95_s": round(percentile(lats, 95.0), 4),
        "min_s": round(lats[0], 4),
        "max_s": round(lats[-1], 4),
        "requests_per_question": round(total_reqs / len(evals), 3),
        "timeout_rate": round(total_timeouts / total_reqs, 4) if total_reqs else 0.0,
        "error_rate": round(total_errors / total_reqs, 4) if total_reqs else 0.0,
    }
