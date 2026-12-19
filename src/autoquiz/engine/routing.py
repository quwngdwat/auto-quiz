"""LAT-5 routing helpers: domain-aware effort for fast/prelim paths and latency-based target ranking."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TypeVar

from autoquiz.engine.domain import classify_domain

T = TypeVar("T", bound=tuple[str, str, str])

_HEAVY_RE = re.compile(
    r"(?i)(?:\\frac|\\sqrt|\^|_|[{}();]{2,}|\bflow\s?chart\b|\bdiagram\b|\bsơ đồ\b|\blưu đồ\b|\bdef\s+\w+\(|\bfor\s+\w+\s+in\b)"
)


def effort_for_question(text: str, default_effort: str | None = "low") -> str | None:
    """Choose reasoning effort for fast/prelim paths based on question domain and complexity.
    Never used to lower effort on the final Accurate/Max voting path."""
    if not text or default_effort is None:
        return default_effort
    domain = classify_domain(text)
    if domain in ("mathematics", "programming") or _HEAVY_RE.search(text):
        return "high"
    return default_effort


def _target_stats(
    target: tuple[str, str, str],
    metrics_data: dict[str, dict[str, float]],
    *,
    min_samples: int,
) -> tuple[bool, float, float]:
    """-> (has_enough_data, avg_seconds, timeout_rate)."""
    name = f"{target[0]}/{target[1]}"
    row = metrics_data.get(name) or {}
    ok = float(row.get("ok", 0.0))
    fail = float(row.get("fail", 0.0))
    timeout = float(row.get("timeout", 0.0))
    total = ok + fail + timeout
    if total < min_samples:
        return False, 0.0, 0.0
    avg_s = (float(row.get("seconds", 0.0)) / ok) if ok > 0 else float("inf")
    to_rate = timeout / total if total > 0 else 0.0
    return True, avg_s, to_rate


def rank_targets_by_latency(
    targets: Sequence[T],
    metrics_data: dict[str, dict[str, float]] | None,
    *,
    slow_timeout_rate: float = 0.5,
    min_samples: int = 3,
    drop_unhealthy: bool = True,
) -> list[T]:
    """Order targets fastest-first using historical Metrics counters (no data -> preserve original order).
    Targets whose timeout rate >= `slow_timeout_rate` are dropped when at least one healthy target remains."""
    if not targets or not metrics_data:
        return list(targets)
    healthy: list[tuple[tuple[int, float, int], T]] = []
    unhealthy: list[tuple[int, T]] = []
    has_any_stats = False
    for idx, t in enumerate(targets):
        enough, avg_s, to_rate = _target_stats(t, metrics_data, min_samples=min_samples)
        if enough:
            has_any_stats = True
        if enough and to_rate >= slow_timeout_rate:
            unhealthy.append((idx, t))
        else:
            # Known-fast targets sort before unknown; ties preserve original order.
            key = (0, avg_s, idx) if enough else (1, 0.0, idx)
            healthy.append((key, t))
    if not has_any_stats:
        return list(targets)
    healthy.sort(key=lambda item: item[0])
    out = [t for _k, t in healthy]
    if not out or not drop_unhealthy:
        out.extend(t for _i, t in unhealthy)
    return out
