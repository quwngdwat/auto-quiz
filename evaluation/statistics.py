"""Metric definitions, written from the documented formulas (docs/RESEARCH_METHODOLOGY.md). Standard library only."""

import math
import random
import statistics as st
from collections.abc import Sequence
from typing import Any


def accuracy(correct: Sequence[bool]) -> float:
    return sum(correct) / len(correct) if correct else 0.0


def bootstrap_accuracy_ci(correct: Sequence[bool], seed: int, n_boot: int = 1000) -> list[float] | None:
    """Percentile bootstrap, 95%: resample the questions with replacement, take the 2.5th and 97.5th percentile of accuracy."""
    n = len(correct)
    if n == 0:
        return None
    rng = random.Random(seed)  # nosec B311 - a fixed seed makes the interval reproducible, it is not a secret
    accs = sorted(sum(correct[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return [round(accs[int(0.025 * n_boot)], 4), round(accs[min(n_boot - 1, int(0.975 * n_boot))], 4)]


def mcnemar_exact(target: Sequence[bool], base: Sequence[bool]) -> float:
    """Exact two-sided McNemar test on the questions where exactly one of the two was right."""
    only_t = sum(t and not b for t, b in zip(target, base, strict=True))
    only_b = sum(b and not t for t, b in zip(target, base, strict=True))
    n = only_t + only_b
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(only_t, only_b) + 1)) / 2**n)


def paired_comparison(base: Sequence[bool], target: Sequence[bool], seed: int, n_boot: int = 1000) -> dict[str, Any]:
    """Accuracy difference (target - base), its paired percentile bootstrap interval and the McNemar p-value."""
    n = len(base)
    rng = random.Random(seed)  # nosec B311
    diffs = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append((sum(target[i] for i in idx) - sum(base[i] for i in idx)) / n)
    diffs.sort()
    return {
        "paired_n": n,
        "accuracy_delta": round((sum(target) - sum(base)) / n, 4),
        "ci_95": [round(diffs[max(0, int(0.025 * n_boot))], 4), round(diffs[min(n_boot - 1, int(0.975 * n_boot))], 4)],
        "mcnemar_p": round(mcnemar_exact(target, base), 4),
    }


def percentile(sorted_values: Sequence[float], pct: float) -> float:
    """Linear interpolation between closest ranks."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    k = (len(sorted_values) - 1) * pct / 100.0
    lo = int(k)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] * (1.0 - (k - lo)) + sorted_values[hi] * (k - lo)


def latency_summary(latencies: Sequence[float]) -> dict[str, float]:
    vals = sorted(latencies)
    return (
        {
            "mean_s": round(st.mean(vals), 4),
            "median_s": round(st.median(vals), 4),
            "p95_s": round(percentile(vals, 95.0), 4),
            "min_s": round(vals[0], 4),
            "max_s": round(vals[-1], 4),
        }
        if vals
        else {}
    )


def classification(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    """rows: {"truth": str, "pred": str|None, "answered": bool, "correct": bool}. Multiple-choice truths are 1-2 characters long
    ("A".."F"); every other truth is an open answer scored only as right or wrong. Unanswered or wrong stays in the denominator."""
    total = len(rows)
    if total == 0:
        return {}
    answered = sum(r["answered"] for r in rows)
    correct = sum(r["correct"] for r in rows)
    labels = sorted({r["truth"] for r in rows if len(r["truth"]) <= 2})
    base = {
        "coverage": round(answered / total, 4),
        "accuracy_all": round(correct / total, 4),
        "accuracy_answered": round(correct / answered, 4) if answered else 0.0,
    }
    if not labels:  # only open answers
        prec = correct / answered if answered else 0.0
        rec = correct / total
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        return {**base, "precision": round(prec, 4), "recall": round(rec, 4), "macro_f1": round(f1, 4), "micro_f1": round(f1, 4)}
    ps, rs, fs, tp_s, fp_s, fn_s = [], [], [], 0, 0, 0
    for c in labels:
        tp = sum(r["truth"] == c and r["correct"] for r in rows)
        fp = sum(r["answered"] and r["pred"] == c and r["truth"] != c for r in rows)
        fn = sum(r["truth"] == c and not r["correct"] for r in rows)
        p, rc = (tp / (tp + fp) if tp + fp else 0.0), (tp / (tp + fn) if tp + fn else 0.0)
        ps.append(p)
        rs.append(rc)
        fs.append(2 * p * rc / (p + rc) if p + rc else 0.0)
        tp_s, fp_s, fn_s = tp_s + tp, fp_s + fp, fn_s + fn
    open_rows = [r for r in rows if r["truth"] not in labels]
    tp_s += sum(r["correct"] for r in open_rows)
    fp_s += sum(r["answered"] and not r["correct"] for r in open_rows)
    fn_s += sum(not r["correct"] for r in open_rows)
    mp, mr = (tp_s / (tp_s + fp_s) if tp_s + fp_s else 0.0), (tp_s / (tp_s + fn_s) if tp_s + fn_s else 0.0)
    n = len(labels)
    return {
        **base,
        "precision": round(sum(ps) / n, 4),
        "recall": round(sum(rs) / n, 4),
        "macro_f1": round(sum(fs) / n, 4),
        "micro_f1": round(2 * mp * mr / (mp + mr) if mp + mr else 0.0, 4),
    }


def brier_ece(confidences: Sequence[float], correct: Sequence[bool], bins: int = 10) -> tuple[float, float]:
    """Top-label Brier score and expected calibration error with equal-width bins."""
    n = len(confidences)
    brier = sum((c - ok) ** 2 for c, ok in zip(confidences, correct, strict=True)) / n
    ece = 0.0
    for b in range(bins):
        rows = [(c, ok) for c, ok in zip(confidences, correct, strict=True) if min(bins - 1, int(c * bins)) == b]
        if rows:
            ece += len(rows) / n * abs(sum(c for c, _ in rows) / len(rows) - sum(ok for _, ok in rows) / len(rows))
    return brier, ece
