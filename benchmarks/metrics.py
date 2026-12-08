import random
from collections import defaultdict
from typing import Any

from autoquiz.engine.evaluation import apply_binning, brier, ece, fit_binning, mcnemar_p, reliability
from benchmarks.schemas.result import QuestionEvaluation


def classification_metrics(evals: list[QuestionEvaluation]) -> dict[str, Any]:
    """Compute accuracy (all & answered), coverage, precision, recall, macro-F1, micro-F1.
    Failed or unmapped answers stay in the denominator (counted as incorrect / false negative)."""
    total = len(evals)
    if total == 0:
        return {
            "total": 0,
            "answered": 0,
            "correct": 0,
            "coverage": 0.0,
            "accuracy_all": 0.0,
            "accuracy_answered": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "macro_f1": 0.0,
            "micro_f1": 0.0,
        }

    answered = sum(1 for e in evals if e.answered)
    correct = sum(1 for e in evals if e.correct)

    # For open questions, use normalized correctness classes ("__OPEN_OK__" vs unique mismatch)
    # so macro/micro metrics treat open & MC uniformly without collapsing wrong open texts into one class.
    labels = sorted({e.ground_truth for e in evals if len(e.ground_truth) <= 2})
    if not labels:
        # Pure open-ended subset: binary precision/recall/F1 on answered correctness
        tp = correct
        fp = max(0, answered - correct)
        fn = max(0, total - correct)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        return {
            "total": total,
            "answered": answered,
            "correct": correct,
            "coverage": round(answered / total, 4),
            "accuracy_all": round(correct / total, 4),
            "accuracy_answered": round(correct / answered, 4) if answered else 0.0,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "macro_f1": round(f1, 4),
            "micro_f1": round(f1, 4),
        }

    ps, rs, fs = [], [], []
    tp_sum = fp_sum = fn_sum = 0
    for c in labels:
        tp = sum(1 for e in evals if e.ground_truth == c and e.correct)
        fp = sum(1 for e in evals if e.answered and e.predicted_label == c and e.ground_truth != c)
        fn = sum(1 for e in evals if e.ground_truth == c and not e.correct)
        tp_sum += tp
        fp_sum += fp
        fn_sum += fn
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
        ps.append(p)
        rs.append(r)
        fs.append(f1)

    # Include any unanswered open questions in micro FN
    open_miss = sum(1 for e in evals if e.ground_truth not in labels and not e.correct)
    open_hit = sum(1 for e in evals if e.ground_truth not in labels and e.correct)
    open_fp = sum(1 for e in evals if e.ground_truth not in labels and e.answered and not e.correct)
    tp_sum += open_hit
    fp_sum += open_fp
    fn_sum += open_miss

    n_cls = len(labels) or 1
    micro_p = tp_sum / (tp_sum + fp_sum) if (tp_sum + fp_sum) else 0.0
    micro_r = tp_sum / (tp_sum + fn_sum) if (tp_sum + fn_sum) else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) else 0.0

    return {
        "total": total,
        "answered": answered,
        "correct": correct,
        "coverage": round(answered / total, 4),
        "accuracy_all": round(correct / total, 4),
        "accuracy_answered": round(correct / answered, 4) if answered else 0.0,
        "precision": round(sum(ps) / n_cls, 4),
        "recall": round(sum(rs) / n_cls, 4),
        "macro_f1": round(sum(fs) / n_cls, 4),
        "micro_f1": round(micro_f1, 4),
    }


def _norm_conf(c: float) -> float:
    return max(0.0, min(1.0, float(c)))


def calibration_metrics(
    test_evals: list[QuestionEvaluation],
    val_evals: list[QuestionEvaluation] | None = None,
) -> dict[str, Any]:
    """Evaluate raw confidence and validation-fitted histogram calibration on test_evals.
    Test labels NEVER train the binning table (val_evals only)."""
    scored_test = [(e, _norm_conf(e.confidence)) for e in test_evals if e.answered and e.confidence is not None]
    if not scored_test:
        return {
            "count": 0,
            "brier": None,
            "ece": None,
            "calibrated_brier": None,
            "calibrated_ece": None,
            "reliability_bins": [],
            "confidence_distribution": {},
            "calibration_source": "unavailable (strategy does not output confidence)",
        }

    confs = [c for _e, c in scored_test]
    oks = [e.correct for e, _c in scored_test]

    dist: dict[str, int] = {f"{b / 10:.1f}-{(b + 1) / 10:.1f}": 0 for b in range(10)}
    for c in confs:
        b = min(9, int(c * 10))
        dist[f"{b / 10:.1f}-{(b + 1) / 10:.1f}"] += 1

    cal_brier = cal_ece = None
    cal_source = "raw_only (no validation confidence scores)"
    if val_evals:
        scored_val = [(e, _norm_conf(e.confidence)) for e in val_evals if e.answered and e.confidence is not None]
        if scored_val:
            table = fit_binning([c for _e, c in scored_val], [e.correct for e, _c in scored_val])
            cal_confs = [apply_binning(table, c) for c in confs]
            cal_brier = round(brier(cal_confs, oks), 4)
            cal_ece = round(ece(cal_confs, oks), 4)
            cal_source = f"histogram_binning_fitted_on_validation (n={len(scored_val)})"

    bins = [{"bin": b, "mean_conf": round(mc, 4), "accuracy": round(acc, 4), "count": cnt} for b, mc, acc, cnt in reliability(confs, oks)]
    return {
        "count": len(scored_test),
        "brier": round(brier(confs, oks), 4),
        "ece": round(ece(confs, oks), 4),
        "calibrated_brier": cal_brier,
        "calibrated_ece": cal_ece,
        "reliability_bins": bins,
        "confidence_distribution": dist,
        "calibration_source": cal_source,
    }


def group_breakdown(evals: list[QuestionEvaluation], key_fn) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[QuestionEvaluation]] = defaultdict(list)
    for e in evals:
        groups[str(key_fn(e))].append(e)
    return {k: classification_metrics(v) for k, v in sorted(groups.items())}


def model_breakdown(evals: list[QuestionEvaluation]) -> dict[str, dict[str, Any]]:
    per: dict[str, dict[str, Any]] = {}
    for e in evals:
        for r in e.model_responses:
            slot = per.setdefault(r.model, {"calls": 0, "errors": 0, "timeouts": 0, "latencies": []})
            slot["calls"] += 1
            if r.error:
                slot["errors"] += 1
            if r.timed_out:
                slot["timeouts"] += 1
            slot["latencies"].append(r.latency_s)
    out: dict[str, dict[str, Any]] = {}
    for m, s in sorted(per.items()):
        lats = s["latencies"]
        out[m] = {
            "calls": s["calls"],
            "errors": s["errors"],
            "timeouts": s["timeouts"],
            "mean_latency_s": round(sum(lats) / len(lats), 4) if lats else 0.0,
        }
    return out


def bootstrap_accuracy_diff(
    baseline: list[QuestionEvaluation],
    target: list[QuestionEvaluation],
    seed: int = 42,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Paired statistical comparison (McNemar p-value + bootstrap 95% CI on accuracy difference)."""
    base_map = {e.question_id: e.correct for e in baseline}
    targ_map = {e.question_id: e.correct for e in target}
    common_ids = sorted(set(base_map) & set(targ_map))
    if not common_ids:
        return {"paired_n": 0, "delta": None, "ci_95": None, "mcnemar_p": None}
    if len(common_ids) != len(baseline) or len(common_ids) != len(target):
        raise ValueError("Paired evaluation mismatch: strategies did not evaluate identical question IDs.")

    b_ok = [base_map[qid] for qid in common_ids]
    t_ok = [targ_map[qid] for qid in common_ids]
    n = len(common_ids)
    delta = (sum(t_ok) - sum(b_ok)) / n

    rng = random.Random(seed)  # nosec B311 - deterministic statistical bootstrap
    diffs = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        diffs.append((sum(t_ok[i] for i in idxs) - sum(b_ok[i] for i in idxs)) / n)
    diffs.sort()
    lo = diffs[max(0, int(0.025 * n_boot))]
    hi = diffs[min(n_boot - 1, int(0.975 * n_boot))]

    return {
        "paired_n": n,
        "accuracy_delta": round(delta, 4),
        "ci_95": [round(lo, 4), round(hi, 4)],
        "mcnemar_p": round(mcnemar_p(t_ok, b_ok), 4),
    }


def bootstrap_accuracy_ci(evals: list[QuestionEvaluation], seed: int = 42, n_boot: int = 1000) -> list[float] | None:
    """Percentile bootstrap 95% CI of accuracy over questions (failed answers count as wrong). None when there is nothing to resample."""
    ok = [e.correct for e in evals]
    n = len(ok)
    if n == 0:
        return None
    rng = random.Random(seed)  # nosec B311 - deterministic statistical bootstrap
    accs = sorted(sum(ok[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return [round(accs[int(0.025 * n_boot)], 4), round(accs[min(n_boot - 1, int(0.975 * n_boot))], 4)]


def paired_report(base: list[QuestionEvaluation], target: list[QuestionEvaluation], seed: int = 42) -> dict[str, Any]:
    """Overall paired comparison plus the accuracy difference per category (n per category is small: read with care)."""
    if sorted(e.question_id for e in base) != sorted(e.question_id for e in target):
        return {}
    out = bootstrap_accuracy_diff(base, target, seed=seed)
    b = {e.question_id: e for e in base}
    per: dict[str, dict[str, Any]] = {}
    for e in target:
        row = per.setdefault(e.category, {"n": 0, "base_correct": 0, "target_correct": 0})
        row["n"] += 1
        row["base_correct"] += b[e.question_id].correct
        row["target_correct"] += e.correct
    out["by_category"] = {c: {**r, "delta": round((r["target_correct"] - r["base_correct"]) / r["n"], 4)} for c, r in sorted(per.items())}
    return out
