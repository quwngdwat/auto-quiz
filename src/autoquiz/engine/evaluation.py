"""Offline comparison of aggregation methods. Everything fitted is fitted on the validation split only."""
import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from autoquiz.engine.voting import wt

CHOICES = (1, 2, 3, 4)
BINS = 10


@dataclass(frozen=True)
class Item:
    qid: str
    split: str  # "validation" or "test"
    answer: int


@dataclass(frozen=True)
class Response:
    choice: int | None  # None: error, refusal or unreadable reply
    latency: float
    cost: float = 0.0


@dataclass(frozen=True)
class Decision:
    choice: int | None  # None: abstained
    confidence: float  # 0..1, share of the vote (or calibrated)


Responses = Mapping[str, Mapping[str, Response]]  # model -> qid -> response


def _decide(votes: Mapping[str, int], weight: Callable[[str], float]) -> Decision:
    score: dict[int, float] = {}
    for model, choice in votes.items():
        score[choice] = score.get(choice, 0.0) + weight(model)
    total = sum(score.values())
    if not score or total <= 0:
        return Decision(None, 0.0)
    best = max(sorted(score), key=lambda c: score[c])  # ties: lowest choice number, deterministic
    return Decision(best, score[best] / total)


def votes_for(responses: Responses, qid: str) -> dict[str, int]:
    out = {}
    for model, rows in responses.items():
        r = rows.get(qid)
        if r and r.choice is not None:
            out[model] = r.choice
    return out


def model_accuracy(items: Sequence[Item], rows: Mapping[str, Response]) -> float:
    """Laplace-smoothed, so a small sample never yields 0 or 1."""
    good = sum(1 for i in items if i.qid in rows and rows[i.qid].choice == i.answer)
    return (good + 1) / (len(items) + 2)


def log_odds_weights(items: Sequence[Item], responses: Responses) -> dict[str, float]:
    k = len(CHOICES)
    out = {}
    for model, rows in responses.items():
        p = model_accuracy(items, rows)
        out[model] = max(0.01, math.log(p * (k - 1) / (1 - p)))
    return out


def fit_binning(confidences: Sequence[float], correct: Sequence[bool]) -> list[float]:
    """Histogram binning with one pseudo-observation at the bin centre."""
    hits = [0.0] * BINS
    count = [0] * BINS
    for c, ok in zip(confidences, correct, strict=True):
        b = min(BINS - 1, int(c * BINS))
        hits[b] += float(ok)
        count[b] += 1
    return [(hits[b] + (b + 0.5) / BINS) / (count[b] + 1) for b in range(BINS)]


def apply_binning(table: Sequence[float], confidence: float) -> float:
    return table[min(BINS - 1, int(confidence * BINS))]


def choose_threshold(decisions: Sequence[Decision], answers: Sequence[int], target: float = 0.9) -> float:
    """Lowest confidence threshold whose answered validation questions reach the target accuracy."""
    for t in sorted({d.confidence for d in decisions}):
        kept = [(d, a) for d, a in zip(decisions, answers, strict=True) if d.confidence >= t]
        if kept and sum(d.choice == a for d, a in kept) / len(kept) >= target:
            return t
    return 1.01  # the target is unreachable: abstain on everything and say so


def ece(confidences: Sequence[float], correct: Sequence[bool]) -> float:
    n = len(confidences)
    return sum(row[3] / n * abs(row[1] - row[2]) for row in reliability(confidences, correct)) if n else 0.0


def reliability(confidences: Sequence[float], correct: Sequence[bool]) -> list[tuple[str, float, float, int]]:
    """Rows of a reliability diagram: (bin, mean confidence, accuracy, count)."""
    out = []
    for b in range(BINS):
        rows = [(c, ok) for c, ok in zip(confidences, correct, strict=True) if min(BINS - 1, int(c * BINS)) == b]
        if rows:
            out.append((f"{b / BINS:.1f}-{(b + 1) / BINS:.1f}", sum(c for c, _ in rows) / len(rows),
                        sum(ok for _, ok in rows) / len(rows), len(rows)))
    return out


def brier(confidences: Sequence[float], correct: Sequence[bool]) -> float:
    """Top-label Brier score."""
    n = len(confidences)
    return sum((c - ok) ** 2 for c, ok in zip(confidences, correct, strict=True)) / n if n else 0.0


def macro_prf(predicted: Sequence[int | None], answers: Sequence[int]) -> tuple[float, float, float]:
    """Macro average over choice positions; an abstention is a miss for recall."""
    ps, rs, fs = [], [], []
    pairs = list(zip(predicted, answers, strict=True))
    for c in CHOICES:
        tp = sum(p == c and a == c for p, a in pairs)
        fp = sum(p == c and a != c for p, a in pairs)
        fn = sum(p != c and a == c for p, a in pairs)
        if tp + fp + fn == 0:
            continue
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        ps.append(p)
        rs.append(r)
        fs.append(2 * p * r / (p + r) if p + r else 0.0)
    n = len(ps) or 1
    return sum(ps) / n, sum(rs) / n, sum(fs) / n


def mcnemar_p(a_correct: Sequence[bool], b_correct: Sequence[bool]) -> float:
    """Exact two-sided McNemar test on paired outcomes."""
    only_a = sum(x and not y for x, y in zip(a_correct, b_correct, strict=True))
    only_b = sum(y and not x for x, y in zip(a_correct, b_correct, strict=True))
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2**n
    return min(1.0, 2 * tail)


def summarize(items: Sequence[Item], decisions: Sequence[Decision], latency: Sequence[float],
              cost: Sequence[float]) -> dict[str, float]:
    n = len(items)
    answers = [i.answer for i in items]
    correct = [d.choice == a for d, a in zip(decisions, answers, strict=True)]
    answered = [(d, ok) for d, ok in zip(decisions, correct, strict=True) if d.choice is not None]
    conf, oks = [d.confidence for d, _ in answered], [ok for _, ok in answered]
    precision, recall, f1 = macro_prf([d.choice for d in decisions], answers)
    return {
        "n": n,
        "accuracy": sum(correct) / n,
        "accuracy_when_answered": sum(oks) / len(oks) if oks else 0.0,
        "abstention_rate": 1 - len(answered) / n,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "latency": sum(latency) / n,
        "cost": sum(cost) / n,
        "brier": brier(conf, oks),
        "ece": ece(conf, oks),
    }


def agreement_rate(items: Sequence[Item], responses: Responses) -> float:
    """Mean share of answering models that chose the most common answer."""
    shares = []
    for item in items:
        votes = votes_for(responses, item.qid)
        if votes:
            shares.append(Counter(votes.values()).most_common(1)[0][1] / len(votes))
    return sum(shares) / len(shares) if shares else 0.0


def compare(items: Sequence[Item], responses: Responses, target: float = 0.9) -> dict:
    validation = [i for i in items if i.split == "validation"]
    test = [i for i in items if i.split == "test"]
    if not validation or not test:
        raise ValueError("both a validation and a test split are required")

    learned = log_odds_weights(validation, responses)

    def run(split: Sequence[Item], weight: Callable[[str], float]) -> list[Decision]:
        return [_decide(votes_for(responses, i.qid), weight) for i in split]

    fitted = run(validation, lambda m: learned[m])
    table = fit_binning([d.confidence for d in fitted],
                        [d.choice == i.answer for d, i in zip(fitted, validation, strict=True)])

    def calibrate(ds: Sequence[Decision]) -> list[Decision]:
        return [Decision(d.choice, apply_binning(table, d.confidence) if d.choice else 0.0) for d in ds]

    base_validation = run(validation, wt)
    threshold = choose_threshold(base_validation, [i.answer for i in validation], target)

    methods: dict[str, list[Decision]] = {}
    for model in sorted(responses):
        rows = responses[model]
        p = model_accuracy(validation, rows)
        methods[f"single: {model}"] = [
            Decision(rows[i.qid].choice, p) if i.qid in rows and rows[i.qid].choice else Decision(None, 0.0)
            for i in test
        ]
    methods["majority voting"] = run(test, lambda m: 1.0)
    methods["weighted voting"] = run(test, wt)
    methods["weighted + calibration"] = calibrate(run(test, lambda m: learned[m]))
    methods["weighted + abstention"] = [
        d if d.confidence >= threshold else Decision(None, d.confidence) for d in run(test, wt)
    ]

    # the best single model is picked on validation, never on test
    best = max(sorted(responses), key=lambda m: model_accuracy(validation, responses[m]))
    best_ok = [d.choice == i.answer for d, i in zip(methods[f"single: {best}"], test, strict=True)]

    results = {}
    for name, decisions in methods.items():
        models = [name.removeprefix("single: ")] if name.startswith("single: ") else list(responses)
        rows_for = [[responses[m][i.qid] for m in models if i.qid in responses[m]] for i in test]
        stats = summarize(test, decisions, [max((r.latency for r in rs), default=0.0) for rs in rows_for],
                          [sum(r.cost for r in rs) for rs in rows_for])
        ok = [d.choice == i.answer for d, i in zip(decisions, test, strict=True)]
        stats["mcnemar_p_vs_best_single"] = mcnemar_p(ok, best_ok)
        results[name] = stats

    cal = methods["weighted + calibration"]
    answered = [(d, i) for d, i in zip(cal, test, strict=True) if d.choice]
    return {
        "results": results,
        "best_single_on_validation": best,
        "agreement_rate": agreement_rate(test, responses),
        "abstention_threshold": threshold,
        "learned_weights": learned,
        "reliability": reliability([d.confidence for d, _ in answered], [d.choice == i.answer for d, i in answered]),
    }


def to_markdown(report: dict) -> str:
    out = ["| Method | Accuracy | When answered | Abstain | Precision | Recall | F1 | Brier | ECE "
           "| Latency s | Cost | p vs best single |", "|" + "---|" * 12]
    for name, s in report["results"].items():
        out.append(
            f"| {name} | {s['accuracy']:.1%} | {s['accuracy_when_answered']:.1%} | {s['abstention_rate']:.1%} "
            f"| {s['precision']:.1%} | {s['recall']:.1%} | {s['f1']:.1%} | {s['brier']:.3f} | {s['ece']:.3f} "
            f"| {s['latency']:.2f} | {s['cost']:.5f} | {s['mcnemar_p_vs_best_single']:.3f} |"
        )
    out += ["", f"Test questions: {next(iter(report['results'].values()))['n']}",
            f"Best single model (chosen on validation): {report['best_single_on_validation']}",
            f"Agreement rate: {report['agreement_rate']:.1%}",
            f"Abstention threshold (from validation): {report['abstention_threshold']:.3f}", "",
            "Reliability (calibrated voting)", "", "| Confidence | Mean | Accuracy | Count |", "|---|---|---|---|"]
    out += [f"| {b} | {c:.2f} | {a:.2f} | {n} |" for b, c, a, n in report["reliability"]]
    return "\n".join(out) + "\n"
