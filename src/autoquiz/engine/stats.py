from autoquiz.core.config import WEIGHTS_LOCAL
from autoquiz.engine.normalization import OPTION_RE, same_answer
from autoquiz.engine.voting import DYN_MULT


def agrees(row, name):
    """Did this model vote for the final answer? Uses the stored vote keys when available."""
    keys = row.get("keys") or {}
    if name in keys and row.get("final_key") is not None:
        return keys[name] == row["final_key"]
    return same_answer((row.get("answers") or {}).get(name), row.get("final") or "")

def load_dynamic_weights(rows, min_samples=8):
    """Adjust voting multipliers from graded history.

    Limitation: grading is binary (Correct/Wrong). When the final answer is marked Wrong,
    models that voted for it are penalized, while disagreeing models receive neither credit
    nor penalty because the true answer is not recorded.
    """
    DYN_MULT.clear()
    per = {}
    for r in rows:
        if "correct" not in r:
            continue
        for name in r.get("answers", {}):
            if "#" in name or name in WEIGHTS_LOCAL:
                continue
            same = agrees(r, name)
            d = per.setdefault(name, [0, 0])
            if r["correct"]:
                d[0 if same else 1] += 1
            elif same:
                d[1] += 1
    for name, (good, bad) in per.items():
        n = good + bad
        if n >= min_samples:
            acc = (good + 1) / (n + 2)
            DYN_MULT[name] = round(min(1.6, max(0.5, 0.4 + 1.2 * acc)), 2)

def stats_text(rows):
    if not rows:
        return "No data yet. Solve a few questions first."
    solved = [r for r in rows if "correct" not in r]
    labeled = [r for r in rows if "correct" in r]
    per = {}
    for r in solved:
        for name, ans in r.get("answers", {}).items():
            s = per.setdefault(name, {"n": 0, "agree": 0, "odd": 0, "lat": []})
            s["n"] += 1
            s["lat"].append(r.get("latency", {}).get(name, 0))
            if agrees(r, name):
                s["agree"] += 1
            elif not OPTION_RE.match(ans or ""):
                s["odd"] += 1
    secs = [r["secs"] for r in solved if "secs" in r]
    out = [f"Questions solved: {len(solved)}  (graded: {len(labeled)})"]
    if secs:
        out.append(f"Time per question: avg {sum(secs) / len(secs):.1f}s, max {max(secs):.1f}s")
    out += ["", f"{'Model':<34}{'Runs':>5}{'Agreement':>11}{'Avg s':>9}{'Odd':>4}"]
    for name, s in sorted(per.items(), key=lambda kv: -kv[1]["agree"] / max(kv[1]["n"], 1)):
        pct = 100 * s["agree"] / s["n"]
        avg = sum(s["lat"]) / len(s["lat"])
        out.append(f"{name:<34}{s['n']:>5}{pct:>10.0f}%{avg:>9.2f}{s['odd']:>4}")

    ok = {}
    final_right = 0
    for r in labeled:
        final_right += 1 if r["correct"] else 0
        for name in r.get("answers", {}):
            same = agrees(r, name)
            d = ok.setdefault(name, [0, 0])
            if r["correct"]:
                d[0 if same else 1] += 1
            elif same:
                d[1] += 1
    if labeled:
        out += ["", f"REAL ACCURACY ({len(labeled)} questions you graded) - final answer correct {final_right}/{len(labeled)}:"]
        for name, (good, bad) in sorted(ok.items(), key=lambda kv: -kv[1][0] / max(sum(kv[1]), 1)):
            out.append(f"{name:<34}{good:>3} right / {bad:>3} wrong  ({100 * good / max(good + bad, 1):.0f}%)")
        if DYN_MULT:
            out += ["", "Weights auto-adjusted by real accuracy: " +
                    ", ".join(f"{k.split('/', 1)[1]} x{v}" for k, v in sorted(DYN_MULT.items()))]
        if final_right < len(labeled):
            out += ["Note: when graded Wrong, disagreeing models are not credited (true answer unknown)."]
    else:
        out += ["", "Press ✓ Correct / ✗ Wrong under each answer to measure every model's real accuracy."]
    return "\n".join(out)
