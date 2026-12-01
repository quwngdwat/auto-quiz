from collections import Counter

from autoquiz.core.config import EARLY_STOP_AGREE, OLLAMA_WEAK_READERS, STRONG, WEAK_PROVIDERS, WEIGHTS, WEIGHTS_LOCAL
from autoquiz.engine.normalization import vote_key

DYN_MULT: dict[str, float] = {}

def is_weak(name):
    """Models whose agreement alone should not settle a question."""
    provider, _, model = name.partition("/")
    return provider in WEAK_PROVIDERS or (
        provider == "ollama" and any(h in model.lower() for h in OLLAMA_WEAK_READERS)
    )

def wt(name):
    if name in WEIGHTS_LOCAL:
        return WEIGHTS_LOCAL[name]
    default = (0.3 if is_weak(name) else 0.6) if name.startswith("ollama/") else 1.0
    return WEIGHTS.get(name, default) * DYN_MULT.get(name, 1.0)

def tally(answers, opts, scale=None):
    """answers = [(model, answer)] -> ([(model, answer, key)], weighted score per key).
    Always recomputed from scratch so every vote is keyed against the same transcript."""
    keyed = [(n, a, vote_key(a, opts)) for n, a in answers]
    score = Counter()
    for n, _a, k in keyed:
        score[k] += wt(n) * (scale or {}).get(n, 1.0)
    return keyed, score

def early_stop(answers, opts, pending, slow, scale=None, readers=None):
    """Return (key, reason) when waiting longer is unlikely to change the result, else None."""
    if len(answers) < 2 or (STRONG in pending and not slow):
        return None
    scale = scale or {}
    keyed, score = tally(answers, opts, scale)
    ranked = score.most_common(2)
    top, lead = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    agreeing = [n for n, _a, k in keyed if k == top and not is_weak(n)]
    if readers and not any(n in readers for n in agreeing):
        return None  # at least one model that saw the picture itself must agree
    strong = [n.split("/")[0] for n in agreeing]
    independent = len(set(strong)) >= 2
    if len(strong) >= EARLY_STOP_AGREE and (independent or slow):
        return top, f"{len(strong)} models chose '{top}'"
    remaining = sum(
        wt(n) * scale.get(n, 1.0) for n in pending
        if not n.startswith("ollama/") and not is_weak(n)
    )
    if lead > second + remaining and (independent or slow):
        return top, f"'{top}' leads {lead:g} to {second:g}, {remaining:g} points still pending"
    return None
