"""Per-question adaptive weights for a multi-LLM vote (research feature; the live Solver still uses voting.wt).

    z_i(q) = alpha*R_i(d_q) + beta*C_i(q) + gamma*D_i(d_q)      w_i(q) = softmax_i(z)

R: log-odds of the model's accuracy in the question's domain, shrunk toward its global accuracy.
C: calibrated self-reported confidence relative to the model's usual reliability (0 when the provider reports none).
D: net rescue rate: how often adding the model flips a plurality vote from wrong to right minus right to wrong.
Everything is fitted from train/validation observations only; `fit` refuses test rows.
"""

import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from itertools import product
from typing import Any

from autoquiz.engine.domain import UNKNOWN

_CONF_RE = re.compile(r'"?confidence"?\s*[:=]\s*"?(\d+(?:\.\d+)?)\s*(%?)', re.IGNORECASE)
CLIP = 3.0  # bound on |C|, so a model that says "100% sure" cannot dominate


@dataclass(frozen=True)
class AdaptiveConfig:
    alpha: float = 1.0
    beta: float = 1.0
    gamma: float = 1.0
    use_domain: bool = True
    use_confidence: bool = True
    use_complementarity: bool = True
    n_choices: int = 4
    prior_strength: float = 8.0  # pseudo-questions pulling domain statistics toward the global ones
    min_samples: int = 5  # graded answers a model needs before its own accuracy is used
    min_domain_samples: int = 3  # graded answers in a domain before domain statistics are used
    min_conf_samples: int = 10  # reported confidences needed to calibrate a model
    max_share: float = 0.6  # no model may hold more than this share (relaxed to 1/N when N is small)
    uniform_mix: float = 0.1  # share of the weight spread evenly: regularisation against few-sample extremes


@dataclass(frozen=True)
class Observation:
    """One graded question as seen by every model. `votes` hold canonical choice keys, `truth` the correct key."""

    qid: str
    split: str
    domain: str
    truth: str
    votes: Mapping[str, str]
    confidences: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelTerms:
    r: float
    c: float
    d: float
    z: float
    weight: float
    fallbacks: tuple[str, ...] = ()


@dataclass(frozen=True)
class Explanation:
    domain: str
    models: dict[str, ModelTerms]
    fallbacks: tuple[str, ...]
    config: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "fallbacks": list(self.fallbacks),
            "config": self.config,
            "models": {m: {**asdict(t), "fallbacks": list(t.fallbacks)} for m, t in self.models.items()},
        }


@dataclass(frozen=True)
class Decision:
    key: str | None
    scores: dict[str, float]
    confidence: float
    explanation: Explanation


def extract_confidence(text: str) -> float | None:
    """A self-reported confidence ('confidence': 0.8, CONFIDENCE: 80%) as 0..1, or None. Never guessed."""
    m = _CONF_RE.search(text or "")
    if not m:
        return None
    v = float(m.group(1))
    v = v / 100 if m.group(2) or v > 1 else v
    return v if 0 <= v <= 1 else None


def _logit(p: float) -> float:
    p = min(0.98, max(0.02, p))
    return math.log(p / (1 - p))


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def _shrink(total: float, n: int, prior: float, strength: float) -> float:
    return (total + strength * prior) / (n + strength)


def plurality(votes: Mapping[str, str]) -> str | None:
    """Most common key; ties go to the lowest key so the result is deterministic."""
    if not votes:
        return None
    counts = Counter(votes.values())
    return min(counts, key=lambda k: (-counts[k], k))


def cap_shares(w: list[float], cap: float) -> list[float]:
    """Clip shares above `cap` and hand the excess to the others in proportion; sums to 1."""
    cap = max(cap, 1 / len(w))
    w = list(w)
    for _ in range(len(w)):
        over = [i for i, x in enumerate(w) if x > cap + 1e-12]
        if not over:
            break
        excess = sum(w[i] - cap for i in over)
        for i in over:
            w[i] = cap
        room = [i for i, x in enumerate(w) if x < cap - 1e-12]
        base = sum(w[i] for i in room) or 1.0
        for i in room:
            w[i] += excess * w[i] / base
    return w


class AdaptiveModel:
    """Fitted statistics plus the weight/decision rule."""

    def __init__(self, config: AdaptiveConfig, observations: Sequence[Observation]):
        if any(o.split == "test" for o in observations):
            raise ValueError("Data leakage error: test observations passed to AdaptiveModel.")
        self.config = config
        self.n_obs = len(observations)
        self._acc: dict[str, list[int]] = {}  # model -> [correct, n]
        self._dom: dict[tuple[str, str], list[int]] = {}
        self._rescue: dict[str, list[int]] = {}  # model -> [net, n]
        self._rescue_dom: dict[tuple[str, str], list[int]] = {}
        self._conf: dict[str, list[tuple[float, bool]]] = {}
        for o in observations:
            for m, k in o.votes.items():
                ok = k == o.truth
                for table, key in ((self._acc, m), (self._dom, (m, o.domain))):
                    row = table.setdefault(key, [0, 0])  # type: ignore[arg-type]
                    row[0] += ok
                    row[1] += 1
                if m in o.confidences:
                    self._conf.setdefault(m, []).append((o.confidences[m], ok))
                rest = {n: v for n, v in o.votes.items() if n != m}
                if rest:
                    net = (plurality(o.votes) == o.truth) - (plurality(rest) == o.truth)
                    for table, key in ((self._rescue, m), (self._rescue_dom, (m, o.domain))):
                        row = table.setdefault(key, [0, 0])  # type: ignore[arg-type]
                        row[0] += net
                        row[1] += 1
        self._temperature = {m: self._fit_temperature(rows) for m, rows in self._conf.items()}

    def state(self) -> dict:
        """Everything fitted, as plain data (for fingerprinting what a run learned from)."""
        flat = lambda t: {"|".join(k) if isinstance(k, tuple) else k: v for k, v in t.items()}  # noqa: E731
        return {
            "config": asdict(self.config),
            "n_obs": self.n_obs,
            "acc": flat(self._acc),
            "dom": flat(self._dom),
            "rescue": flat(self._rescue),
            "rescue_dom": flat(self._rescue_dom),
            "conf": flat(self._conf),
            "temperature": self._temperature,
        }

    def _fit_temperature(self, rows: list[tuple[float, bool]]) -> float | None:
        """Temperature scaling: the T on a log grid that minimises the negative log-likelihood of correctness."""
        if len(rows) < self.config.min_conf_samples:
            return None

        def nll(t: float) -> float:
            return -sum(math.log(max(1e-9, _sigmoid(_logit(c) / t) if ok else 1 - _sigmoid(_logit(c) / t))) for c, ok in rows)

        return min((2 ** (i / 4) for i in range(-8, 17)), key=nll)

    def calibrated(self, model: str, conf: float) -> float | None:
        t = self._temperature.get(model)
        return None if t is None else _sigmoid(_logit(conf) / t)

    def global_accuracy(self, model: str, known: Iterable[str]) -> tuple[float, str | None]:
        row = self._acc.get(model)
        if row and row[1] >= self.config.min_samples:
            return (row[0] + 1) / (row[1] + 2), None  # Laplace, as in engine.evaluation.model_accuracy
        others = [(r[0] + 1) / (r[1] + 2) for m in known if m != model and (r := self._acc.get(m)) and r[1] >= self.config.min_samples]
        return (sum(others) / len(others) if others else 1 / self.config.n_choices), "new_model"

    def _domain_stat(self, table: dict, model: str, domain: str, prior: float) -> tuple[float, str | None]:
        row = table.get((model, domain))
        if domain == UNKNOWN:
            return prior, "unknown_domain"
        if not row or row[1] < self.config.min_domain_samples:
            return prior, "thin_domain"
        return _shrink(row[0], row[1], prior, self.config.prior_strength), None

    def weights(self, domain: str, votes: Mapping[str, str], confidences: Mapping[str, float] | None = None) -> Explanation:
        cfg, confidences = self.config, confidences or {}
        names = sorted(votes)
        k = cfg.n_choices
        terms: dict[str, tuple[float, float, float, list[str]]] = {}
        for m in names:
            notes: list[str] = []
            pg, note = self.global_accuracy(m, self._acc)
            if note:
                notes.append(note)
            p = pg
            if cfg.use_domain:
                p, note = self._domain_stat(self._dom, m, domain, pg)
                if note:
                    notes.append(note)
            r = math.log(min(0.98, max(0.02, p)) * (k - 1) / (1 - min(0.98, max(0.02, p))))
            c = 0.0
            if cfg.use_confidence:
                if m not in confidences:
                    notes.append("no_confidence")
                elif (cal := self.calibrated(m, confidences[m])) is None:
                    notes.append("confidence_uncalibrated")
                else:
                    c = max(-CLIP, min(CLIP, _logit(cal) - _logit(pg)))
            d = 0.0
            if cfg.use_complementarity:
                row = self._rescue.get(m)
                glob = row[0] / row[1] if row and row[1] >= cfg.min_samples else 0.0
                d, note = self._domain_stat(self._rescue_dom, m, domain, glob) if cfg.use_domain else (glob, None)
                if not row or row[1] < cfg.min_samples:
                    notes.append("no_complementarity")
            terms[m] = (r, c, d, notes)
        z = [cfg.alpha * terms[m][0] + cfg.beta * terms[m][1] + cfg.gamma * terms[m][2] for m in names]
        top = max(z)
        e = [math.exp(x - top) for x in z]
        soft = [x / sum(e) for x in e]
        mixed = [(1 - cfg.uniform_mix) * s + cfg.uniform_mix / len(names) for s in soft]
        final = cap_shares(mixed, cfg.max_share)
        out = {m: ModelTerms(*terms[m][:3], z=zz, weight=w, fallbacks=tuple(terms[m][3])) for m, zz, w in zip(names, z, final, strict=True)}
        fb = sorted({f for t in out.values() for f in t.fallbacks})
        shown = ("alpha", "beta", "gamma", "use_domain", "use_confidence", "use_complementarity")
        return Explanation(domain, out, tuple(fb), {name: v for name, v in asdict(cfg).items() if name in shown})

    def decide(self, domain: str, votes: Mapping[str, str], confidences: Mapping[str, float] | None = None) -> Decision:
        if not votes:
            return Decision(None, {}, 0.0, Explanation(domain, {}, ("no_votes",), {}))
        ex = self.weights(domain, votes, confidences)
        scores: dict[str, float] = {}
        for m, key in votes.items():
            scores[key] = scores.get(key, 0.0) + ex.models[m].weight
        best = max(scores.values())
        tied = sorted(k for k, v in scores.items() if abs(v - best) < 1e-12)
        key = tied[0] if len(tied) == 1 else max(tied, key=lambda k_: (max(ex.models[m].weight for m, v in votes.items() if v == k_), k_))
        return Decision(key, scores, scores[key] / sum(scores.values()), ex)


def fit(observations: Sequence[Observation], config: AdaptiveConfig | None = None) -> AdaptiveModel:
    return AdaptiveModel(config or AdaptiveConfig(), observations)


def _complexity(c: AdaptiveConfig) -> tuple[int, float]:
    return int(c.beta > 0 and c.use_confidence) + int(c.gamma > 0 and c.use_complementarity), abs(math.log2(c.alpha))


def select_config(
    train: Sequence[Observation],
    validation: Sequence[Observation],
    base: AdaptiveConfig,
    alphas: Sequence[float] = (0.5, 1.0, 2.0),
    betas: Sequence[float] = (0.5, 1.0),
    gammas: Sequence[float] = (0.5, 1.0, 2.0),
) -> tuple[AdaptiveConfig, dict[str, Any]]:
    """Pick (alpha, beta, gamma) by validation accuracy of a model fitted on train only; the test split is never seen.
    One-standard-error rule: take the simplest configuration within one SE of the best, because validation is small."""
    if any(o.split == "test" for o in list(train) + list(validation)):
        raise ValueError("Data leakage error: test observations passed to select_config.")
    if not train or not validation:
        return base, {"selected": "base (no train or validation data)", "candidates": 0}
    grid = product(alphas, betas if base.use_confidence else (0.0,), gammas if base.use_complementarity else (0.0,))
    scored = []
    for a, b, g in grid:
        cfg = replace(base, alpha=a, beta=b, gamma=g)
        model = fit(train, cfg)
        acc = sum(model.decide(o.domain, o.votes, o.confidences).key == o.truth for o in validation) / len(validation)
        scored.append((acc, cfg))
    best = max(acc for acc, _ in scored)
    se = math.sqrt(max(best * (1 - best), 0.01) / len(validation))
    chosen = min((c for acc, c in scored if acc >= best - se), key=lambda c: (_complexity(c), c.alpha, c.beta, c.gamma))
    return chosen, {
        "candidates": len(scored),
        "best_validation_accuracy": round(best, 4),
        "one_se": round(se, 4),
        "selected": {"alpha": chosen.alpha, "beta": chosen.beta, "gamma": chosen.gamma},
    }
