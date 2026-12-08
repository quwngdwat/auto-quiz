import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from autoquiz.engine.adaptive import AdaptiveConfig, AdaptiveModel, Observation, fit, select_config
from autoquiz.engine.domain import UNKNOWN, classify_domain
from autoquiz.engine.normalization import answer_key
from benchmarks.schemas.question import Question
from benchmarks.schemas.result import ModelResponseRecord, QuestionEvaluation
from benchmarks.strategies.base import (
    DEFAULT_BENCHMARK_TARGETS,
    BenchmarkStrategy,
    ProviderExecutor,
    aggregate_tokens_and_cost,
    invoke_model,
    normalize_prediction,
)

# name -> (use_domain, use_confidence, use_complementarity). "adaptive_base" is the ablation baseline: global log-odds only.
VARIANTS: dict[str, tuple[bool, bool, bool]] = {
    "adaptive_base": (False, False, False),
    "domain": (True, False, False),
    "confidence": (False, True, False),
    "complementarity": (False, False, True),
    "adaptive": (True, True, True),
}


def vote_key(q: Question, raw: str | None) -> str | None:
    """Canonical key of an answer: the letter for multiple choice, the normalised text for open questions."""
    label, _ok = normalize_prediction(q, raw)
    if label is None:
        return None
    return label if q.is_multiple_choice else answer_key(label)


class AdaptiveWeightingStrategy(BenchmarkStrategy):
    """Per-question weights from autoquiz.engine.adaptive. Fitted on train (validation pass) and train+validation (test pass)."""

    def __init__(
        self,
        name: str = "adaptive",
        targets: list[tuple[str, str, str]] | None = None,
        pricing: dict[str, Any] | None = None,
        domain_source: str = "classifier",
    ):
        if name not in VARIANTS:
            raise ValueError(f"Unknown adaptive variant '{name}'. Valid: {', '.join(VARIANTS)}")
        if domain_source not in ("classifier", "metadata"):
            raise ValueError("domain_source must be 'classifier' or 'metadata'")
        self.name = name
        self.targets = targets if targets is not None else list(DEFAULT_BENCHMARK_TARGETS)
        self.pricing = pricing or {}
        self.domain_source = domain_source
        dom, conf, comp = VARIANTS[name]
        self.base = AdaptiveConfig(use_domain=dom, use_confidence=conf, use_complementarity=comp)
        self.val_model: AdaptiveModel | None = None
        self.test_model: AdaptiveModel | None = None

    def learned_state(self) -> dict[str, Any]:
        return {"val_model": self.val_model.state() if self.val_model else None, "test_model": self.test_model.state() if self.test_model else None}

    def domain_of(self, q: Question) -> str:
        return q.category if self.domain_source == "metadata" else classify_domain(q.to_prompt_text())

    def _ask(self, q: Question, executor: ProviderExecutor) -> list[ModelResponseRecord]:
        with ThreadPoolExecutor(max_workers=max(1, len(self.targets))) as pool:
            return list(pool.map(lambda t: invoke_model(executor, t[0], t[1], q, self.pricing, 1.0), self.targets))

    def _votes(self, q: Question, records: list[ModelResponseRecord]) -> tuple[dict[str, str], dict[str, float], dict[str, str]]:
        votes: dict[str, str] = {}
        confs: dict[str, float] = {}
        raws: dict[str, str] = {}
        for r in records:
            key = None if r.error or not r.raw_answer else vote_key(q, r.raw_answer)
            if key is None:
                continue
            votes[r.model] = key
            raws[r.model] = r.raw_answer or ""
            if r.confidence is not None:
                confs[r.model] = r.confidence
        return votes, confs, raws

    def _observe(self, qs: list[Question], executor: ProviderExecutor) -> list[Observation]:
        out = []
        for q in qs:
            votes, confs, _raws = self._votes(q, self._ask(q, executor))
            if votes:
                truth = q.correct_answer if q.is_multiple_choice else answer_key(q.correct_answer)
                out.append(Observation(q.id, q.split, self.domain_of(q), truth, votes, confs))
        return out

    def prepare(self, train: list[Question], validation: list[Question], executor: ProviderExecutor) -> dict[str, Any]:
        """Learn from train and validation only; choose alpha/beta/gamma on validation with a model fitted on train."""
        if any(q.split == "test" for q in list(train) + list(validation)):
            raise ValueError("Data leakage error: test questions passed into AdaptiveWeightingStrategy.prepare().")
        tr, va = self._observe(train, executor), self._observe(validation, executor)
        cfg, info = select_config(tr, va, self.base)
        self.val_model = fit(tr, cfg)  # scores the validation pass without having seen validation
        self.test_model = fit(tr + va, cfg)
        known = [o for o in tr + va if o.domain != UNKNOWN]
        return {
            "fit_observations": len(tr) + len(va),
            "selection": info,
            "domain_source": self.domain_source,
            "domain_known_share": round(len(known) / max(len(tr) + len(va), 1), 4),
            "confidence_reports": sum(len(o.confidences) for o in tr + va),
            "weight_version": f"{self.name}_n{len(tr) + len(va)}",
        }

    def evaluate_question(self, question: Question, executor: ProviderExecutor) -> QuestionEvaluation:
        model = self.val_model if question.split == "validation" else self.test_model
        if model is None:
            raise RuntimeError("AdaptiveWeightingStrategy.prepare() must run before evaluate_question().")
        t0 = time.monotonic()
        records = self._ask(question, executor)
        wall_s = round(max(time.monotonic() - t0, max((r.latency_s for r in records), default=0.0)), 4)
        votes, confs, raws = self._votes(question, records)
        in_tok, out_tok, cost, unk_cost = aggregate_tokens_and_cost(records)
        common: dict[str, Any] = {
            "strategy": self.name,
            "question_id": question.id,
            "category": question.category,
            "difficulty": question.difficulty,
            "split": question.split,
            "ground_truth": question.correct_answer,
            "latency_s": wall_s,
            "requests_count": len(records),
            "timeout_count": sum(1 for r in records if r.timed_out),
            "error_count": sum(1 for r in records if r.error or r.normalized_key is None),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "cost_usd": cost,
            "unknown_cost_requests": unk_cost,
            "model_responses": tuple(records),
        }
        if not votes:
            return QuestionEvaluation(
                predicted_raw=None,
                predicted_label=None,
                correct=False,
                answered=False,
                confidence=None,
                stage_failures={"voting": "no valid votes"},
                **common,
            )
        domain = self.domain_of(question)
        decision = model.decide(domain, votes, confs)
        winner = max((m for m, k in votes.items() if k == decision.key), key=lambda m: decision.explanation.models[m].weight)
        label, ok = normalize_prediction(question, raws[winner])
        return QuestionEvaluation(
            predicted_raw=raws[winner],
            predicted_label=label,
            correct=ok,
            answered=label is not None,
            confidence=round(decision.confidence, 4),
            stage_failures={},
            metadata={"domain": domain, "explanation": decision.explanation.to_dict()},
            **common,
        )
