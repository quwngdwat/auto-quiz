from concurrent.futures import ThreadPoolExecutor
from typing import Any

from autoquiz.engine import stats, voting
from benchmarks.schemas.question import Question
from benchmarks.strategies.base import DEFAULT_BENCHMARK_TARGETS, ProviderExecutor, invoke_model, normalize_prediction
from benchmarks.strategies.weighted_voting import WeightedVotingStrategy


class DynamicWeightingStrategy(WeightedVotingStrategy):
    """Evaluates autoquiz.engine.stats.load_dynamic_weights strictly on train/validation (never test)."""

    name = "dynamic"

    def __init__(
        self,
        targets: list[tuple[str, str, str]] | None = None,
        pricing: dict[str, Any] | None = None,
        min_samples: int = 5,
    ):
        super().__init__(targets=targets or list(DEFAULT_BENCHMARK_TARGETS), pricing=pricing, dyn_multipliers={})
        self.min_samples = min_samples
        self.weight_version: str = "unfitted"

    def prepare(self, train: list[Question], validation: list[Question], executor: ProviderExecutor) -> dict[str, Any]:
        """Collect predictions on train+validation ONLY, update DYN_MULT, freeze snapshot, and clear globals."""
        fit_questions = list(train) + list(validation)
        if any(q.split == "test" for q in fit_questions):
            raise ValueError("Data leakage error: test questions passed into DynamicWeightingStrategy.prepare().")

        feedback_rows: list[dict[str, Any]] = []
        for q in fit_questions:
            with ThreadPoolExecutor(max_workers=max(1, len(self.targets))) as pool:
                records = list(
                    pool.map(lambda t, cur_q=q: invoke_model(executor, t[0], t[1], cur_q, self.pricing, 1.0), self.targets)
                )
            answers: dict[str, str] = {}
            keys_map: dict[str, str] = {}
            for r in records:
                if r.error or not r.raw_answer:
                    continue
                label, ok = normalize_prediction(q, r.raw_answer)
                if label is None:
                    continue
                answers[r.model] = r.raw_answer
                # Mark agreement against true answer on train/val so load_dynamic_weights learns true accuracy
                keys_map[r.model] = "TRUE" if ok else "FALSE"
            if answers:
                feedback_rows.append({
                    "final": q.correct_answer,
                    "final_key": "TRUE",
                    "keys": keys_map,
                    "answers": answers,
                    "correct": True,
                })

        prev = dict(voting.DYN_MULT)
        try:
            stats.load_dynamic_weights(feedback_rows, min_samples=self.min_samples)
            self.dyn_multipliers = dict(voting.DYN_MULT)
        finally:
            voting.DYN_MULT.clear()
            voting.DYN_MULT.update(prev)

        self.weight_version = f"dyn_n{len(feedback_rows)}_min{self.min_samples}"
        return {
            "fit_questions": len(fit_questions),
            "feedback_rows": len(feedback_rows),
            "frozen_multipliers": dict(self.dyn_multipliers),
            "weight_version": self.weight_version,
        }
