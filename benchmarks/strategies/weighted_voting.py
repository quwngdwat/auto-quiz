import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from autoquiz.engine import voting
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


class WeightedVotingStrategy(BenchmarkStrategy):
    """Reuses autoquiz.engine.voting (tally, wt, confidence_score) with a frozen weight snapshot."""

    name = "weighted"

    def __init__(
        self,
        targets: list[tuple[str, str, str]] | None = None,
        pricing: dict[str, Any] | None = None,
        dyn_multipliers: dict[str, float] | None = None,
    ):
        self.targets = targets if targets is not None else list(DEFAULT_BENCHMARK_TARGETS)
        self.pricing = pricing or {}
        self.dyn_multipliers = dict(dyn_multipliers) if dyn_multipliers is not None else {}
        self.weight_snapshot: dict[str, float] = {}

    def learned_state(self) -> dict[str, Any]:
        return {"dyn_multipliers": self.dyn_multipliers}

    def _run_with_frozen_weights(self, fn):
        prev = dict(voting.DYN_MULT)
        voting.DYN_MULT.clear()
        voting.DYN_MULT.update(self.dyn_multipliers)
        try:
            self.weight_snapshot = {f"{p}/{m}": round(voting.wt(f"{p}/{m}"), 4) for p, m, _k in self.targets}
            return fn()
        finally:
            voting.DYN_MULT.clear()
            voting.DYN_MULT.update(prev)

    def evaluate_question(self, question: Question, executor: ProviderExecutor) -> QuestionEvaluation:
        def _eval() -> QuestionEvaluation:
            t0 = time.monotonic()
            with ThreadPoolExecutor(max_workers=max(1, len(self.targets))) as pool:
                records: list[ModelResponseRecord] = list(
                    pool.map(
                        lambda t: invoke_model(executor, t[0], t[1], question, self.pricing, voting.wt(f"{t[0]}/{t[1]}")),
                        self.targets,
                    )
                )
            wall_s = round(max(time.monotonic() - t0, max((r.latency_s for r in records), default=0.0)), 4)

            valid_pairs: list[tuple[str, str]] = []
            valid_recs: dict[str, ModelResponseRecord] = {}
            stage_failures: dict[str, str] = {}
            for r in records:
                if r.error or not r.raw_answer:
                    stage_failures[r.model] = r.error or "empty"
                    continue
                label, _ok = normalize_prediction(question, r.raw_answer)
                if label is None:
                    stage_failures[r.model] = f"invalid vote: {r.raw_answer}"
                    continue
                valid_pairs.append((r.model, r.raw_answer))
                valid_recs[r.model] = r

            in_tok, out_tok, cost, unk_cost = aggregate_tokens_and_cost(records)
            to_cnt = sum(1 for r in records if r.timed_out)
            err_cnt = sum(1 for r in records if r.error or r.normalized_key is None)

            if not valid_pairs:
                return QuestionEvaluation(
                    strategy=self.name,
                    question_id=question.id,
                    category=question.category,
                    difficulty=question.difficulty,
                    split=question.split,
                    predicted_raw=None,
                    predicted_label=None,
                    ground_truth=question.correct_answer,
                    correct=False,
                    answered=False,
                    confidence=None,
                    latency_s=wall_s,
                    requests_count=len(records),
                    timeout_count=to_cnt,
                    error_count=err_cnt,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cost_usd=cost,
                    unknown_cost_requests=unk_cost,
                    model_responses=tuple(records),
                    stage_failures=stage_failures or {"voting": "no valid votes"},
                    metadata={"weights": dict(self.weight_snapshot)},
                )

            opts = question.ordered_options()
            keyed, score = voting.tally(valid_pairs, opts)
            ranked = score.most_common(2)
            tied = len(ranked) == 2 and abs(ranked[0][1] - ranked[1][1]) < 1e-9
            if tied:
                top = max(
                    (k for k, v in score.items() if abs(v - ranked[0][1]) < 1e-9),
                    key=lambda k: max(voting.wt(n) for n, _a, nk in keyed if nk == k),
                )
            else:
                top = ranked[0][0]
            by_weight = sorted(keyed, key=lambda x: (-voting.wt(x[0]), -len(x[1])))
            winner_raw = next(a for _n, a, k in by_weight if k == top)
            conf_pct = voting.confidence_score(score, keyed, top, tied=tied)
            label, ok = normalize_prediction(question, winner_raw)
            return QuestionEvaluation(
                strategy=self.name,
                question_id=question.id,
                category=question.category,
                difficulty=question.difficulty,
                split=question.split,
                predicted_raw=winner_raw,
                predicted_label=label,
                ground_truth=question.correct_answer,
                correct=ok,
                answered=label is not None,
                confidence=round(conf_pct / 100.0, 4),
                latency_s=wall_s,
                requests_count=len(records),
                timeout_count=to_cnt,
                error_count=err_cnt,
                input_tokens=in_tok,
                output_tokens=out_tok,
                cost_usd=cost,
                unknown_cost_requests=unk_cost,
                model_responses=tuple(records),
                stage_failures=stage_failures,
                metadata={"tied": tied, "scores": dict(score), "weights": dict(self.weight_snapshot)},
            )

        return self._run_with_frozen_weights(_eval)
