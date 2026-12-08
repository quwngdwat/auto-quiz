import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any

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


class MajorityVotingStrategy(BenchmarkStrategy):
    name = "majority"

    def __init__(
        self,
        targets: list[tuple[str, str, str]] | None = None,
        pricing: dict[str, Any] | None = None,
        seed: int = 42,
    ):
        self.targets = targets if targets is not None else list(DEFAULT_BENCHMARK_TARGETS)
        self.pricing = pricing or {}
        self.seed = seed

    def evaluate_question(self, question: Question, executor: ProviderExecutor) -> QuestionEvaluation:
        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=max(1, len(self.targets))) as pool:
            records: list[ModelResponseRecord] = list(
                pool.map(lambda t: invoke_model(executor, t[0], t[1], question, self.pricing, 1.0), self.targets)
            )
        wall_s = round(max(time.monotonic() - t0, max((r.latency_s for r in records), default=0.0)), 4)

        valid_votes: list[tuple[ModelResponseRecord, str]] = []
        stage_failures: dict[str, str] = {}
        for r in records:
            if r.error or not r.raw_answer:
                stage_failures[r.model] = r.error or "empty"
                continue
            label, _ok = normalize_prediction(question, r.raw_answer)
            if label is None:
                stage_failures[r.model] = f"invalid vote: {r.raw_answer}"
                continue
            valid_votes.append((r, label))

        in_tok, out_tok, cost, unk_cost = aggregate_tokens_and_cost(records)
        to_cnt = sum(1 for r in records if r.timed_out)
        err_cnt = sum(1 for r in records if r.error or r.normalized_key is None)

        if not valid_votes:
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
            )

        counts = Counter(lbl for _r, lbl in valid_votes)
        top_count = counts.most_common(1)[0][1]
        tied_labels = sorted(lbl for lbl, c in counts.items() if c == top_count)
        if len(tied_labels) == 1:
            winner_label = tied_labels[0]
        else:
            rng = random.Random(f"{self.seed}:{question.id}")  # nosec B311 - deterministic tie-break
            winner_label = rng.choice(tied_labels)

        winner_rec = next(r for r, lbl in valid_votes if lbl == winner_label)
        conf = round(top_count / len(valid_votes), 4)
        return QuestionEvaluation(
            strategy=self.name,
            question_id=question.id,
            category=question.category,
            difficulty=question.difficulty,
            split=question.split,
            predicted_raw=winner_rec.raw_answer,
            predicted_label=winner_label,
            ground_truth=question.correct_answer,
            correct=(winner_label == question.correct_answer)
            if question.is_multiple_choice
            else normalize_prediction(question, winner_rec.raw_answer)[1],
            answered=True,
            confidence=conf,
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
            metadata={"tied": len(tied_labels) > 1, "votes": dict(counts)},
        )
