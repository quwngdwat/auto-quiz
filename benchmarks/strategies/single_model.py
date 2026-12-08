from typing import Any

from benchmarks.schemas.question import Question
from benchmarks.schemas.result import QuestionEvaluation
from benchmarks.strategies.base import (
    BenchmarkStrategy,
    ProviderExecutor,
    aggregate_tokens_and_cost,
    invoke_model,
    normalize_prediction,
)


class SingleModelStrategy(BenchmarkStrategy):
    name = "single"

    def __init__(self, target: tuple[str, str] = ("groq", "openai/gpt-oss-120b"), pricing: dict[str, Any] | None = None):
        self.provider, self.model = target
        self.pricing = pricing or {}

    def evaluate_question(self, question: Question, executor: ProviderExecutor) -> QuestionEvaluation:
        rec = invoke_model(executor, self.provider, self.model, question, self.pricing, weight=1.0)
        in_tok, out_tok, cost, unk_cost = aggregate_tokens_and_cost([rec])
        if rec.error or not rec.raw_answer:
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
                latency_s=round(rec.latency_s, 4),
                requests_count=1,
                timeout_count=1 if rec.timed_out else 0,
                error_count=1,
                input_tokens=in_tok,
                output_tokens=out_tok,
                cost_usd=cost,
                unknown_cost_requests=unk_cost,
                model_responses=(rec,),
                stage_failures={"provider": rec.error},
            )
        label, ok = normalize_prediction(question, rec.raw_answer)
        answered = label is not None
        return QuestionEvaluation(
            strategy=self.name,
            question_id=question.id,
            category=question.category,
            difficulty=question.difficulty,
            split=question.split,
            predicted_raw=rec.raw_answer,
            predicted_label=label,
            ground_truth=question.correct_answer,
            correct=ok,
            answered=answered,
            confidence=None,
            latency_s=round(rec.latency_s, 4),
            requests_count=1,
            timeout_count=0,
            error_count=0 if answered else 1,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost,
            unknown_cost_requests=unk_cost,
            model_responses=(rec,),
            stage_failures={} if answered else {"normalization": f"unmappable answer: {rec.raw_answer}"},
        )
