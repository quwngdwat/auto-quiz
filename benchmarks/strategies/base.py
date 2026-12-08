import hashlib
import json
import random
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import asdict, replace
from typing import Any

from autoquiz.core.config import ALL_TARGETS
from autoquiz.core.exceptions import RateLimited
from autoquiz.engine.adaptive import extract_confidence
from autoquiz.engine.normalization import answer_key, parse_answer, valid_answer, vote_key
from autoquiz.engine.prompts import TEXT_PROMPT_HEAD
from autoquiz.providers import registry
from autoquiz.providers.base import GenerateRequest, GenerateResult
from benchmarks.cost_tracker import compute_request_cost
from benchmarks.schemas.question import LETTER_KEYS, Question
from benchmarks.schemas.result import ModelResponseRecord, QuestionEvaluation

# Type for calling a single model: (provider, model, messages, raw, min_timeout) -> GenerateResult
ProviderExecutor = Callable[[str, str, list[dict[str, Any]], bool, float], GenerateResult]

DEFAULT_BENCHMARK_TARGETS: list[tuple[str, str, str]] = [(p, m, k) for p, m, k in ALL_TARGETS if p in ("groq", "gemini")]


def make_live_executor(
    keys: dict[str, str],
    timeout_s: float = 0.0,
    cancelled: Callable[[], bool] | None = None,
    before_send: Callable[[], None] | None = None,
) -> ProviderExecutor:
    """`cancelled` is polled by every provider call: once it returns True no further request is sent and a retry wait ends at once.
    `before_send` runs before every real HTTP request, retries included (the request budget hooks in here)."""

    def _exec(provider: str, model: str, messages: list[dict[str, Any]], raw: bool, min_timeout: float) -> GenerateResult:
        key = keys.get(provider, "")
        if not key and provider != "ollama":
            raise RuntimeError(f"Missing API key for provider '{provider}'")
        req = GenerateRequest(
            model=model, messages=messages, key=key, raw=raw, min_timeout=max(timeout_s, min_timeout), cancelled=cancelled, before_send=before_send
        )
        return registry.get(provider).generate(req)

    return _exec


def make_cached_executor(executor: ProviderExecutor) -> ProviderExecutor:
    """Share one answer per (model, prompt) across strategies, so they are compared on identical model output.
    Results keep their original latency and token counts. Exceptions are not cached: a retry may succeed.
    The first caller gets the real result; every later one gets a copy marked cache_hit, which is NOT a new request."""
    cache: dict[str, GenerateResult] = {}
    lock = threading.Lock()

    def _exec(provider: str, model: str, messages: list[dict[str, Any]], raw: bool, min_timeout: float) -> GenerateResult:
        key = hashlib.sha256(json.dumps([provider, model, messages, raw], sort_keys=True, default=str).encode()).hexdigest()
        with lock:
            hit = cache.get(key)
        if hit is not None:
            return replace(hit, cache_hit=True)
        res = executor(provider, model, messages, raw, min_timeout)
        with lock:
            cache[key] = res
        return res

    return _exec


def make_mock_executor(
    seed: int = 42,
    questions_by_prompt: dict[str, Question] | None = None,
    questions_by_image: dict[str, Question] | None = None,
) -> ProviderExecutor:
    """Deterministic offline mock executor with realistic per-model error, latency, and token usage profiles."""
    # Accuracy profiles used ONLY for deterministic mock simulation (never claimed as real results)
    profiles = {
        "groq/openai/gpt-oss-120b": (0.86, 0.28, 180, 24),
        "gemini/gemini-3.5-flash-lite": (0.82, 0.22, 210, 18),
        "gemini/gemini-3.1-flash-lite": (0.80, 0.20, 200, 18),
        "groq/openai/gpt-oss-20b": (0.74, 0.14, 175, 20),
        "groq/qwen/qwen3.8-27b": (0.76, 0.34, 220, 28),
        "cohere/command-r-plus-08-2024": (0.70, 0.30, 190, 20),
        "cohere/command-r-08-2024": (0.65, 0.24, 185, 16),
    }

    lookup = questions_by_prompt or {}
    img_lookup = questions_by_image or {}

    def _exec(provider: str, model: str, messages: list[dict[str, Any]], raw: bool, min_timeout: float) -> GenerateResult:
        name = f"{provider}/{model}"
        content = messages[0]["content"]
        text_part = (
            content if isinstance(content, str) else "\n".join(x.get("text", "") for x in content if isinstance(x, dict) and x.get("type") == "text")
        )
        img_urls = (
            [(x.get("image_url") or {}).get("url", "") for x in content if isinstance(x, dict) and x.get("type") == "image_url"]
            if isinstance(content, list)
            else []
        )
        matched_q = next((img_lookup[u] for u in img_urls if u in img_lookup), None)
        if matched_q is None:
            for prompt_key, q in lookup.items():
                if prompt_key in text_part:
                    matched_q = q
                    break

        acc, base_lat, in_tok, out_tok = profiles.get(name, (0.72, 0.25, 160, 16))
        digest = hashlib.sha256(f"{seed}:{name}:{matched_q.id if matched_q else text_part}".encode()).hexdigest()
        rng = random.Random(int(digest[:16], 16))  # nosec B311 - deterministic mock simulation

        if raw and matched_q is not None:
            transcript = matched_q.metadata.get("expected_transcript") or matched_q.to_prompt_text()
            return GenerateResult(name, transcript, round(base_lat, 4), in_tok, out_tok + 40)

        if rng.random() < 0.02:
            raise RuntimeError(f"{name}: mock transient failure")

        if matched_q is None:
            return GenerateResult(name, "1) A", round(base_lat, 4), in_tok, out_tok)

        diff_penalty = {"easy": 0.05, "medium": 0.0, "hard": -0.10}.get(matched_q.difficulty, 0.0)
        is_right = rng.random() < max(0.25, min(0.96, acc + diff_penalty))
        if matched_q.is_multiple_choice and matched_q.options:
            num = matched_q.correct_choice_number() or 1
            if not is_right:
                choices = [i for i in range(1, len(matched_q.options) + 1) if i != num]
                num = rng.choice(choices)
            opt_text = list(matched_q.options.values())[num - 1]
            ans = f"{num}) {opt_text}"
        else:
            ans = matched_q.correct_answer if is_right else f"{matched_q.correct_answer}_wrong"
        lat = round(max(0.05, base_lat * (0.8 + 0.4 * rng.random())), 4)
        return GenerateResult(name, ans, lat, in_tok, out_tok)

    return _exec


def build_prompt_for_question(q: Question) -> str:
    return f"{TEXT_PROMPT_HEAD}\n\n{q.to_prompt_text()}"


def normalize_prediction(q: Question, raw_answer: str | None) -> tuple[str | None, bool]:
    """Map an Auto-Quiz answer string to ('A'..'F' for MC or canonical text for open, is_correct)."""
    if not raw_answer or not valid_answer(raw_answer):
        return None, False
    parsed = parse_answer(raw_answer) or raw_answer.strip()
    if not valid_answer(parsed):
        return None, False
    if q.is_multiple_choice and q.options:
        k = vote_key(parsed, q.ordered_options())
        if k.isdigit() and 1 <= int(k) <= len(q.options):
            label = LETTER_KEYS[int(k) - 1]
            return label, label == q.correct_answer
        return None, False
    return parsed, answer_key(parsed) == answer_key(q.correct_answer)


def provenance(res: GenerateResult) -> dict[str, Any]:
    """The traceability fields of a provider result, as ModelResponseRecord keyword arguments."""
    return {
        "request_id": res.request_id,
        "request_id_source": res.request_id_source,
        "response_id": res.response_id,
        "local_correlation_id": res.local_correlation_id,
        "provider_model_version": res.provider_model_version,
        "provider_usage": res.provider_usage,
        "provider_cost_usd": res.provider_cost_usd,
        "response_timestamp": res.response_timestamp,
        "http_status": res.http_status,
        "attempts": tuple(asdict(a) for a in res.attempts),
        "raw_response": res.raw_text,
        "cache_hit": res.cache_hit,
    }


def _attempts_of(exc: BaseException) -> list[dict[str, Any]]:
    return [asdict(a) for a in getattr(exc, "attempts", ())]


def _renumbered(attempts: list[dict[str, Any]]) -> tuple[dict[str, Any], ...]:
    """One logical call that needed two provider calls still has attempts 1..n."""
    return tuple({**a, "attempt": i} for i, a in enumerate(attempts, 1))


def invoke_model(
    executor: ProviderExecutor,
    provider: str,
    model: str,
    question: Question,
    pricing: dict[str, Any],
    weight: float = 1.0,
    min_timeout: float = 0.0,
    rate_limit_wait_cap: float = 5.0,
) -> ModelResponseRecord:
    """Invoke one model with monotonic timing and explicit failure/cost tracking.
    Short rate limits (<= rate_limit_wait_cap) wait and retry once; longer ones propagate RateLimited."""
    name = f"{provider}/{model}"
    prompt = build_prompt_for_question(question)
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    earlier: list[dict[str, Any]] = []  # attempts of a call that hit a short rate limit before the retry
    for attempt in range(2):
        t0 = time.monotonic()
        try:
            res = executor(provider, model, [{"role": "user", "content": prompt}], False, min_timeout)
            elapsed = time.monotonic() - t0
            lat = res.seconds if res.seconds > 0 else elapsed
            parsed = parse_answer(res.text) or res.text.strip()
            trace = {**provenance(res), "prompt_hash": prompt_hash}
            if earlier and not res.cache_hit:
                trace["attempts"] = _renumbered(earlier + list(trace["attempts"]))
            if not valid_answer(parsed):
                return ModelResponseRecord(
                    model=name,
                    provider=provider,
                    raw_answer=res.text,
                    normalized_key=None,
                    latency_s=lat,
                    input_tokens=res.input_tokens,
                    output_tokens=res.output_tokens,
                    cost_usd=compute_request_cost(name, res.input_tokens, res.output_tokens, pricing),
                    error="invalid/refusal output",
                    weight=weight,
                    **trace,
                )
            norm_k = vote_key(parsed, question.ordered_options()) if question.is_multiple_choice else answer_key(parsed)
            return ModelResponseRecord(
                model=name,
                provider=provider,
                raw_answer=parsed,
                normalized_key=norm_k,
                latency_s=lat,
                input_tokens=res.input_tokens,
                output_tokens=res.output_tokens,
                cost_usd=compute_request_cost(name, res.input_tokens, res.output_tokens, pricing),
                weight=weight,
                confidence=extract_confidence(res.text),
                **trace,
            )
        except RateLimited as e:
            earlier += _attempts_of(e)
            if attempt == 0 and 0 < e.wait <= rate_limit_wait_cap:
                time.sleep(e.wait)
                continue
            e.attempts = _renumbered(earlier)  # type: ignore[attr-defined]
            raise
        except Exception as e:
            msg = str(e)
            is_to = "timed out" in msg.lower() or "timeout" in msg.lower()
            tried = _renumbered(earlier + _attempts_of(e))
            return ModelResponseRecord(
                model=name,
                provider=provider,
                raw_answer=None,
                normalized_key=None,
                latency_s=time.monotonic() - t0,
                timed_out=is_to,
                error=msg[:200],
                weight=weight,
                attempts=tried,
                http_status=tried[-1]["status"] if tried else None,
                prompt_hash=prompt_hash,
                local_correlation_id=getattr(e, "local_correlation_id", None),
            )
    raise RuntimeError(f"{name}: exhausted retry attempts")


def aggregate_tokens_and_cost(records: list[ModelResponseRecord]) -> tuple[int | None, int | None, float | None, int]:
    in_toks = [r.input_tokens for r in records]
    out_toks = [r.output_tokens for r in records]
    in_sum = sum(t for t in in_toks if t is not None) if records and all(t is not None for t in in_toks) else None
    out_sum = sum(t for t in out_toks if t is not None) if records and all(t is not None for t in out_toks) else None
    unknown_cost = sum(1 for r in records if r.cost_usd is None)
    cost_sum = sum(r.cost_usd for r in records if r.cost_usd is not None) if records and unknown_cost == 0 else None
    return in_sum, out_sum, cost_sum, unknown_cost


class BenchmarkStrategy(ABC):
    name: str

    def prepare(self, train: list[Question], validation: list[Question], executor: ProviderExecutor) -> dict[str, Any]:
        """Optional fit/calibration hook executed strictly on train/validation (never test)."""
        return {}

    def learned_state(self) -> dict[str, Any]:
        """Plain data describing everything this strategy fitted in prepare(). The runner fingerprints it before the validation pass and
        after the validation and test passes; a strategy that keeps learning while it scores is rejected. Default: nothing is fitted."""
        return {}

    @abstractmethod
    def evaluate_question(self, question: Question, executor: ProviderExecutor) -> QuestionEvaluation:
        """Evaluate one question and return structured telemetry."""
