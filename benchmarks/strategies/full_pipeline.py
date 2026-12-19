import queue
import tempfile
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from autoquiz.core.config import MODES, PROVIDERS
from autoquiz.core.exceptions import RateLimited
from autoquiz.engine.pipeline import Solver
from autoquiz.storage.cache import TTLCache
from autoquiz.storage.history_store import HistoryStore
from autoquiz.storage.metrics import Metrics
from benchmarks.cost_tracker import compute_request_cost
from benchmarks.schemas.question import Question
from benchmarks.schemas.result import ModelResponseRecord, QuestionEvaluation
from benchmarks.strategies.base import (
    DEFAULT_BENCHMARK_TARGETS,
    BenchmarkStrategy,
    ProviderExecutor,
    aggregate_tokens_and_cost,
    normalize_prediction,
)


def render_question_image(q: Question, dataset_root: Path | None = None) -> Image.Image:
    """Return the benchmark image on disk or render a clean RGB card for text questions."""
    if q.image and dataset_root is not None:
        p = dataset_root / q.image
        if p.is_file():
            return Image.open(p).convert("RGB")
    img = Image.new("RGB", (960, 440), (245, 247, 250))
    draw = ImageDraw.Draw(img)
    y = 40
    for line in q.to_prompt_text().splitlines():
        draw.text((40, y), line, fill=(20, 24, 34))
        y += 38
    return img


class FullPipelineStrategy(BenchmarkStrategy):
    """Evaluates the complete production autoquiz.engine.pipeline.Solver flow."""

    name = "full"

    def __init__(
        self,
        keys: dict[str, str] | None = None,
        pricing: dict[str, Any] | None = None,
        dataset_root: Path | None = None,
        mode_index: int = 1,
        use_cache: bool = False,
        has_ocr: bool = False,
    ):
        self.keys = dict(keys) if keys is not None else {p: "mock-key" for p in PROVIDERS}
        self.pricing = pricing or {}
        self.dataset_root = dataset_root
        self.mode_index = mode_index
        self.use_cache = use_cache
        self.has_ocr = has_ocr

    def evaluate_question(self, question: Question, executor: ProviderExecutor) -> QuestionEvaluation:
        records: list[ModelResponseRecord] = []
        stage_failures: dict[str, str] = {}
        rate_limited: list[RateLimited] = []
        img = render_question_image(question, self.dataset_root)

        def llm_adapter(provider, _key, model, messages, raw=False, min_timeout=0, cancelled=None, observer=None):
            if cancelled and cancelled():
                raise RuntimeError("cancelled")
            name = f"{provider}/{model}"
            t0 = time.monotonic()
            try:
                res = executor(provider, model, messages, raw, min_timeout)
                if not raw:
                    records.append(
                        ModelResponseRecord(
                            model=name,
                            provider=provider,
                            raw_answer=res.text,
                            normalized_key=None,
                            latency_s=res.seconds if res.seconds > 0 else (time.monotonic() - t0),
                            input_tokens=res.input_tokens,
                            output_tokens=res.output_tokens,
                            cost_usd=compute_request_cost(name, res.input_tokens, res.output_tokens, self.pricing),
                        )
                    )
                return res.name, res.text, res.seconds
            except RateLimited as e:
                rate_limited.append(e)
                raise
            except Exception as e:
                msg = str(e)
                is_to = "timed out" in msg.lower() or "timeout" in msg.lower()
                if not raw:
                    records.append(
                        ModelResponseRecord(
                            model=name,
                            provider=provider,
                            raw_answer=None,
                            normalized_key=None,
                            latency_s=time.monotonic() - t0,
                            timed_out=is_to,
                            error=msg[:200],
                        )
                    )
                else:
                    stage_failures[f"transcription:{name}"] = msg[:200]
                raise

        events: queue.Queue = queue.Queue()
        with tempfile.TemporaryDirectory() as tmp_dir:
            solver = Solver(
                capture=lambda _r: img,
                history=HistoryStore(enabled=False),
                metrics=Metrics(path=str(Path(tmp_dir) / "metrics.json")),
                cache=TTLCache() if self.use_cache else TTLCache(ttl=0.0, max_entries=1),
                llm=llm_adapter,
                events=events,
                list_local_models=lambda: [],
                has_ocr=self.has_ocr,
            )
            allowed = sorted({p for p, _m, _k in DEFAULT_BENCHMARK_TARGETS if self.keys.get(p)})
            solver.opts = {
                "keys": self.keys,
                "allowed": allowed,
                "region": None,
                "model": "Auto (race all)",
                "mode": MODES[self.mode_index],
                "sound": False,
            }

            t0 = time.monotonic()
            solver.running.set()
            try:
                solver.solve_once()
            finally:
                solver.close()
            wall_s = round(max(time.monotonic() - t0, max((r.latency_s for r in records), default=0.0)), 4)

        while not events.empty():
            kind, val = events.get_nowait()
            if kind == "log" and (str(val).startswith("[error]") or str(val).startswith("[skipped]")):
                stage_failures[f"pipeline_{len(stage_failures)}"] = str(val)

        rec = solver.last
        in_tok, out_tok, cost, unk_cost = aggregate_tokens_and_cost(records)
        to_cnt = sum(1 for r in records if r.timed_out)
        err_cnt = sum(1 for r in records if r.error)

        if not rec or not rec.get("final"):
            if rate_limited and not any(r.raw_answer for r in records):
                raise rate_limited[0]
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
                error_count=max(1, err_cnt),
                input_tokens=in_tok,
                output_tokens=out_tok,
                cost_usd=cost,
                unknown_cost_requests=unk_cost,
                model_responses=tuple(records),
                stage_failures=stage_failures or {"pipeline": "no final answer"},
            )

        raw_final = str(rec["final"])
        label, ok = normalize_prediction(question, raw_final)
        conf_pct = rec.get("confidence")
        conf = round(float(conf_pct) / 100.0, 4) if conf_pct is not None else None
        return QuestionEvaluation(
            strategy=self.name,
            question_id=question.id,
            category=question.category,
            difficulty=question.difficulty,
            split=question.split,
            predicted_raw=raw_final,
            predicted_label=label,
            ground_truth=question.correct_answer,
            correct=ok,
            answered=label is not None,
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
            metadata={"final_key": rec.get("final_key"), "mode": rec.get("mode")},
        )
