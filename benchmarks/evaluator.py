import json
import random
import time
from pathlib import Path
from typing import Any

from autoquiz import __version__ as APP_VERSION
from autoquiz.core.config import ALL_TARGETS, PROVIDERS
from autoquiz.core.exceptions import RateLimited
from benchmarks.cost_tracker import aggregate_costs
from benchmarks.image_benchmark import run_image_benchmark
from benchmarks.latency_tracker import summarize_latencies
from benchmarks.loader import LoadedDataset
from benchmarks.metrics import (
    bootstrap_accuracy_diff,
    calibration_metrics,
    classification_metrics,
    group_breakdown,
    model_breakdown,
)
from benchmarks.schemas.question import Question
from benchmarks.schemas.result import ModelResponseRecord, QuestionEvaluation, StrategySummary
from benchmarks.strategies import (
    BenchmarkStrategy,
    DynamicWeightingStrategy,
    FullPipelineStrategy,
    MajorityVotingStrategy,
    SingleModelStrategy,
    WeightedVotingStrategy,
)
from benchmarks.strategies.base import ProviderExecutor

ALL_STRATEGIES = ("single", "majority", "weighted", "dynamic", "full")


def build_strategies(
    selected: list[str],
    keys: dict[str, str],
    pricing: dict[str, Any],
    dataset_root: Path,
    seed: int,
    single_model: tuple[str, str] = ("groq", "openai/gpt-oss-120b"),
    targets: list[tuple[str, str, str]] | None = None,
) -> list[BenchmarkStrategy]:
    out: list[BenchmarkStrategy] = []
    for name in selected:
        if name == "single":
            out.append(SingleModelStrategy(target=single_model, pricing=pricing))
        elif name == "majority":
            out.append(MajorityVotingStrategy(targets=targets, pricing=pricing, seed=seed))
        elif name == "weighted":
            out.append(WeightedVotingStrategy(targets=targets, pricing=pricing))
        elif name == "dynamic":
            out.append(DynamicWeightingStrategy(targets=targets, pricing=pricing))
        elif name == "full":
            out.append(FullPipelineStrategy(keys=keys, pricing=pricing, dataset_root=dataset_root))
        else:
            raise ValueError(f"Unknown strategy '{name}'. Valid choices: {', '.join(ALL_STRATEGIES)}")
    return out


def _ordered(questions: list[Question], seed: int) -> list[Question]:
    items = list(questions)
    random.Random(seed).shuffle(items)  # nosec B311 - reproducible question order
    return items


def _checkpoint_meta(dataset: LoadedDataset, seed: int, mock: bool) -> dict[str, Any]:
    return {
        "execution_mode": "mock" if mock else "live",
        "seed": seed,
        "dataset_version": dataset.version,
        "dataset_checksum": dataset.checksum,
    }


def _load_checkpoint(path: Path, expected_meta: dict[str, Any] | None = None) -> dict[tuple[str, str], QuestionEvaluation]:
    done: dict[tuple[str, str], QuestionEvaluation] = {}
    if not path.is_file():
        return done
    file_meta: dict[str, Any] | None = None
    has_rows = False
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except ValueError:
                continue  # skip truncated/damaged trailing line on crash
            if not isinstance(d, dict):
                continue
            if "_meta" in d:
                file_meta = d["_meta"]
                continue
            has_rows = True
            try:
                recs = tuple(ModelResponseRecord(**r) for r in d.get("model_responses", []))
                ev = QuestionEvaluation(**{**d, "model_responses": recs})
            except (TypeError, KeyError):
                continue
            done[(ev.strategy, ev.question_id)] = ev
    if expected_meta is not None and (has_rows or file_meta is not None):
        if file_meta is None:
            raise ValueError("Checkpoint has no metadata header; refusing --resume to avoid mixing runs.")
        for key in ("execution_mode", "seed", "dataset_checksum"):
            if file_meta.get(key) != expected_meta.get(key):
                raise ValueError(
                    f"Checkpoint mismatch on {key}: checkpoint has {file_meta.get(key)!r}, "
                    f"current run has {expected_meta.get(key)!r}. Refusing --resume."
                )
    return done


def _ensure_checkpoint_header(path: Path, meta: dict[str, Any]) -> None:
    if path.is_file() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"_meta": meta}, ensure_ascii=False) + "\n")
        f.flush()


def _append_checkpoint(path: Path, ev: QuestionEvaluation) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(ev.to_dict(), ensure_ascii=False) + "\n")
        f.flush()


def summarize_strategy(
    name: str,
    test_evals: list[QuestionEvaluation],
    val_evals: list[QuestionEvaluation] | None = None,
    baseline_evals: list[QuestionEvaluation] | None = None,
    seed: int = 42,
    notes: list[str] | None = None,
) -> StrategySummary:
    cls = classification_metrics(test_evals)
    cal = calibration_metrics(test_evals, val_evals=val_evals)
    lat = summarize_latencies(test_evals)
    cost = aggregate_costs(test_evals)
    by_cat = group_breakdown(test_evals, lambda e: e.category)
    by_diff = group_breakdown(test_evals, lambda e: e.difficulty)
    by_mod = model_breakdown(test_evals)
    comp = (
        bootstrap_accuracy_diff(baseline_evals, test_evals, seed=seed)
        if baseline_evals is not None and name != "single"
        else {}
    )
    return StrategySummary(
        strategy=name,
        evaluated_n=len(test_evals),
        answered_n=cls["answered"],
        failed_n=len(test_evals) - cls["answered"],
        classification=cls,
        calibration=cal,
        latency=lat,
        cost=cost,
        by_category=by_cat,
        by_difficulty=by_diff,
        by_model=by_mod,
        baseline_comparison=comp,
        notes=notes or [],
    )


def run_benchmark(
    dataset: LoadedDataset,
    strategies: list[BenchmarkStrategy],
    executor: ProviderExecutor,
    pricing: dict[str, Any],
    seed: int = 42,
    mock: bool = True,
    include_image: bool = False,
    checkpoint_path: Path | None = None,
    keys: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Execute strategies reproducibly on identical splits with strict train/val/test isolation."""
    train_qs = _ordered(dataset.by_split("train"), seed)
    val_qs = _ordered(dataset.by_split("validation"), seed)
    test_qs = _ordered(dataset.by_split("test"), seed)

    expected_meta = _checkpoint_meta(dataset, seed, mock)
    prior = _load_checkpoint(checkpoint_path, expected_meta) if checkpoint_path else {}
    if checkpoint_path:
        _ensure_checkpoint_header(checkpoint_path, expected_meta)
    all_evals: dict[str, list[QuestionEvaluation]] = {}
    val_evals_map: dict[str, list[QuestionEvaluation]] = {}
    prep_info: dict[str, Any] = {}
    interrupted = False
    rate_limit_note = ""

    for strat in strategies:
        try:
            prep_info[strat.name] = strat.prepare(train_qs, val_qs, executor)
        except (KeyboardInterrupt, RateLimited) as exc:
            interrupted = True
            if isinstance(exc, RateLimited):
                rate_limit_note = str(exc)
            break

        # Validation pass (used solely for calibration fitting; never test)
        v_list: list[QuestionEvaluation] = []
        for q in val_qs:
            cached = prior.get((f"{strat.name}:val", q.id))
            if cached is not None:
                v_list.append(cached)
                continue
            try:
                ev = strat.evaluate_question(q, executor)
            except (KeyboardInterrupt, RateLimited) as exc:
                interrupted = True
                if isinstance(exc, RateLimited):
                    rate_limit_note = str(exc)
                break
            v_list.append(ev)
            if checkpoint_path:
                _append_checkpoint(checkpoint_path, QuestionEvaluation(**{**ev.__dict__, "strategy": f"{strat.name}:val"}))
        val_evals_map[strat.name] = v_list
        if interrupted:
            break

        # Test pass (frozen weights & calibration; identical test question set)
        t_list: list[QuestionEvaluation] = []
        for q in test_qs:
            cached = prior.get((strat.name, q.id))
            if cached is not None:
                t_list.append(cached)
                continue
            try:
                ev = strat.evaluate_question(q, executor)
            except (KeyboardInterrupt, RateLimited) as exc:
                interrupted = True
                if isinstance(exc, RateLimited):
                    rate_limit_note = str(exc)
                break
            t_list.append(ev)
            if checkpoint_path:
                _append_checkpoint(checkpoint_path, ev)
        all_evals[strat.name] = t_list
        if interrupted:
            break

    baseline = all_evals.get("single")
    summaries: dict[str, dict[str, Any]] = {}
    for strat in strategies:
        evals = all_evals.get(strat.name, [])
        if not evals:
            continue
        notes = []
        if len(evals) < len(test_qs):
            notes.append(f"Incomplete run: {len(evals)}/{len(test_qs)} test questions evaluated.")
        if strat.name == "dynamic" and prep_info.get("dynamic"):
            notes.append(f"Frozen weight version: {prep_info['dynamic'].get('weight_version')}")
        summ = summarize_strategy(
            strat.name, evals,
            val_evals=val_evals_map.get(strat.name),
            baseline_evals=baseline if baseline and len(baseline) == len(evals) else None,
            seed=seed, notes=notes,
        )
        summaries[strat.name] = summ.__dict__

    image_results = None
    if include_image and dataset.image_questions and not interrupted:
        img_test = [q for q in dataset.image_questions if q.split == "test"] or dataset.image_questions
        image_results = run_image_benchmark(
            img_test, dataset.path, executor, keys=keys, pricing=pricing,
        )

    metadata = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "software_version": APP_VERSION,
        "dataset_version": dataset.version,
        "dataset_checksum": dataset.checksum,
        "dataset_counts": {
            "train": len(train_qs), "validation": len(val_qs), "test": len(test_qs),
            "image_total": len(dataset.image_questions),
        },
        "pricing_version": pricing.get("version", "unknown"),
        "seed": seed,
        "execution_mode": "mock" if mock else "live",
        "interrupted": interrupted,
        "rate_limited": rate_limit_note,
        "strategies_requested": [s.name for s in strategies],
        "strategies_completed": list(summaries),
        "models_configured": [f"{p}/{m}" for p, m, _k in ALL_TARGETS if p in ("groq", "gemini")],
        "providers_configured": {p: PROVIDERS[p]["url"] for p in ("groq", "gemini", "openrouter", "cohere", "ollama")},
        "preparation": prep_info,
    }

    return {
        "metadata": metadata,
        "summaries": summaries,
        "evaluations": {k: [e.to_dict() for e in v] for k, v in all_evals.items()},
        "image_benchmark": image_results,
    }
