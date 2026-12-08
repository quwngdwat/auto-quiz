import hashlib
import json
import random
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

from autoquiz import __version__ as APP_VERSION
from autoquiz.core.config import ALL_TARGETS, PROVIDERS
from autoquiz.core.exceptions import RateLimited
from benchmarks.artifact_guard import assert_no_credentials
from benchmarks.cost_tracker import aggregate_costs
from benchmarks.dataset import provenance_level
from benchmarks.image_benchmark import run_image_benchmark
from benchmarks.latency_tracker import summarize_latencies
from benchmarks.ledger import AttemptLedger
from benchmarks.loader import LoadedDataset
from benchmarks.metrics import (
    bootstrap_accuracy_ci,
    bootstrap_accuracy_diff,
    calibration_metrics,
    classification_metrics,
    group_breakdown,
    model_breakdown,
    paired_report,
)
from benchmarks.run_config import ResumeRejected, build_run_config, check_resume, checkpoint_header, config_fingerprint
from benchmarks.schemas.question import Question
from benchmarks.schemas.result import ModelResponseRecord, QuestionEvaluation, StrategySummary
from benchmarks.strategies import (
    AdaptiveWeightingStrategy,
    BenchmarkStrategy,
    DynamicWeightingStrategy,
    FullPipelineStrategy,
    MajorityVotingStrategy,
    SingleModelStrategy,
    WeightedVotingStrategy,
)
from benchmarks.strategies.adaptive_weighting import VARIANTS as ADAPTIVE_VARIANTS
from benchmarks.strategies.base import ProviderExecutor
from benchmarks.testlock import TestLeakageError, assert_fit_data_has_no_test, fingerprint_test_set, state_fingerprint

ALL_STRATEGIES = ("single", "majority", "weighted", "dynamic", "full")
ADAPTIVE_STRATEGIES = tuple(ADAPTIVE_VARIANTS)  # run on request ("research"): each costs one extra pass over train+validation+test


def build_strategies(
    selected: list[str],
    keys: dict[str, str],
    pricing: dict[str, Any],
    dataset_root: Path,
    seed: int,
    single_model: tuple[str, str] = ("groq", "openai/gpt-oss-120b"),
    targets: list[tuple[str, str, str]] | None = None,
    domain_source: str = "classifier",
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
        elif name in ADAPTIVE_STRATEGIES:
            out.append(AdaptiveWeightingStrategy(name, targets=targets, pricing=pricing, domain_source=domain_source))
        elif name == "full":
            out.append(FullPipelineStrategy(keys=keys, pricing=pricing, dataset_root=dataset_root))
        else:
            raise ValueError(f"Unknown strategy '{name}'. Valid choices: {', '.join(ALL_STRATEGIES + ADAPTIVE_STRATEGIES)}")
    return out


def _ordered(questions: list[Question], seed: int) -> list[Question]:
    items = list(questions)
    random.Random(seed).shuffle(items)  # nosec B311 - reproducible question order
    return items


def _checkpoint_meta(config: dict[str, Any]) -> dict[str, Any]:
    """The header line of checkpoint.jsonl: schema, creation time, the full canonical configuration, its fingerprint, the dataset fingerprint,
    the source revision and the strategy mapping (the older plain fields are kept for readers)."""
    return checkpoint_header(config)


def _row_hash(fingerprint: str, row: dict[str, Any]) -> str:
    """Binds a result row to the configuration that produced it, so rows cannot be moved under another header or edited unnoticed.
    shortcut: unkeyed, so someone who rewrites the whole file can recompute it; a keyed MAC would be needed against that."""
    body = json.dumps({"fingerprint": fingerprint, "row": row}, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _row_problem(d: dict[str, Any], config: dict[str, Any], fingerprint: str) -> str | None:
    d = dict(d)
    stored = d.pop("row_hash", None)
    where = f"({d.get('strategy')!r}, {d.get('question_id')!r})"
    if stored is None:
        return f"row {where} has no integrity hash"
    if stored != _row_hash(fingerprint, d):
        return f"row {where} does not match its integrity hash (edited, or written under another configuration)"
    strategy = str(d.get("strategy", ""))
    if strategy.removesuffix(":val") not in config["strategies"]:
        return f"row {where} belongs to a strategy that is not in this configuration"
    return None


def _load_checkpoint(
    path: Path, expected_config: dict[str, Any] | None = None, identity_policy: str = "strict"
) -> dict[tuple[str, str], QuestionEvaluation]:
    """Rows already measured. With `expected_config` the file is verified first: one header, on the first line, that proves the same
    configuration, and every row carries a hash bound to it. Any failure raises ResumeRejected and no row is used. Nothing is rewritten."""
    done: dict[tuple[str, str], QuestionEvaluation] = {}
    if not path.is_file():
        return done
    file_meta: Any = None
    headers, damaged = 0, 0
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except ValueError:
                damaged += 1  # a truncated/damaged line (a crash mid-write) is skipped, never trusted
                continue
            if not isinstance(d, dict):
                damaged += 1
                continue
            if "_meta" in d:
                headers += 1
                if rows or headers > 1:  # a later header would let rows of another run ride under a matching one
                    if expected_config is not None:
                        raise ResumeRejected(
                            "RESUME REJECTED\n\nThe checkpoint has a header that is not the first line, or more than one header.\n"
                            "Start a new experiment instead."
                        )
                file_meta = d["_meta"]
                continue
            rows.append(d)
    if expected_config is not None and (rows or file_meta is not None or damaged):
        check_resume(file_meta, expected_config, identity_policy)  # raises ResumeRejected: no row of another configuration is used
        fingerprint = config_fingerprint(expected_config)
        for d in rows:
            problem = _row_problem(d, expected_config, fingerprint)
            if problem:
                raise ResumeRejected(f"RESUME REJECTED\n\nThe checkpoint cannot be trusted: {problem}.\nStart a new experiment instead.")
    for d in rows:
        d = {k: v for k, v in d.items() if k != "row_hash"}
        try:
            recs = tuple(ModelResponseRecord(**r) for r in d.get("model_responses", []))
            ev = QuestionEvaluation(**{**d, "model_responses": recs})
        except (TypeError, KeyError):
            continue
        done[(ev.strategy, ev.question_id)] = ev
    return done


def _ensure_checkpoint_header(path: Path, meta: dict[str, Any], secrets: tuple[str, ...] = ()) -> None:
    if path.is_file() and path.stat().st_size > 0:
        return
    line = json.dumps({"_meta": meta}, ensure_ascii=False) + "\n"
    assert_no_credentials(line, "checkpoint header", secrets)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(line)
        f.flush()


def _append_checkpoint(path: Path, ev: QuestionEvaluation, fingerprint: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    row = ev.to_dict()
    if fingerprint:
        row = {**row, "row_hash": _row_hash(fingerprint, json.loads(json.dumps(row)))}  # hash what a reader will parse back
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def summarize_strategy(
    name: str,
    test_evals: list[QuestionEvaluation],
    val_evals: list[QuestionEvaluation] | None = None,
    baseline_evals: list[QuestionEvaluation] | None = None,
    seed: int = 42,
    notes: list[str] | None = None,
    questions: dict[str, Question] | None = None,
) -> StrategySummary:
    cls = classification_metrics(test_evals)
    cls["accuracy_ci_95"] = bootstrap_accuracy_ci(test_evals, seed=seed)
    cal = calibration_metrics(test_evals, val_evals=val_evals)
    lat = summarize_latencies(test_evals)
    cost = aggregate_costs(test_evals)
    by_cat = group_breakdown(test_evals, lambda e: e.category)
    by_diff = group_breakdown(test_evals, lambda e: e.difficulty)
    by_mod = model_breakdown(test_evals)
    known = questions or {}
    by_lang = group_breakdown(test_evals, lambda e: known[e.question_id].metadata.get("language", "unknown") if e.question_id in known else "unknown")
    by_type = group_breakdown(test_evals, lambda e: known[e.question_id].question_type if e.question_id in known else "unknown")
    comp = bootstrap_accuracy_diff(baseline_evals, test_evals, seed=seed) if baseline_evals is not None and name != "single" else {}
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
        by_language=by_lang,
        by_question_type=by_type,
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
    experiment_id: str = "",
    ledger: AttemptLedger | None = None,
    cancel: threading.Event | None = None,
    run_config: dict[str, Any] | None = None,
    identity_policy: str = "strict",
) -> dict[str, Any]:
    """Execute strategies reproducibly on identical splits with strict train/val/test isolation.
    `ledger` (if given) is told where each call belongs; `cancel` is set when the run is stopped so in-flight calls stop sending requests."""
    train_qs = _ordered(dataset.by_split("train"), seed)
    val_qs = _ordered(dataset.by_split("validation"), seed)
    test_qs = _ordered(dataset.by_split("test"), seed)
    assert_fit_data_has_no_test(train_qs + val_qs, "run_benchmark")

    config = run_config or build_run_config(dataset, strategies, mock=mock, seed=seed, include_image=include_image, pricing=pricing, keys=keys)
    fingerprint = config_fingerprint(config)
    prior = _load_checkpoint(checkpoint_path, config, identity_policy) if checkpoint_path else {}
    if checkpoint_path:
        _ensure_checkpoint_header(checkpoint_path, _checkpoint_meta(config), tuple(k for k in (keys or {}).values() if k != "local"))
    all_evals: dict[str, list[QuestionEvaluation]] = {}
    val_evals_map: dict[str, list[QuestionEvaluation]] = {}
    prep_info: dict[str, Any] = {}
    interrupted = False
    rate_limit_note = ""
    interruption: dict[str, Any] = {}
    frozen: dict[str, dict[str, Any]] = {}

    def freeze_check(strat: BenchmarkStrategy, stage: str) -> None:
        """What was fitted must not change while the validation and test questions are scored; if it does, the scores are not out-of-sample."""
        entry = frozen[strat.name]
        entry[stage] = state_fingerprint(strat.learned_state())
        if entry[stage] != entry["after_prepare"]:
            entry["unchanged"] = False
            raise TestLeakageError(
                f"{strat.name}: its fitted state changed during the {stage.removeprefix('after_')} pass; scores would not be out-of-sample"
            )

    def where(strategy: str, phase: str, question_id: str = "") -> None:
        if ledger:
            ledger.set_context(strategy, phase, question_id)

    def stop(exc: BaseException, strategy: str, phase: str, question_id: str = "") -> None:
        """The run ends here. The question in flight is not a prediction: it is left out of the results and the checkpoint, so a resume redoes it;
        what was sent for it stays in the ledger."""
        nonlocal interrupted, rate_limit_note, interruption
        interrupted = True
        if cancel:
            cancel.set()
        if isinstance(exc, RateLimited):
            rate_limit_note = str(exc)
        interruption = {"kind": type(exc).__name__, "message": str(exc)[:300], "strategy": strategy, "phase": phase, "question_id": question_id}

    for strat in strategies:
        where(strat.name, "prepare")
        try:
            prep_info[strat.name] = strat.prepare(train_qs, val_qs, executor)
        except (KeyboardInterrupt, RateLimited) as exc:
            stop(exc, strat.name, "prepare")
            break
        frozen[strat.name] = {"after_prepare": state_fingerprint(strat.learned_state()), "unchanged": True}

        # Validation pass (used solely for calibration fitting; never test)
        v_list: list[QuestionEvaluation] = []
        for q in val_qs:
            cached = prior.get((f"{strat.name}:val", q.id))
            if cached is not None:
                v_list.append(cached)
                continue
            where(strat.name, "validation", q.id)
            try:
                ev = strat.evaluate_question(q, executor)
            except (KeyboardInterrupt, RateLimited) as exc:
                stop(exc, strat.name, "validation", q.id)
                break
            v_list.append(ev)
            if checkpoint_path:
                _append_checkpoint(checkpoint_path, QuestionEvaluation(**{**ev.__dict__, "strategy": f"{strat.name}:val"}), fingerprint)
        val_evals_map[strat.name] = v_list
        if interrupted:
            break
        freeze_check(strat, "after_validation")

        # Test pass (frozen weights & calibration; identical test question set)
        t_list: list[QuestionEvaluation] = []
        for q in test_qs:
            cached = prior.get((strat.name, q.id))
            if cached is not None:
                t_list.append(cached)
                continue
            where(strat.name, "test", q.id)
            try:
                ev = strat.evaluate_question(q, executor)
            except (KeyboardInterrupt, RateLimited) as exc:
                stop(exc, strat.name, "test", q.id)
                break
            t_list.append(ev)
            if checkpoint_path:
                _append_checkpoint(checkpoint_path, ev, fingerprint)
        all_evals[strat.name] = t_list
        freeze_check(strat, "after_test")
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
        info = prep_info.get(strat.name) or {}
        if strat.name in ADAPTIVE_STRATEGIES and strat.name in ("confidence", "adaptive") and not info.get("confidence_reports"):
            notes.append("No model reported a confidence, so the confidence term was inactive (fallback 'no_confidence').")
        if strat.name == "dynamic" and prep_info.get("dynamic"):
            notes.append(f"Frozen weight version: {prep_info['dynamic'].get('weight_version')}")
        summ = summarize_strategy(
            strat.name,
            evals,
            val_evals=val_evals_map.get(strat.name),
            baseline_evals=baseline if baseline and len(baseline) == len(evals) else None,
            seed=seed,
            notes=notes,
            questions={q.id: q for q in train_qs + val_qs + test_qs},
        )
        summaries[strat.name] = summ.__dict__

    pairs: dict[str, Any] = {}
    adaptive_done = [n for n in ADAPTIVE_STRATEGIES if all_evals.get(n)]
    for name in adaptive_done:
        for ref in (["adaptive_base"] if name != "adaptive_base" else []) + (
            ["single", "majority", "weighted", "dynamic", "domain"] if name == "adaptive" else []
        ):
            if all_evals.get(ref):
                rep = paired_report(all_evals[ref], all_evals[name], seed=seed)
                if rep:
                    pairs[f"{name} vs {ref}"] = rep

    image_results = None
    img_test = [q for q in dataset.image_questions if q.split == "test"]  # never falls back to train/validation images
    if include_image and img_test and not interrupted:
        where("image_benchmark", "image")
        image_results = run_image_benchmark(
            img_test,
            dataset.path,
            executor,
            keys=keys,
            pricing=pricing,
        )

    metadata = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "software_version": APP_VERSION,
        "dataset_version": dataset.version,
        "dataset_checksum": dataset.checksum,
        "test_fingerprint": fingerprint_test_set(dataset),
        "config_fingerprint": config_fingerprint(config),
        "config": config,
        "frozen_state": frozen,
        "dataset_provenance": dict(Counter(provenance_level(q) for q in dataset.questions + dataset.image_questions)),
        "verification_breakdown": dict(
            sorted(Counter(dataset.ground_truth[q.id]["verification_status"] for q in dataset.questions + dataset.image_questions).items())
        ),
        "unverified_excluded": len(dataset.unverified),
        "dataset_counts": {
            "train": len(train_qs),
            "validation": len(val_qs),
            "test": len(test_qs),
            "image_total": len(dataset.image_questions),
        },
        "pricing_version": pricing.get("version", "unknown"),
        "seed": seed,
        "experiment_id": experiment_id,
        "execution_mode": "mock" if mock else "live",
        "interrupted": interrupted,
        "interruption": interruption,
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
        "paired_comparisons": pairs,
        "image_benchmark": image_results,
    }
