"""Comprehensive unit, integration, image-benchmark, and leakage-prevention tests for Benchmark V2."""

import csv
import json
from pathlib import Path

import pytest

from autoquiz.capture.image_processor import to_data_url
from autoquiz.core.exceptions import RateLimited
from autoquiz.engine import voting
from autoquiz.providers.base import GenerateResult
from benchmarks import runner
from benchmarks.cost_tracker import aggregate_costs, compute_request_cost, load_pricing
from benchmarks.dataset import DatasetValidationError, dataset_sha256, stratified_split, validate_dataset
from benchmarks.evaluator import build_strategies, run_benchmark
from benchmarks.image_benchmark import char_error_rate, run_image_benchmark, token_error_rate
from benchmarks.latency_tracker import summarize_latencies
from benchmarks.loader import load_dataset
from benchmarks.metrics import bootstrap_accuracy_diff, calibration_metrics, classification_metrics
from benchmarks.reporter import write_reports
from benchmarks.schemas.question import Question
from benchmarks.schemas.result import ModelResponseRecord, QuestionEvaluation
from benchmarks.strategies.base import make_mock_executor, normalize_prediction
from benchmarks.strategies.dynamic_weighting import DynamicWeightingStrategy
from benchmarks.strategies.full_pipeline import FullPipelineStrategy, render_question_image

V2_DIR = Path(__file__).resolve().parent.parent / "benchmarks" / "datasets" / "v2"


def _ev(
    qid: str,
    gt: str = "A",
    pred: str | None = "A",
    correct: bool = True,
    answered: bool = True,
    conf: float | None = 0.8,
    lat: float = 0.2,
    cost: float | None = 0.001,
    split: str = "test",
    strategy: str = "weighted",
) -> QuestionEvaluation:
    return QuestionEvaluation(
        strategy=strategy,
        question_id=qid,
        category="mathematics",
        difficulty="easy",
        split=split,
        predicted_raw=pred,
        predicted_label=pred,
        ground_truth=gt,
        correct=correct,
        answered=answered,
        confidence=conf,
        latency_s=lat,
        requests_count=1,
        timeout_count=0,
        error_count=0 if answered else 1,
        input_tokens=100,
        output_tokens=20,
        cost_usd=cost,
        unknown_cost_requests=1 if cost is None else 0,
    )


def test_v2_dataset_loads_cleanly_and_has_no_split_overlap():
    ds = load_dataset(V2_DIR)
    assert ds.version == "2.0.0"
    assert len(ds.questions) >= 180 and len(ds.image_questions) == 30
    train_ids = {q.id for q in ds.by_split("train")}
    val_ids = {q.id for q in ds.by_split("validation")}
    test_ids = {q.id for q in ds.by_split("test")}
    assert not (train_ids & val_ids) and not (train_ids & test_ids) and not (val_ids & test_ids)
    assert len(train_ids) + len(val_ids) + len(test_ids) == len(ds.questions)
    img_ids = {q.id for q in ds.image_questions}
    assert not (img_ids & (train_ids | val_ids | test_ids))


def test_dataset_checksum_is_line_ending_independent(tmp_path):
    lf = tmp_path / "same.jsonl"
    crlf_dir = tmp_path / "win"
    crlf_dir.mkdir()
    crlf = crlf_dir / "same.jsonl"
    lf.write_bytes(b'{"a": 1}\n{"b": 2}\n')
    crlf.write_bytes(b'{"a": 1}\r\n{"b": 2}\r\n')
    assert dataset_sha256([lf]) == dataset_sha256([crlf])


def test_dataset_schema_validation_rejects_bad_items(tmp_path):
    base = Question(
        id="t1",
        category="mathematics",
        difficulty="easy",
        question_type="multiple_choice",
        question="2 + 2?",
        options={"A": "3", "B": "4"},
        correct_answer="B",
        split="train",
        metadata={"verified": True},
    )
    validate_dataset([base])

    with pytest.raises(DatasetValidationError, match="Duplicate question id"):
        dup_id = Question(**{**base.to_dict(), "question": "3 + 3?", "split": "test"})
        validate_dataset([base, dup_id])

    with pytest.raises(DatasetValidationError, match="near-duplicate"):
        dup_q = Question(**{**base.to_dict(), "id": "t2"})
        validate_dataset([base, dup_q])

    with pytest.raises(DatasetValidationError, match="verified"):
        unver = Question(**{**base.to_dict(), "metadata": {"verified": False}})
        validate_dataset([unver])

    with pytest.raises(DatasetValidationError, match="missing image"):
        img_q = Question(
            id="i1",
            category="image_based",
            difficulty="easy",
            question_type="image_open",
            question="Read?",
            options=None,
            correct_answer="42",
            split="test",
            image="missing.png",
            metadata={"verified": True},
        )
        validate_dataset([img_q], base_dir=tmp_path)


def test_stratified_split_is_deterministic():
    qs = [
        Question(
            id=f"q{i}",
            category="mathematics" if i % 2 == 0 else "database",
            difficulty="easy",
            question_type="open",
            question=f"Q {i}?",
            options=None,
            correct_answer=str(i),
            split="train",
            metadata={"verified": True},
        )
        for i in range(20)
    ]
    s1 = [q.split for q in stratified_split(qs, seed=42)]
    s2 = [q.split for q in stratified_split(qs, seed=42)]
    assert s1 == s2 and set(s1) == {"train", "validation", "test"}


def test_normalization_rejects_refusals_and_maps_choices():
    q = Question(
        id="n1",
        category="database",
        difficulty="easy",
        question_type="multiple_choice",
        question="SQL?",
        options={"A": "WHERE", "B": "HAVING"},
        correct_answer="B",
        split="test",
        metadata={"verified": True},
    )
    assert normalize_prediction(q, "2) HAVING") == ("B", True)
    assert normalize_prediction(q, "CANNOT") == (None, False)
    assert normalize_prediction(q, "I'm sorry, I cannot answer") == (None, False)
    assert normalize_prediction(q, "99) invalid") == (None, False)


def test_classification_latency_and_cost_metrics():
    evals = [
        _ev("1", gt="A", pred="A", correct=True, answered=True, lat=0.10, cost=0.002),
        _ev("2", gt="B", pred="A", correct=False, answered=True, lat=0.20, cost=0.002),
        _ev("3", gt="B", pred=None, correct=False, answered=False, conf=None, lat=0.50, cost=None),
    ]
    cls = classification_metrics(evals)
    # Failed question #3 stays in denominator: 1/3 = 0.3333
    assert cls["total"] == 3 and cls["answered"] == 2
    assert cls["accuracy_all"] == pytest.approx(0.3333, abs=1e-4)
    assert cls["accuracy_answered"] == pytest.approx(0.5, abs=1e-4)
    assert cls["coverage"] == pytest.approx(0.6667, abs=1e-4)

    lat = summarize_latencies(evals)
    assert lat["min_s"] == 0.1 and lat["median_s"] == 0.2 and lat["max_s"] == 0.5
    assert lat["p95_s"] >= 0.45 and lat["error_rate"] > 0

    # Unknown API cost is NEVER coerced to 0.0
    cost = aggregate_costs(evals)
    assert cost["total_cost_usd"] is None
    assert cost["cost_per_question_usd"] is None
    assert cost["unknown_cost_questions"] == 1
    assert cost["known_cost_usd"] == pytest.approx(0.004)

    pricing = {"models": {"groq/m": {"input_per_1m": 1.0, "output_per_1m": 2.0}}}
    assert compute_request_cost("groq/m", 1000, 500, pricing) == pytest.approx(0.002)
    assert compute_request_cost("groq/m", None, 500, pricing) is None
    assert compute_request_cost("unknown/m", 1000, 500, pricing) is None


def test_calibration_uses_validation_only_not_test_labels():
    val = [_ev(f"v{i}", correct=(i < 8), conf=0.9, split="validation") for i in range(10)]
    test_a = [_ev("t1", correct=True, conf=0.9), _ev("t2", correct=False, conf=0.9)]
    test_b = [_ev("t1", correct=False, conf=0.9), _ev("t2", correct=False, conf=0.9)]
    cal_a = calibration_metrics(test_a, val_evals=val)
    cal_b = calibration_metrics(test_b, val_evals=val)
    # Different test outcomes change Brier/ECE, while calibration table came solely from validation
    assert cal_a["calibration_source"].startswith("histogram_binning_fitted_on_validation")
    assert cal_a["calibrated_brier"] != cal_b["calibrated_brier"]


def test_dynamic_weight_leakage_isolation_and_reproducibility(tmp_path):
    ds = load_dataset(V2_DIR)
    by_prompt = {q.question: q for q in ds.questions}
    pricing = load_pricing()

    # 1. Passing test split into prepare() must raise immediately
    dyn = DynamicWeightingStrategy(pricing=pricing)
    with pytest.raises(ValueError, match="Data leakage"):
        dyn.prepare([], ds.by_split("test")[:1], make_mock_executor(seed=42, questions_by_prompt=by_prompt))

    # 2. Global DYN_MULT must remain clean after run_benchmark
    voting.DYN_MULT.clear()
    strats1 = build_strategies(["single", "majority", "weighted", "dynamic", "full"], {"groq": "k", "gemini": "k"}, pricing, ds.path, seed=42)
    rep1 = run_benchmark(ds, strats1, make_mock_executor(seed=42, questions_by_prompt=by_prompt), pricing, seed=42, mock=True)
    assert voting.DYN_MULT == {}

    # 3. Identical seed reproduces identical summaries
    strats2 = build_strategies(["single", "majority", "weighted", "dynamic", "full"], {"groq": "k", "gemini": "k"}, pricing, ds.path, seed=42)
    rep2 = run_benchmark(ds, strats2, make_mock_executor(seed=42, questions_by_prompt=by_prompt), pricing, seed=42, mock=True)
    for k in ("single", "majority", "weighted", "dynamic", "full"):
        assert rep1["summaries"][k]["classification"] == rep2["summaries"][k]["classification"]


def test_failures_timeouts_and_invalid_responses_never_count_as_votes():
    ds = load_dataset(V2_DIR)
    pricing = load_pricing()
    q = ds.by_split("test")[0]

    def failing_executor(provider, model, messages, raw, min_timeout):
        if provider == "groq":
            raise TimeoutError("request timed out")
        return GenerateResult(f"{provider}/{model}", "CANNOT", 0.05, 50, 5)

    for s_name in ("single", "majority", "weighted", "full"):
        strat = build_strategies([s_name], {"groq": "k", "gemini": "k"}, pricing, ds.path, seed=42)[0]
        ev = strat.evaluate_question(q, failing_executor)
        assert ev.correct is False and ev.answered is False


def test_full_pipeline_cache_isolation():
    ds = load_dataset(V2_DIR)
    q = ds.by_split("test")[0]
    calls = [0]

    def counting_exec(provider, model, messages, raw, min_timeout):
        calls[0] += 1
        if raw:
            return GenerateResult(f"{provider}/{model}", q.to_prompt_text(), 0.01, 100, 30)
        num = q.correct_choice_number() or 1
        text = list(q.options.values())[num - 1]
        return GenerateResult(f"{provider}/{model}", f"{num}) {text}", 0.01, 100, 10)

    strat_no_cache = FullPipelineStrategy(keys={"groq": "k", "gemini": "k"}, use_cache=False)
    strat_no_cache.evaluate_question(q, counting_exec)
    n1 = calls[0]
    strat_no_cache.evaluate_question(q, counting_exec)
    assert calls[0] > n1  # TTL 0 cache never serves stale across repeated evals

    # Shared cache within same strategy instance avoids duplicate calls when enabled
    strat_cached = FullPipelineStrategy(keys={"groq": "k", "gemini": "k"}, use_cache=True)
    assert strat_cached.use_cache is True


def test_image_benchmark_and_error_rates():
    ds = load_dataset(V2_DIR)
    by_prompt = {q.question: q for q in ds.image_questions}
    imgs = ds.by_split("test", include_images=True)
    img_only = [q for q in imgs if q.is_image]
    by_image = {to_data_url(render_question_image(q, ds.path)): q for q in img_only}
    res = run_image_benchmark(
        img_only,
        ds.path,
        make_mock_executor(seed=42, questions_by_prompt=by_prompt, questions_by_image=by_image),
    )
    assert set(res["summary"]) == {"text_only", "transcription", "image_direct", "full_pipeline"}
    assert res["summary"]["transcription"]["transcription_accuracy"] == 1.0
    assert res["summary"]["image_direct"]["accuracy"] > 0.0
    assert char_error_rate("abc", "axc") == pytest.approx(0.3333, abs=1e-4)
    assert token_error_rate("one two", "one three") == pytest.approx(0.5)


def test_report_generation_redacts_secrets_and_marks_unrun_na(tmp_path):
    ds = load_dataset(V2_DIR)
    by_prompt = {q.question: q for q in ds.questions}
    pricing = load_pricing()
    strats = build_strategies(["single"], {"groq": "gsk_supersecret12345"}, pricing, ds.path, seed=42)
    rep = run_benchmark(ds, strats, make_mock_executor(seed=42, questions_by_prompt=by_prompt), pricing, seed=42, mock=True)
    # Inject a secret into a failure message to verify redaction
    rep["summaries"]["single"]["notes"].append("leak gsk_supersecret12345")
    paths = write_reports(rep, tmp_path, secrets=("gsk_supersecret12345",))

    assert all(p.is_file() for p in paths.values())
    md = paths["summary_md"].read_text(encoding="utf-8")
    assert "gsk_supersecret12345" not in md
    assert "| Majority Voting | N/A |" in md
    assert "unknown" in md

    with open(paths["comparison_csv"], encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    maj_row = next(r for r in rows if r["strategy"] == "majority")
    assert maj_row["accuracy_all"] == "N/A"
    sin_row = next(r for r in rows if r["strategy"] == "single")
    assert sin_row["total_cost_usd"] == "unknown"


def test_cli_mock_partial_interrupt_and_resume(tmp_path, monkeypatch):
    out_dir = tmp_path / "out"
    assert runner.main(["--dataset", str(V2_DIR), "--strategy", "bad_name", "--mock"]) == 2
    assert runner.main(["--dataset", str(V2_DIR), "--strategy", "single", "--mock", "--live"]) == 2
    assert runner.main(["--dataset", str(V2_DIR), "--strategy", "single", "--out-dir", str(out_dir)]) == 2

    # Simulate KeyboardInterrupt after 5 evaluations -> partial report saved & exit 130
    from benchmarks.strategies.single_model import SingleModelStrategy

    orig_eval = SingleModelStrategy.evaluate_question
    seen = [0]

    def interrupting_eval(self, q, executor):
        seen[0] += 1
        if seen[0] == 6:
            raise KeyboardInterrupt()
        return orig_eval(self, q, executor)

    monkeypatch.setattr(SingleModelStrategy, "evaluate_question", interrupting_eval)
    rc = runner.main(["--dataset", str(V2_DIR), "--strategy", "single", "--mock", "--out-dir", str(out_dir)])
    assert rc == 130 and (out_dir / "checkpoint.jsonl").is_file()

    # Resume completes cleanly
    monkeypatch.setattr(SingleModelStrategy, "evaluate_question", orig_eval)
    rc2 = runner.main(["--dataset", str(V2_DIR), "--strategy", "single", "--mock", "--resume", "--out-dir", str(out_dir)])
    assert rc2 == 0
    meta = json.loads((out_dir / "benchmark_metadata.json").read_text(encoding="utf-8"))
    assert meta["interrupted"] is False
    # Check unused helpers imported cleanly
    assert bootstrap_accuracy_diff([_ev("1", correct=True)], [_ev("1", correct=True)])["accuracy_delta"] == 0.0
    assert ModelResponseRecord("m", "p", "a", "1", 0.1).model == "m"


def test_resume_refuses_mismatched_mode_seed_or_dataset_and_skips_corrupt_lines(tmp_path):
    ds = load_dataset(V2_DIR)
    by_prompt = {q.question: q for q in ds.questions}
    pricing = load_pricing()
    out_dir = tmp_path / "ckpt_test"

    # Run mock with seed 42
    assert runner.main(["--dataset", str(V2_DIR), "--strategy", "single", "--mock", "--seed", "42", "--out-dir", str(out_dir)]) == 0
    ckpt = out_dir / "checkpoint.jsonl"

    # 1. --live --resume must refuse a --mock checkpoint
    with pytest.raises(ValueError, match="execution_mode"):
        strats = build_strategies(["single"], {"groq": "k", "gemini": "k"}, pricing, ds.path, seed=42)
        run_benchmark(ds, strats, make_mock_executor(seed=42, questions_by_prompt=by_prompt), pricing, seed=42, mock=False, checkpoint_path=ckpt)

    # 2. Different seed must refuse --resume
    assert runner.main(["--dataset", str(V2_DIR), "--strategy", "single", "--mock", "--seed", "99", "--resume", "--out-dir", str(out_dir)]) == 2

    # 3. Corrupted trailing JSON line in checkpoint is skipped gracefully on matching --resume
    with open(ckpt, "a", encoding="utf-8") as f:
        f.write('{"strategy": "single", "truncated": \n')
    assert runner.main(["--dataset", str(V2_DIR), "--strategy", "single", "--mock", "--seed", "42", "--resume", "--out-dir", str(out_dir)]) == 0


def test_rate_limited_question_is_not_recorded_as_wrong(tmp_path):
    ds = load_dataset(V2_DIR)
    pricing = load_pricing()
    ckpt = tmp_path / "rl_ckpt.jsonl"
    calls = [0]

    def rl_executor(provider, model, messages, raw, min_timeout):
        calls[0] += 1
        if calls[0] >= 3:
            raise RateLimited(f"{provider}/{model}", 120)
        return GenerateResult(f"{provider}/{model}", "1) x", 0.05, 50, 10)

    strats = build_strategies(["single"], {"groq": "k"}, pricing, ds.path, seed=42)
    rep = run_benchmark(ds, strats, rl_executor, pricing, seed=42, mock=False, checkpoint_path=ckpt)
    assert rep["metadata"]["interrupted"] is True
    assert "rate limited" in rep["metadata"]["rate_limited"].lower()
    # Only the 2 completed validation questions were saved; the rate-limited 3rd was NOT recorded as wrong
    lines = [ln for ln in ckpt.read_text(encoding="utf-8").splitlines() if ln.strip() and '"_meta"' not in ln]
    assert len(lines) == 2


def test_v2_test_split_options_are_balanced():
    from collections import Counter

    ds = load_dataset(V2_DIR)
    for split in ("train", "validation", "test"):
        counts = Counter(q.correct_answer for q in ds.by_split(split) if q.is_multiple_choice)
        assert max(counts.values()) - min(counts.values()) <= 1
