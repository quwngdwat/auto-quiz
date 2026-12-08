"""Adaptive strategies inside Benchmark V2: leakage isolation, paired answers, reporting. All provider output here is MOCK."""

import json
import threading
from pathlib import Path

import pytest

from autoquiz.engine import voting
from autoquiz.engine.adaptive import extract_confidence
from autoquiz.providers.base import GenerateResult
from benchmarks import runner
from benchmarks.cost_tracker import load_pricing
from benchmarks.evaluator import ADAPTIVE_STRATEGIES, build_strategies, run_benchmark
from benchmarks.loader import load_dataset
from benchmarks.metrics import bootstrap_accuracy_ci, paired_report
from benchmarks.reporter import render_summary_markdown
from benchmarks.strategies.adaptive_weighting import AdaptiveWeightingStrategy
from benchmarks.strategies.base import invoke_model, make_cached_executor, make_mock_executor
from benchmarks.strategies.dynamic_weighting import DynamicWeightingStrategy
from tests.test_benchmark_v2 import _ev

V2_DIR = Path(__file__).resolve().parent.parent / "benchmarks" / "datasets" / "v2"
KEYS = {"groq": "k", "gemini": "k"}


@pytest.fixture(scope="module")
def run():
    ds = load_dataset(V2_DIR)
    pricing = load_pricing()
    ex = make_mock_executor(seed=42, questions_by_prompt={q.question: q for q in ds.questions})
    names = ["single", "majority", "weighted", "dynamic", *ADAPTIVE_STRATEGIES]
    strategies = build_strategies(names, KEYS, pricing, ds.path, seed=42)
    return ds, strategies, run_benchmark(ds, strategies, make_cached_executor(ex), pricing, seed=42, mock=True)


def test_every_variant_scores_the_whole_test_split(run):
    ds, _s, rep = run
    n = len(ds.by_split("test"))
    for name in ADAPTIVE_STRATEGIES:
        assert len(rep["evaluations"][name]) == n
        assert rep["metadata"]["execution_mode"] == "mock"


def test_each_decision_is_explained_with_normalised_weights(run):
    _ds, _s, rep = run
    for ev in rep["evaluations"]["adaptive"]:
        ex = ev["metadata"]["explanation"]
        assert ev["metadata"]["domain"] == ex["domain"]
        assert sum(m["weight"] for m in ex["models"].values()) == pytest.approx(1.0)
        assert all(m["weight"] >= 0 for m in ex["models"].values())
        assert "no_confidence" in ex["fallbacks"]  # the mock never reports a confidence


def test_log_has_no_secrets_or_prompts(run):
    _ds, _s, rep = run
    blob = json.dumps([e["metadata"] for e in rep["evaluations"]["adaptive"]])
    assert "api_key" not in blob.lower() and "bearer" not in blob.lower()
    q = load_dataset(V2_DIR).by_split("test")[0].question
    assert q not in blob


def test_validation_pass_uses_a_model_that_has_not_seen_validation(run):
    _ds, strategies, _rep = run
    adaptive = next(s for s in strategies if s.name == "adaptive")
    ds, _s2, _r = run
    assert adaptive.val_model.n_obs <= len(ds.by_split("train")) < adaptive.test_model.n_obs


def test_dynamic_validation_pass_uses_train_only_multipliers(run):
    ds, strategies, _rep = run
    dyn = next(s for s in strategies if s.name == "dynamic")
    assert dyn.train_multipliers and dyn.train_multipliers != dyn.dyn_multipliers
    q = ds.by_split("validation")[0]
    ex = make_mock_executor(seed=42, questions_by_prompt={x.question: x for x in ds.questions})
    ev = dyn.evaluate_question(q, ex)
    prev = dict(voting.DYN_MULT)
    voting.DYN_MULT.clear()
    voting.DYN_MULT.update(dyn.train_multipliers)
    try:
        expected = {f"{p}/{m}": round(voting.wt(f"{p}/{m}"), 4) for p, m, _k in dyn.targets}
    finally:
        voting.DYN_MULT.clear()
        voting.DYN_MULT.update(prev)
    assert ev.metadata["weights"] == expected
    assert dyn.dyn_multipliers != dyn.train_multipliers  # restored for the test pass
    assert voting.DYN_MULT == {}


def test_prepare_rejects_test_questions():
    ds = load_dataset(V2_DIR)
    strat = AdaptiveWeightingStrategy("adaptive")
    ex = make_mock_executor(seed=1)
    with pytest.raises(ValueError, match="Data leakage"):
        strat.prepare([], ds.by_split("test")[:1], ex)
    with pytest.raises(RuntimeError, match="prepare"):
        strat.evaluate_question(ds.by_split("test")[0], ex)


def test_unknown_variant_and_domain_source_are_rejected():
    with pytest.raises(ValueError, match="Unknown adaptive variant"):
        AdaptiveWeightingStrategy("nope")
    with pytest.raises(ValueError, match="domain_source"):
        AdaptiveWeightingStrategy("adaptive", domain_source="oracle")


def test_metadata_domain_source_uses_the_dataset_category():
    ds = load_dataset(V2_DIR)
    q = ds.by_split("train")[0]
    assert AdaptiveWeightingStrategy("domain", domain_source="metadata").domain_of(q) == q.category


def test_shared_executor_answers_each_prompt_once_across_strategies():
    ds = load_dataset(V2_DIR)
    calls = []
    lock = threading.Lock()
    inner = make_mock_executor(seed=3, questions_by_prompt={q.question: q for q in ds.questions})

    def counting(provider, model, messages, raw, min_timeout):
        with lock:
            calls.append((provider, model, json.dumps(messages)))
        return inner(provider, model, messages, raw, min_timeout)

    q = ds.by_split("train")[:3]
    shared = make_cached_executor(counting)
    for name in ("domain", "adaptive", "complementarity"):
        AdaptiveWeightingStrategy(name)._observe(q, shared)
    assert calls and len(calls) == len(set(calls))  # every (model, prompt) pair was fetched exactly once


def test_cached_executor_does_not_cache_failures():
    state = {"n": 0}

    def flaky(provider, model, messages, raw, min_timeout):
        state["n"] += 1
        if state["n"] == 1:
            raise RuntimeError("transient")
        return GenerateResult("m", "ANSWER: 1) x", 0.1)

    ex = make_cached_executor(flaky)
    with pytest.raises(RuntimeError):
        ex("p", "m", [{"role": "user", "content": "q"}], False, 0.0)
    assert ex("p", "m", [{"role": "user", "content": "q"}], False, 0.0).text == "ANSWER: 1) x"


def test_paired_comparisons_cover_the_ablation_and_sum_to_the_test_split(run):
    ds, _s, rep = run
    pairs = rep["paired_comparisons"]
    assert "adaptive vs adaptive_base" in pairs and "adaptive vs weighted" in pairs and "domain vs adaptive_base" in pairs
    n = len(ds.by_split("test"))
    p = pairs["adaptive vs adaptive_base"]
    assert p["paired_n"] == n and sum(r["n"] for r in p["by_category"].values()) == n
    lo, hi = p["ci_95"]
    assert lo <= p["accuracy_delta"] <= hi + 1e-9


def test_summaries_carry_a_bootstrap_ci_and_say_when_confidence_was_inactive(run):
    _ds, _s, rep = run
    summ = rep["summaries"]["adaptive"]
    lo, hi = summ["classification"]["accuracy_ci_95"]
    assert lo <= summ["classification"]["accuracy_all"] <= hi
    assert any("No model reported a confidence" in n for n in summ["notes"])
    assert not rep["summaries"]["domain"]["notes"] or all("confidence" not in n for n in rep["summaries"]["domain"]["notes"])


def test_markdown_lists_adaptive_rows_paired_table_and_keeps_legacy_na_rows(run):
    _ds, _s, rep = run
    md = render_summary_markdown(rep)
    assert "Adaptive: full (proposed)" in md and "## Paired comparisons (test split)" in md
    assert "MOCK SIMULATION" in md and "Difference by domain" in md
    assert "| Full Pipeline | N/A |" in md


def test_bootstrap_ci_is_deterministic_and_empty_safe():
    evs = [_ev(str(i), correct=i % 3 != 0) for i in range(30)]
    assert bootstrap_accuracy_ci(evs, seed=1) == bootstrap_accuracy_ci(evs, seed=1)
    lo, hi = bootstrap_accuracy_ci(evs, seed=1)
    assert 0 < lo < hi < 1
    assert bootstrap_accuracy_ci([]) is None


def test_paired_report_refuses_mismatched_questions():
    a, b = [_ev("1"), _ev("2")], [_ev("1"), _ev("3")]
    assert paired_report(a, b) == {}


def test_confidence_is_read_only_when_the_model_wrote_it():
    assert extract_confidence('{"answer": "A", "confidence": 0.7}') == 0.7
    assert extract_confidence("ANSWER: 2) x\nCONFIDENCE: 85%") == 0.85
    assert extract_confidence("ANSWER: 2) x") is None
    assert extract_confidence("confidence: 400") is None


def test_invoke_model_records_reported_confidence():
    ds = load_dataset(V2_DIR)
    q = ds.by_split("train")[0]

    def ex(provider, model, messages, raw, min_timeout):
        return GenerateResult("m", "ANSWER: 1) x\nCONFIDENCE: 60%", 0.1)

    assert invoke_model(ex, "groq", "m", q, {}).confidence == 0.6


def test_cli_accepts_research_alias_and_rejects_unknown_names():
    assert runner.parse_strategies("research")[:4] == ["single", "majority", "weighted", "dynamic"]
    assert "adaptive" in runner.parse_strategies("research")
    assert runner.parse_strategies("all") == ["single", "majority", "weighted", "dynamic", "full"]
    with pytest.raises(ValueError, match="Invalid strategy"):
        runner.parse_strategies("adaptiv")


def test_dynamic_strategy_still_refuses_test_in_prepare():
    ds = load_dataset(V2_DIR)
    with pytest.raises(ValueError, match="Data leakage"):
        DynamicWeightingStrategy().prepare([], ds.by_split("test")[:1], make_mock_executor())


def test_no_valid_vote_is_an_unanswered_question_not_a_crash():
    ds = load_dataset(V2_DIR)

    def silent(provider, model, messages, raw, min_timeout):
        return GenerateResult("m", "I cannot tell.", 0.1)

    strat = AdaptiveWeightingStrategy("adaptive")
    strat.prepare(ds.by_split("train")[:4], ds.by_split("validation")[:2], silent)  # nothing usable: empty fit, still fine
    ev = strat.evaluate_question(ds.by_split("test")[0], silent)
    assert ev.answered is False and ev.correct is False and ev.stage_failures == {"voting": "no valid votes"}
