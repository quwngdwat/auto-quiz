"""P0.2: the maximum number of HTTP requests in a live plan comes from the real retry layers and is never below what is actually sent.
HTTP is faked with hand-written replies; nothing is recorded provider traffic and no network is used."""

# ruff: noqa: F811  (fixtures imported from other test modules)

import json
import re
import threading

import pytest

from autoquiz.core.exceptions import Cancelled, RateLimited
from autoquiz.providers import base, registry
from autoquiz.providers.base import ChatProvider
from benchmarks import live_plan, runner
from benchmarks.http_bound import EXECUTOR_CALLS_PER_LOGICAL_CALL, max_http_requests, provider_policy
from benchmarks.ledger import AttemptLedger, ledgered
from benchmarks.loader import load_dataset
from benchmarks.request_budget import RequestBudget, RequestBudgetExhausted
from benchmarks.strategies.base import invoke_model, make_cached_executor, make_live_executor
from tests.test_live_cli import api, argv, plan_only  # noqa: F401
from tests.test_parameter_fallback import REJECT
from tests.test_rate_limit_evidence import V2_DIR, Reply, cli, dataset, ledger_of, live, ok_body  # noqa: F401

R503, R429 = Reply(503), Reply(429, headers={"retry-after": "1"}, text="slow down")


def ok(n=1):
    return Reply(200, ok_body(n, "1) a"))


def bound(provider="groq", calls=1, hits=0, strategies=("single",)):
    return max_http_requests([{"provider": provider, "calls": calls, "cache_hits": hits}], list(strategies))[0]


def transport(monkeypatch, replies):
    """Hand out `replies` in order (the last one repeats) and count every HTTP request sent."""
    queue, sent = list(replies), []

    def post(url, headers=None, json=None, timeout=None, **kw):
        sent.append(json)
        step = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(step, BaseException):
            raise step
        return step

    monkeypatch.setattr(base.SESSION, "post", post)
    monkeypatch.setattr(ChatProvider, "backoff_base", 0.001)
    monkeypatch.setattr("benchmarks.strategies.base.time.sleep", lambda _s: None)
    return sent


@pytest.fixture(scope="module")
def question():
    return load_dataset(V2_DIR).questions[0]


def logical_call(model, question, executor=None, ledger=None):
    ledger = ledger or AttemptLedger()
    run = executor or ledgered(make_live_executor({"groq": "k" * 12}), ledger)
    try:
        invoke_model(run, "groq", model, question, {})
    except RateLimited:
        pass
    return ledger


# ---- the layers ----
def test_the_policy_is_read_from_the_provider_not_assumed():
    groq, ollama = provider_policy("groq")[0], provider_policy("ollama")[0]
    assert (groq.max_retries, groq.parameter_fallback) == (registry.get("groq").max_retries, True)
    assert groq.http_per_executor_call == 2 * (1 + groq.max_retries)  # a fallback is a second _post with its own retry budget
    assert groq.http_per_logical_call == EXECUTOR_CALLS_PER_LOGICAL_CALL * groq.http_per_executor_call
    assert (ollama.max_retries, ollama.parameter_fallback) == (0, False) and ollama.http_per_logical_call == 2
    assert provider_policy("gemini")[0].parameter_fallback is True


def test_more_retries_raise_the_bound(monkeypatch):
    before = bound()
    monkeypatch.setattr(registry.get("groq"), "max_retries", 5)
    assert bound() > before and bound() == 2 * 2 * 6


@pytest.mark.parametrize(
    ("calls", "hits", "provider", "expected"),
    [(1, 0, "groq", 12), (10, 0, "groq", 120), (10, 4, "groq", 168), (3, 0, "ollama", 6), (0, 0, "groq", 0), (1, 1, "gemini", 24)],
)
def test_the_bound_is_calls_plus_cache_hits_times_the_layers(calls, hits, provider, expected):
    assert bound(provider, calls, hits) == expected


def test_an_unknown_provider_or_retry_path_gives_no_bound_and_a_reason(monkeypatch):
    assert bound("nonesuch") is None and "not registered" in max_http_requests([{"provider": "nonesuch", "calls": 1, "cache_hits": 0}], [])[1][0]
    monkeypatch.setattr(type(registry.get("groq")), "_post", lambda self, *a, **k: None)
    value, reasons = max_http_requests([{"provider": "groq", "calls": 1, "cache_hits": 0}], ["single"])
    assert value is None and "overrides _post" in reasons[0]


def test_a_provider_without_max_retries_gives_no_bound(monkeypatch):
    monkeypatch.setattr(registry.get("groq"), "max_retries", None)
    assert bound() is None


def test_the_full_pipeline_has_no_provable_bound_whatever_else_is_selected():
    value, reasons = max_http_requests([{"provider": "groq", "calls": 5, "cache_hits": 0}], ["single", "full"])
    assert value is None and "full" in reasons[0] and "Solver" in reasons[0]
    assert bound(strategies=("single", "majority", "weighted", "dynamic")) == 12


# ---- the estimate is never below what is really sent ----
SCENARIOS = {
    "no retry": ("m", [ok()], 1),
    "provider retry once": ("m", [R503, ok()], 2),
    "provider retry to the maximum": ("m", [R503], 3),
    "rate limited, short wait: the call is repeated": ("m", [R429, ok()], 2),
    "rate limited combined with a provider retry": ("m", [R503, R429, R503, R503, ok()], 5),
    "groq 400 fallback": ("qwen/qwen3-32b", [REJECT, ok()], 2),
    "fallback and then the maximum of retries": ("qwen/qwen3-32b", [R503, R503, REJECT, R503, R503, R503], 6),
    "fallback, a short rate limit, fallback again": ("qwen/qwen3-32b", [REJECT, R429, REJECT, R503, ok()], 5),
}


@pytest.mark.parametrize("name", SCENARIOS)
def test_the_bound_is_never_below_the_requests_actually_sent(monkeypatch, question, name):
    model, replies, actual = SCENARIOS[name]
    sent = transport(monkeypatch, replies)
    ledger = logical_call(model, question)
    recorded = sum(len(e["attempts"]) for e in ledger.entries)
    assert len(sent) == recorded == actual, "the ledger records exactly the requests that were sent"
    assert bound() >= actual


def test_a_cache_hit_sends_nothing_but_a_failed_first_call_makes_the_next_one_a_miss(monkeypatch, question):
    sent = transport(monkeypatch, [ok()])
    cached = make_cached_executor(ledgered(make_live_executor({"groq": "k" * 12}), AttemptLedger()))
    logical_call("m", question, cached)
    logical_call("m", question, cached)
    assert len(sent) == 1  # the second logical call was a cache hit
    assert bound(calls=1, hits=1) == 24 >= len(sent)

    sent = transport(monkeypatch, [R503])  # failures are never cached: the "hit" would have been a real, failing request
    cached = make_cached_executor(ledgered(make_live_executor({"groq": "k" * 12}), AttemptLedger()))
    logical_call("m", question, cached)
    logical_call("m", question, cached)
    assert len(sent) == 6 and bound(calls=1, hits=1) >= len(sent)
    assert bound(calls=1, hits=0) >= 3  # the hit really is needed in the bound: one call alone could not cover both


# ---- the plan ----
def plan_for(dataset, strategies, *, share=False, cap=None, keys=None, tmp="/nonexistent"):
    from pathlib import Path

    return live_plan.build_plan(
        dataset,
        strategies,
        keys or {"groq": "k", "gemini": "k", "ollama": "local"},
        {},
        seed=42,
        domain_source="classifier",
        include_image=False,
        share_responses=share,
        resume=False,
        out_dir=Path(tmp),
        max_http_requests_cap=cap,
    )


def test_the_plan_separates_logical_calls_http_requests_and_cache_hits(dataset):
    plain = plan_for(dataset, ["majority", "weighted"])
    shared = plan_for(dataset, ["majority", "weighted"], share=True)
    assert plain["cache_hits"] == 0 and plain["logical_calls"] == plain["estimated_http_requests"]
    assert shared["cache_hits"] > 0 and shared["estimated_http_requests"] < plain["estimated_http_requests"]
    assert shared["logical_calls"] == plain["logical_calls"]  # sharing saves requests, not questions asked
    assert shared["logical_calls"] == shared["estimated_http_requests"] + shared["cache_hits"]
    per_model = {m["model"]: m for m in shared["models"] if m["key"] != "missing"}
    assert shared["max_http_requests"] == sum(
        (m["calls"] + m["cache_hits"]) * provider_policy(m["provider"])[0].http_per_logical_call for m in per_model.values()
    )
    assert shared["max_http_requests"] >= plain["estimated_http_requests"]


def test_a_plan_without_full_is_bounded_and_allowed(dataset):
    plan = plan_for(dataset, ["single"])
    assert plan["max_http_requests"] == plan["worst_case_http_requests"] == plan["estimated_http_requests"] * 12
    assert plan["live_allowed"] and not plan["max_http_requests_unprovable"]


def test_a_plan_with_full_is_unknown_and_not_allowed_without_a_cap(dataset):
    plan = plan_for(dataset, ["single", "full"])
    assert plan["max_http_requests"] is None and not plan["live_allowed"] and "full" in plan["max_http_requests_unprovable"][0]
    assert "--max-http-requests" in plan["live_blocked_reason"]
    text = live_plan.render_plan(plan)
    assert "UNKNOWN, cannot be proven" in text and "LIVE RUN NOT ALLOWED" in text


def test_a_cap_makes_an_unprovable_plan_runnable_and_a_too_small_cap_refuses_a_provable_one(dataset):
    assert plan_for(dataset, ["single", "full"], cap=500)["live_allowed"]
    plan = plan_for(dataset, ["single"], cap=10)
    assert not plan["live_allowed"] and "exceeds --max-http-requests 10" in plan["live_blocked_reason"]
    assert plan_for(dataset, ["single"], cap=10**6)["live_allowed"]


def test_the_cap_is_part_of_the_plan_id_so_an_old_approval_does_not_cover_a_new_cap(dataset):
    assert plan_for(dataset, ["single"], cap=10**6)["plan_id"] != plan_for(dataset, ["single"])["plan_id"]


def test_a_provider_with_an_unknown_retry_path_blocks_the_plan(dataset, monkeypatch):
    monkeypatch.setattr(type(registry.get("groq")), "generate", lambda self, request: None)
    plan = plan_for(dataset, ["single"])
    assert plan["max_http_requests"] is None and not plan["live_allowed"] and "overrides generate" in plan["max_http_requests_unprovable"][0]


def test_the_plan_text_has_every_line_the_user_needs(dataset):
    text = live_plan.render_plan(plan_for(dataset, ["single"], share=True, cap=10**6))
    for needed in (
        "Estimated logical calls:",
        "Estimated HTTP requests:",
        "Maximum HTTP requests:",
        "Estimated token usage:",
        "Estimated cost:",
        "Retry budget:",
        "HTTP 400 repair",
        "Cache:",
        "shared answers on",
        "Request cap:",
        "enforced before every request",
        "Assumptions:",
    ):
        assert needed in text, needed


# ---- through the CLI ----
def test_the_runner_refuses_a_live_run_it_cannot_bound_and_sends_nothing(api, tmp_path, capsys):  # noqa: F811
    out = tmp_path / "out"
    rc, text = plan_only(out, strategy="single,full")
    assert rc == 0 and "LIVE RUN NOT ALLOWED" in text  # showing the plan is always possible
    assert runner.main([*argv(out, strategy="single,full"), "--confirm-plan", re.search(r"Plan id:\s+(\w+)", text)[1]]) == 2
    assert "cannot be proven" in capsys.readouterr().err and api.n == 0 and not out.exists()


def test_the_runner_refuses_a_cap_below_the_proven_maximum(api, tmp_path, capsys):  # noqa: F811
    assert runner.main([*argv(tmp_path / "o", strategy="single"), "--max-http-requests", "10", "--plan-only"]) == 0
    assert runner.main([*argv(tmp_path / "o", strategy="single"), "--max-http-requests", "10", "--confirm-plan", "x"]) == 2
    assert "exceeds --max-http-requests 10" in capsys.readouterr().err and api.n == 0


@pytest.mark.parametrize("bad", ["0", "-3"])
def test_the_cap_must_be_positive_and_belongs_to_live_runs(bad, tmp_path):
    assert runner.main(["--mock", "--strategy", "single", "--out-dir", str(tmp_path), "--max-http-requests", "5"]) == 2
    assert runner.main([*argv(tmp_path), "--max-http-requests", bad, "--plan-only"]) == 2


def test_a_real_run_stays_within_its_plan_and_the_estimate_is_exact_without_retries(live, dataset, tmp_path):  # noqa: F811
    out = tmp_path / "live"
    assert cli(out) == 0
    plan = json.loads((out / "experiment_manifest.json").read_text(encoding="utf-8"))["configuration"]["live_plan"]
    actual = sum(len(e["attempts"]) for e in ledger_of(out))
    assert actual == plan["estimated_http_requests"] == live.n and actual <= plan["max_http_requests"] == plan["worst_case_http_requests"]


def test_the_runner_gives_the_live_executor_a_before_send_hook_that_enforces_the_cap(api, tmp_path, monkeypatch):  # noqa: F811
    seen = {}
    real = runner.make_live_executor

    def spy(keys, **kw):
        seen.update(kw)
        return real(keys, **kw)

    monkeypatch.setattr(runner, "make_live_executor", spy)
    out = tmp_path / "o"
    _, text = plan_only(out, "--max-http-requests", "1000", strategy="single")
    runner.main([*argv(out, "--max-http-requests", "1000", strategy="single"), "--confirm-plan", re.search(r"Plan id:\s+(\w+)", text)[1]])
    assert callable(seen["before_send"]) and seen["before_send"].__self__.limit == 1000


# ---- the cap itself ----
def test_the_budget_allows_exactly_n_and_then_refuses_as_a_stop_that_can_be_resumed():
    budget = RequestBudget(3)
    for _ in range(3):
        budget.acquire()
    with pytest.raises(RequestBudgetExhausted) as e:
        budget.acquire()
    assert isinstance(e.value, RateLimited) and isinstance(e.value, Cancelled) and "--max-http-requests 3" in str(e.value) and budget.used == 3


def test_the_budget_is_exact_under_concurrency():
    budget, refused, lock = RequestBudget(100), [], threading.Lock()

    def worker():
        for _ in range(50):
            try:
                budget.acquire()
            except RequestBudgetExhausted:
                with lock:
                    refused.append(1)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert budget.used == 100 and len(refused) == 300


def test_no_limit_never_refuses():
    budget = RequestBudget(None)
    for _ in range(1000):
        budget.acquire()


def test_a_request_beyond_the_cap_is_never_sent_the_call_is_recorded_as_cancelled_and_not_repeated(monkeypatch, question):
    sent = transport(monkeypatch, [R503])
    ledger = AttemptLedger()
    budget = RequestBudget(2)
    run = ledgered(make_live_executor({"groq": "k" * 12}, before_send=budget.acquire), ledger)
    with pytest.raises(RequestBudgetExhausted):
        invoke_model(run, "groq", "m", question, {})
    assert len(sent) == 2 == budget.used  # 3 attempts were allowed by the provider, the 3rd was stopped before it was sent
    assert len(ledger.entries) == 1 and ledger.entries[0]["final_state"] == "cancelled" and len(ledger.entries[0]["attempts"]) == 2
