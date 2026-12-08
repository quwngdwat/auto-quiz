"""P1.4: a live run shows its plan first and sends nothing until that exact plan is confirmed. No test here uses a network: the HTTP layer
is replaced, and every test that must not send asserts that the replacement was never called."""

import contextlib
import hashlib
import io
import json
import re
from pathlib import Path

import pytest

from benchmarks import live_plan, runner
from benchmarks.loader import load_dataset
from evaluation.evaluator import Verifier, canonical_hash
from tests.test_rate_limit_evidence import KEY, FakeApi

V2 = Path(__file__).resolve().parent.parent / "benchmarks" / "datasets" / "v2"


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    return FakeApi(monkeypatch)


def argv(out, *extra, strategy="single", live=True):
    return ["--dataset", str(V2), "--strategy", strategy, "--seed", "42", *(["--live"] if live else []), "--out-dir", str(out), *extra]


def plan_only(out, *extra, **kw):
    shown = io.StringIO()
    with contextlib.redirect_stdout(shown):
        rc = runner.main([*argv(out, *extra, **kw), "--plan-only"])
    return rc, shown.getvalue()


def plan_id(text):
    return re.search(r"Plan id:\s+(\w+)", text)[1]


def test_plan_only_shows_everything_that_will_happen_and_sends_nothing(api, tmp_path):
    out = tmp_path / "out"
    rc, text = plan_only(out)
    assert rc == 0 and api.n == 0 and not out.exists()
    manifest = json.loads((V2 / "manifest.json").read_text(encoding="utf-8"))
    for needed in (
        f"sha256 {manifest['sha256']}",  # dataset hash
        "version 2.0.0",
        "groq/openai/gpt-oss-120b",
        "train 109, validation 37, test 35",
        "211 author_asserted",  # dataset, provider+model, questions, labels
        "Estimated logical calls: ~",
        "Estimated HTTP requests: ~",
        "Maximum HTTP requests:  ",
        "Retry budget:",
        "Cache:",
        "Assumptions:",
        "Estimated token usage:",
        "max retries 2",
        "UNKNOWN",
        str(out),
        "Plan id:",
        "no request was sent",
    ):
        assert needed in text, needed
    assert "(nothing has been sent yet)" in text and "$" not in text  # no price configured: never a made-up cost


def test_live_without_a_terminal_and_without_confirmation_sends_nothing(api, tmp_path, capsys):
    out = tmp_path / "out"
    assert runner.main(argv(out)) == 3
    shown = capsys.readouterr()
    assert api.n == 0 and not out.exists()
    assert f"--confirm-plan {plan_id(shown.out)}" in shown.err and "No request was sent" in shown.err


def test_a_wrong_plan_id_is_refused(api, tmp_path, capsys):
    assert runner.main([*argv(tmp_path / "out"), "--confirm-plan", "deadbeef0000"]) == 3
    assert api.n == 0 and "is not the id of this plan" in capsys.readouterr().err


@pytest.mark.parametrize("change", [("--seed", "7"), ("--include-image",), ("--share-responses",)])
def test_an_approval_does_not_carry_over_to_a_changed_run(api, tmp_path, change):
    _, text = plan_only(tmp_path / "out")
    args = argv(tmp_path / "out")
    if change[0] == "--seed":
        args[args.index("--seed") + 1] = "7"
    else:
        args.append(change[0])
    assert runner.main([*args, "--confirm-plan", plan_id(text)]) == 3 and api.n == 0


def test_a_confirmed_plan_runs_and_is_recorded_in_the_manifest(api, tmp_path):
    out = tmp_path / "out"
    _, text = plan_only(out)
    assert runner.main([*argv(out), "--confirm-plan", plan_id(text)]) == 0 and api.n > 0
    cfg = json.loads((out / "experiment_manifest.json").read_text(encoding="utf-8"))["configuration"]
    assert cfg["live_plan"]["plan_id"] == plan_id(text) and cfg["live_confirmation"] == "confirm-plan"
    assert cfg["live_plan"]["dataset"]["sha256"] == load_dataset(V2).checksum
    checks = {c.name: c.status for c in Verifier(out).run().checks}
    assert checks["live run records the plan that was confirmed"] == "PASS"
    assert checks["HTTP requests stayed within the plan's worst case"] == "PASS"


def test_interactive_yes_runs_and_anything_else_does_not(api, tmp_path, monkeypatch):
    monkeypatch.setattr(live_plan, "is_interactive", lambda: True)
    for reply in ("y", "", "no", "YES", "yes please"):
        monkeypatch.setattr("builtins.input", lambda _prompt, reply=reply: reply)
        assert runner.main(argv(tmp_path / "no")) == 3, reply
    assert api.n == 0 and not (tmp_path / "no").exists()
    monkeypatch.setattr("builtins.input", lambda _prompt: "yes")
    assert runner.main(argv(tmp_path / "yes")) == 0 and api.n > 0
    cfg = json.loads((tmp_path / "yes" / "experiment_manifest.json").read_text(encoding="utf-8"))["configuration"]
    assert cfg["live_confirmation"] == "interactive"


def test_a_closed_input_does_not_count_as_yes(api, tmp_path, monkeypatch):
    monkeypatch.setattr(live_plan, "is_interactive", lambda: True)

    def eof(_prompt):
        raise EOFError

    monkeypatch.setattr("builtins.input", eof)
    with pytest.raises(EOFError):  # nothing was sent before the prompt, so failing here is safe
        runner.main(argv(tmp_path / "out"))
    assert api.n == 0 and not (tmp_path / "out").exists()


def test_plan_flags_are_only_for_live_runs(api, tmp_path):
    assert runner.main([*argv(tmp_path / "a", live=False), "--mock", "--plan-only"]) == 2
    assert runner.main([*argv(tmp_path / "b", live=False), "--mock", "--confirm-plan", "x"]) == 2
    assert api.n == 0


def test_a_mock_run_needs_no_confirmation_and_records_no_plan(api, tmp_path, capsys):
    out = tmp_path / "out"
    assert runner.main([*argv(out, live=False), "--mock"]) == 0 and api.n == 0
    assert "LIVE BENCHMARK PLAN" not in capsys.readouterr().out
    assert "live_plan" not in json.loads((out / "experiment_manifest.json").read_text(encoding="utf-8"))["configuration"]


def test_a_provider_without_a_key_is_shown_and_not_counted_as_sent(api, tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY")
    _, text = plan_only(tmp_path / "out", strategy="majority")
    missing = [line for line in text.splitlines() if "NO API KEY" in line]
    assert missing and all(line.strip().startswith("gemini/") for line in missing)
    sent = sum(int(m) for m in re.findall(r"groq/\S+: ~(\d+) requests", text))
    assert f"Estimated HTTP requests: ~{sent} " in text and api.n == 0


def test_plan_only_works_without_keys_but_a_live_run_needs_one(api, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("GROQ_API_KEY")
    monkeypatch.delenv("GEMINI_API_KEY")
    rc, text = plan_only(tmp_path / "out")
    assert rc == 0 and "NO API KEY" in text
    assert runner.main([*argv(tmp_path / "out"), "--confirm-plan", plan_id(text)]) == 2
    assert "requires GROQ_API_KEY" in capsys.readouterr().err and api.n == 0


def test_cost_is_unknown_without_prices_and_a_lower_bound_with_them(api, tmp_path):
    pricing = json.loads((V2.parent.parent / "pricing.json").read_text(encoding="utf-8"))
    priced = {**pricing, "models": {m: {"input_per_1m": 0.1, "output_per_1m": 0.4} for m in pricing["models"]}}
    (tmp_path / "priced.json").write_text(json.dumps(priced), encoding="utf-8")
    _, with_prices = plan_only(tmp_path / "a", "--pricing", str(tmp_path / "priced.json"))
    assert re.search(r"Estimated cost:\s+at least \$0\.\d+ \(input tokens only", with_prices) and "UNKNOWN" not in with_prices
    partial = {**priced, "models": {**priced["models"], "groq/openai/gpt-oss-120b": {"input_per_1m": None, "output_per_1m": None}}}
    (tmp_path / "partial.json").write_text(json.dumps(partial), encoding="utf-8")
    _, text = plan_only(tmp_path / "b", "--pricing", str(tmp_path / "partial.json"))
    assert "UNKNOWN" in text and "at least" not in text


def test_plan_id_is_stable_and_covers_the_output_folder(api, tmp_path):
    first = plan_id(plan_only(tmp_path / "out")[1])
    assert plan_id(plan_only(tmp_path / "out")[1]) == first
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "old.txt").write_text("x", encoding="utf-8")
    _, text = plan_only(tmp_path / "out")
    assert plan_id(text) != first and "already contains files" in text


def test_a_plan_that_cannot_be_built_stops_before_any_request(api, tmp_path, monkeypatch, capsys):
    def boom(*a, **k):
        raise RuntimeError("dry run failed")

    monkeypatch.setattr(runner, "build_plan", boom)
    assert runner.main([*argv(tmp_path / "out"), "--confirm-plan", "x"]) == 2
    assert "nothing was sent" in capsys.readouterr().err and api.n == 0


def test_the_dry_run_cannot_reach_a_provider(api, tmp_path, monkeypatch):
    """The dry run uses the mock executor only; make any attempt to build a live one fail loudly."""

    def forbidden(*a, **k):
        raise AssertionError("a live executor was built while only showing the plan")

    monkeypatch.setattr(runner, "make_live_executor", forbidden)
    monkeypatch.setattr("benchmarks.strategies.base.make_live_executor", forbidden)
    assert plan_only(tmp_path / "out", strategy="research")[0] == 0 and api.n == 0


# ---- the independent evaluator ----
@pytest.fixture
def live_exp(api, tmp_path):
    out = tmp_path / "live"
    _, text = plan_only(out)
    assert runner.main([*argv(out), "--confirm-plan", plan_id(text)]) == 0
    return out


def edit_manifest(out, edit):
    man = json.loads((out / "experiment_manifest.json").read_text(encoding="utf-8"))
    edit(man)
    man["configuration_hash"] = canonical_hash(man["configuration"])  # a forger fixes the hash that covers the plan
    (out / "experiment_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")


def failing(out):
    return [c.name for c in Verifier(out).run().checks if c.status == "FAIL"]


def test_an_untouched_live_experiment_has_no_failures(live_exp):
    assert failing(live_exp) == []


@pytest.mark.parametrize(
    "edit",
    [
        lambda c: c.pop("live_plan"),
        lambda c: c.pop("live_confirmation"),
        lambda c: c["live_plan"]["models"][0].update(calls=1),  # the plan was edited, its id was not
        lambda c: c["live_plan"]["dataset"].update(sha256="0" * 64),
        lambda c: c["live_plan"]["run"].update(seed=1),
    ],
)
def test_a_live_manifest_without_a_matching_confirmed_plan_is_caught(live_exp, edit):
    edit_manifest(live_exp, lambda m: edit(m["configuration"]))
    assert "live run records the plan that was confirmed" in failing(live_exp)


def test_requests_beyond_the_confirmed_worst_case_are_flagged(live_exp):
    def shrink(c):
        plan = c["live_plan"]
        plan["worst_case_http_requests"] = 1
        plan["plan_id"] = hashlib.sha256(
            json.dumps({k: v for k, v in plan.items() if k != "plan_id"}, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        ).hexdigest()[:12]

    edit_manifest(live_exp, lambda m: shrink(m["configuration"]))
    result = Verifier(live_exp).run()
    assert {c.name: c.status for c in result.checks}["HTTP requests stayed within the plan's worst case"] == "WARN"


def test_the_committed_sample_is_a_mock_and_needs_no_plan():
    sample = Path(__file__).resolve().parent.parent / "experiments" / "sample_mock_experiment"
    if sample.is_dir():
        assert "live run records the plan that was confirmed" not in [c.name for c in Verifier(sample).run().checks]


def test_a_live_plan_with_neither_a_proven_maximum_nor_a_cap_is_caught(live_exp):
    def drop(c):
        plan = c["live_plan"]
        plan["worst_case_http_requests"] = plan["max_http_requests"] = None
        plan["plan_id"] = hashlib.sha256(
            json.dumps({k: v for k, v in plan.items() if k != "plan_id"}, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        ).hexdigest()[:12]

    edit_manifest(live_exp, lambda m: drop(m["configuration"]))
    assert "live run had a proven request maximum or an enforced cap" in failing(live_exp)
