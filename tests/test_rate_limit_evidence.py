"""Every HTTP attempt is on record, however the call ended: rate limit, timeout, retries used up, cancelled, or a question the run
stopped on. The bodies are hand-written fixtures in the documented shape, NOT recorded provider traffic; no network is used."""

import contextlib
import copy
import hashlib
import io
import json
import re
import threading
from pathlib import Path

import pytest
import requests

from autoquiz.core.exceptions import Cancelled, RateLimited
from autoquiz.providers import base, registry
from autoquiz.providers.base import ChatProvider, GenerateRequest
from benchmarks import runner
from benchmarks.evaluator import _ordered, run_benchmark
from benchmarks.ledger import LEDGER_NAME, AttemptLedger, classify, ledgered
from benchmarks.loader import load_dataset
from benchmarks.reporter import evidence_rows
from benchmarks.strategies.base import make_live_executor, make_mock_executor
from evaluation.evaluator import Verifier, canonical_hash

REPO = Path(__file__).resolve().parent.parent
V2_DIR = REPO / "benchmarks" / "datasets" / "v2"
MSG = [{"role": "user", "content": "x"}]
KEY = "gsk_test_key_0123456789"


class Reply:
    def __init__(self, status=200, data=None, headers=None, text=""):
        self.status_code, self.headers, self.text, self._data = status, headers or {}, text, data

    def json(self):
        return self._data

    def close(self):
        pass


def ok_body(n=1, content="2) 4"):
    return {
        "id": f"chatcmpl-{n}",
        "x_groq": {"id": f"req_{n}"},
        "choices": [{"finish_reason": "stop", "message": {"content": content}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2},
    }


def script(monkeypatch, *steps):
    queue = list(steps)

    def post(url, headers=None, json=None, timeout=None, **kw):
        step = queue.pop(0) if len(queue) > 1 else queue[0]
        if callable(step):
            step = step()
        if isinstance(step, BaseException):
            raise step
        return step

    monkeypatch.setattr(base.SESSION, "post", post)
    monkeypatch.setattr(ChatProvider, "backoff_base", 0.001)


def call(provider="groq", **kw):
    return registry.get(provider).generate(GenerateRequest(model="m", messages=MSG, key=KEY, **kw))


def recorded(provider="groq", **kw):
    """Run one call through the ledger and return (entry, exception-or-None)."""
    ledger = AttemptLedger()
    run = ledgered(lambda *_a: call(provider, **kw), ledger)
    try:
        run(provider, "m", MSG, False, 0.0)
    except BaseException as e:  # noqa: BLE001 - the test inspects whatever the call raised
        return ledger.entries[0], e
    return ledger.entries[0], None


# ---------------------------------------------------------------- provider level


def test_read_timeout_is_one_attempt_and_a_timeout(monkeypatch):
    script(monkeypatch, requests.exceptions.ReadTimeout())
    entry, exc = recorded()
    assert isinstance(exc, RuntimeError) and exc.local_correlation_id == entry["local_correlation_id"]
    assert [(a["attempt"], a["status"], a["error"]) for a in entry["attempts"]] == [(1, None, "read_timeout")]
    assert (entry["final_state"], entry["retries_exhausted"], entry["request_id"]) == ("timeout", False, None)


def test_retries_used_up_on_503_ends_as_rate_limited_with_every_attempt(monkeypatch):
    script(monkeypatch, Reply(503, headers={"x-request-id": "r-503"}))
    entry, exc = recorded()
    assert isinstance(exc, RateLimited)
    assert [(a["attempt"], a["status"], a["retry_reason"]) for a in entry["attempts"]] == [(1, 503, "http_503"), (2, 503, "http_503"), (3, 503, "")]
    assert all(a["started_utc"] for a in entry["attempts"]) and entry["attempts"][0]["request_id"] == "r-503"
    assert (entry["final_state"], entry["exception"], entry["retries_exhausted"], entry["http_status"]) == ("rate_limited", "RateLimited", True, 503)
    assert entry["request_id"] is None and entry["input_tokens"] is None  # nothing of a success is attached to a failure


def test_long_429_is_a_rate_limited_call_and_is_not_retried(monkeypatch):
    script(monkeypatch, Reply(429, headers={"retry-after": "3600", "x-request-id": "r-429"}))
    entry, _ = recorded()
    assert len(entry["attempts"]) == 1 and entry["attempts"][0]["request_id"] == "r-429"
    assert (entry["final_state"], entry["wait_s"], entry["retries_exhausted"]) == ("rate_limited", 3600.0, False)
    assert "429" in entry["error"]


def test_connection_errors_used_up_end_as_failed_not_as_a_success(monkeypatch):
    script(monkeypatch, requests.exceptions.ConnectionError())
    entry, exc = recorded()
    assert isinstance(exc, RuntimeError)
    assert [a["error"] for a in entry["attempts"]] == ["connection_error"] * 3 and [a["status"] for a in entry["attempts"]] == [None] * 3
    assert (entry["final_state"], entry["retries_exhausted"]) == ("failed", True)


def test_a_retry_that_succeeds_keeps_the_failed_attempt_and_the_success_ids(monkeypatch):
    script(monkeypatch, Reply(503), Reply(200, ok_body(7)))
    entry, exc = recorded()
    assert exc is None and entry["final_state"] == "succeeded" and not entry["retries_exhausted"]
    assert [a["status"] for a in entry["attempts"]] == [503, 200] and entry["request_id"] == "req_7"
    rows = evidence_rows([entry])
    assert [r["input_tokens"] for r in rows] == ["", 10]  # usage belongs to the answered attempt only


def test_cancelled_while_waiting_to_retry_keeps_the_attempt_that_was_sent(monkeypatch):
    stop = threading.Event()
    script(monkeypatch, lambda: (stop.set(), Reply(503))[1])  # the user cancels while the first attempt is being answered
    entry, exc = recorded(cancelled=stop.is_set)
    assert isinstance(exc, Cancelled)
    assert [(a["attempt"], a["status"]) for a in entry["attempts"]] == [(1, 503)]
    assert entry["attempts"][0]["retry_reason"] == "http_503"  # a retry was planned and never sent
    assert (entry["final_state"], entry["retries_exhausted"]) == ("cancelled", False)
    assert len(evidence_rows([entry])) == 1


def test_cancelled_before_any_request_sends_nothing_and_leaves_no_row(monkeypatch):
    sent = []
    script(monkeypatch, lambda: sent.append(1) or Reply(200, ok_body()))
    entry, exc = recorded(cancelled=lambda: True)
    assert isinstance(exc, Cancelled) and not sent and entry["attempts"] == [] and entry["final_state"] == "cancelled"
    assert evidence_rows([entry]) == []  # the call is on record, no request was made


def test_a_missing_key_is_recorded_as_a_call_that_sent_nothing():
    ledger = AttemptLedger()
    with pytest.raises(RuntimeError, match="Missing API key"):
        ledgered(make_live_executor({}), ledger)("groq", "m", MSG, False, 0.0)
    assert ledger.entries[0]["attempts"] == [] and ledger.entries[0]["final_state"] == "failed"


def test_a_secret_in_an_error_is_redacted_in_the_ledger(monkeypatch):
    ledger = AttemptLedger(secrets=(KEY,))
    ledger.record("groq", "m", "t", exc=RuntimeError(f"HTTP 400 echoed {KEY}"))
    assert KEY not in json.dumps(ledger.entries) and "[REDACTED]" in ledger.entries[0]["error"]


def test_classify_covers_every_final_state():
    st = {"status": 503, "retry_reason": "", "error": ""}
    assert classify(None, [])[0] == "succeeded"
    assert classify(Cancelled("x"), [])[0] == "cancelled" and classify(KeyboardInterrupt(), [])[0] == "cancelled"
    assert classify(RuntimeError("x"), [{**st, "status": None, "error": "read_timeout"}])[0] == "timeout"
    assert classify(RateLimited("n", 5), [{**st, "retry_reason": "http_503"}, st]) == ("rate_limited", True)
    assert classify(RateLimited("n", 5), [{**st, "status": 429}]) == ("rate_limited", False)
    assert classify(RuntimeError("x"), [{**st, "status": 400}, {**st, "status": 400}]) == ("failed", False)


# ---------------------------------------------------------------- whole run through the CLI, HTTP faked


class FakeApi:
    """Stands in for the HTTP session. `rules` map (question text) -> list of replies to give for that question, in order."""

    def __init__(self, monkeypatch):
        self.n = 0
        self.rules: dict[str, list] = {}
        self.lock = threading.Lock()
        monkeypatch.setattr(base.SESSION, "post", self.post)
        monkeypatch.setattr(ChatProvider, "backoff_base", 0.001)

    def post(self, url, headers=None, json=None, timeout=None, **kw):
        with self.lock:
            self.n += 1
            n = self.n
        prompt = json["messages"][0]["content"]
        for text, replies in self.rules.items():
            if text in prompt and replies:
                step = replies.pop(0) if len(replies) > 1 or replies[0] == "once" else replies[0]
                if isinstance(step, BaseException):
                    raise step
                if step != "once":
                    return step
        return Reply(200, ok_body(n, "1) a"), headers={"x-request-id": f"hdr-{n}"})


@pytest.fixture
def dataset():
    return load_dataset(V2_DIR)


@pytest.fixture
def live(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("AUTOQUIZ_IDENTITY_HMAC_KEY", "test-identity-hmac-key-0123456789")  # a live resume must prove whose key it is (Phase A P0.3)
    return FakeApi(monkeypatch)


def cli(out, *extra):
    """A live run as the user would start it: the plan is shown first (sending nothing), then that exact plan is confirmed by its id."""
    argv = ["--dataset", str(V2_DIR), "--strategy", "single", "--live", "--seed", "42", "--out-dir", str(out), *extra]
    shown = io.StringIO()
    with contextlib.redirect_stdout(shown):
        assert runner.main([*argv, "--plan-only"]) == 0
    return runner.main([*argv, "--confirm-plan", re.search(r"Plan id:\s+(\w+)", shown.getvalue())[1]])


def ledger_of(out):
    lines = (out / LEDGER_NAME).read_text(encoding="utf-8").splitlines()
    return [json.loads(x) for x in lines if "_ledger" not in x]


def third_test_question(dataset):
    return _ordered(dataset.by_split("test"), 42)[2]


def verify(out):
    r = Verifier(out).run()
    return r, [c for c in r.checks if c.status == "FAIL"]


def rehash(out, ledger_lines=None):
    """Play a careful forger: change the ledger, then fix every hash that covers it."""
    man = json.loads((out / "experiment_manifest.json").read_text(encoding="utf-8"))
    man["files"] = {n: hashlib.sha256((out / n).read_bytes()).hexdigest() for n in man["files"]}
    (out / "experiment_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")


def test_long_rate_limit_stops_the_run_and_keeps_every_attempt_then_resume_loses_none(live, dataset, tmp_path):
    out = tmp_path / "live"
    q3 = third_test_question(dataset)
    live.rules[q3.question] = [Reply(429, headers={"retry-after": "3600", "x-request-id": "r-limit"}, text="rate limit")]

    assert cli(out) == 130  # interrupted, not crashed
    first = ledger_of(out)
    last = first[-1]
    assert (last["final_state"], last["phase"], last["question_id"], last["strategy"]) == ("rate_limited", "test", q3.id, "single")
    assert last["attempts"][0]["status"] == 429 and last["attempts"][0]["request_id"] == "r-limit" and last["request_id"] is None
    assert [e["phase"] for e in first].count("validation") == len(dataset.by_split("validation"))  # validation calls are on record too
    meta = json.loads((out / "benchmark_metadata.json").read_text(encoding="utf-8"))
    assert meta["interrupted"] and meta["interruption"] == {
        "kind": "RateLimited",
        "message": meta["interruption"]["message"],
        "strategy": "single",
        "phase": "test",
        "question_id": q3.id,
    }
    results = json.loads((out / "benchmark_results.json").read_text(encoding="utf-8"))
    assert [e["question_id"] for e in results["evaluations"]["single"]] == [q.id for q in _ordered(dataset.by_split("test"), 42)[:2]]
    assert q3.id not in (out / "checkpoint.jsonl").read_text(encoding="utf-8")  # the unfinished question is not a prediction
    rows = (out / "provider_request_evidence.csv").read_text(encoding="utf-8").splitlines()
    assert len(rows) - 1 == sum(len(e["attempts"]) for e in first) and any("rate_limited" in r and "r-limit" in r for r in rows)
    verdict, bad = verify(out)
    assert not bad, bad
    assert verdict.verdict == "PASSED WITH WARNINGS"  # the missing test questions are named, not hidden

    experiment = json.loads((out / "experiment_manifest.json").read_text(encoding="utf-8"))["experiment_id"]
    assert cli(out, "--resume", "--experiment-id", "someone-else") == 2  # a resume cannot silently become another experiment

    live.rules.clear()
    assert cli(out, "--resume") == 0
    after = ledger_of(out)
    assert after[: len(first)] == first  # nothing recorded before the resume was lost or changed
    assert {e["session"] for e in first} == {1} and {e["session"] for e in after[len(first) :]} == {2}
    redone = [e["final_state"] for e in after if e["phase"] == "test" and e["question_id"] == q3.id]
    assert redone == ["rate_limited", "succeeded"]
    assert json.loads((out / "experiment_manifest.json").read_text(encoding="utf-8"))["experiment_id"] == experiment
    verdict, bad = verify(out)
    assert not bad and verdict.verdict == "PASSED", [c for c in verdict.checks if c.status in ("FAIL", "WARN")]
    assert verdict.recomputed["provider_calls"]["sessions"] == 2


def test_retries_used_up_stop_the_run_with_the_final_state_recorded(live, dataset, tmp_path):
    out = tmp_path / "live"
    q3 = third_test_question(dataset)
    live.rules[q3.question] = [Reply(503)]
    assert cli(out) == 130
    last = ledger_of(out)[-1]
    assert (last["final_state"], last["retries_exhausted"], last["http_status"]) == ("rate_limited", True, 503)
    assert [a["attempt"] for a in last["attempts"]] == [1, 2, 3] and [a["retry_reason"] for a in last["attempts"]] == ["http_503", "http_503", ""]
    assert not verify(out)[1]


def test_a_timeout_inside_a_finished_question_is_a_failed_prediction_not_a_success(live, dataset, tmp_path):
    out = tmp_path / "live"
    q3 = third_test_question(dataset)
    live.rules[q3.question] = [requests.exceptions.ReadTimeout()]
    assert cli(out) == 0
    entry = next(e for e in ledger_of(out) if e["question_id"] == q3.id and e["phase"] == "test")
    assert (entry["final_state"], entry["attempts"][0]["error"]) == ("timeout", "read_timeout")
    ev = next(
        e for e in json.loads((out / "benchmark_results.json").read_text(encoding="utf-8"))["evaluations"]["single"] if e["question_id"] == q3.id
    )
    assert (ev["answered"], ev["correct"], ev["timeout_count"]) == (False, False, 1)
    assert ev["model_responses"][0]["error"] and ev["model_responses"][0]["local_correlation_id"] == entry["local_correlation_id"]
    verdict, bad = verify(out)
    assert not bad and verdict.verdict == "PASSED"

    # a forger who erases the failure from the prediction (and fixes the hashes) is caught by the ledger
    results = json.loads((out / "benchmark_results.json").read_text(encoding="utf-8"))
    row = next(e for e in results["evaluations"]["single"] if e["question_id"] == q3.id)
    row["model_responses"][0]["error"] = None
    (out / "benchmark_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    man = json.loads((out / "experiment_manifest.json").read_text(encoding="utf-8"))
    man["predictions_hash"] = canonical_hash(results["evaluations"])
    (out / "experiment_manifest.json").write_text(json.dumps(man), encoding="utf-8")
    rehash(out)
    assert "a call that failed last is recorded as a failure in its prediction" in [c.name for c in verify(out)[1]]


def test_ctrl_c_in_the_middle_of_a_call_is_recorded_as_cancelled_and_resumable(live, dataset, tmp_path):
    out = tmp_path / "live"
    q3 = third_test_question(dataset)
    live.rules[q3.question] = [KeyboardInterrupt()]
    assert cli(out) == 130
    last = ledger_of(out)[-1]
    assert (last["final_state"], last["exception"], last["question_id"]) == ("cancelled", "KeyboardInterrupt", q3.id)
    assert last["attempts"] == []  # no response was received, so no attempt is claimed; the request may still have reached the provider
    meta = json.loads((out / "benchmark_metadata.json").read_text(encoding="utf-8"))
    assert meta["interruption"]["kind"] == "KeyboardInterrupt" and not verify(out)[1]
    live.rules.clear()
    assert cli(out, "--resume") == 0 and not verify(out)[1]


def test_stopping_the_run_sets_the_cancel_event_so_in_flight_calls_stop_sending(dataset):
    cancel = threading.Event()
    boom = {"n": 0}
    inner = make_mock_executor(seed=1, questions_by_prompt={q.question: q for q in dataset.questions})

    def executor(*a):
        boom["n"] += 1
        if boom["n"] == 3:
            raise KeyboardInterrupt
        return inner(*a)

    from benchmarks.evaluator import build_strategies

    strategies = build_strategies(["single"], {"groq": "k"}, {}, dataset.path, seed=1)
    report = run_benchmark(dataset, strategies, executor, {}, seed=1, mock=True, cancel=cancel)
    assert report["metadata"]["interrupted"] and cancel.is_set()


# ---------------------------------------------------------------- the evaluator catches a tampered ledger


@pytest.fixture
def interrupted_run(live, dataset, tmp_path):
    out = tmp_path / "live"
    live.rules[third_test_question(dataset).question] = [Reply(429, headers={"retry-after": "3600"}, text="limit")]
    assert cli(out) == 130
    return out


def edit_ledger(out, edit):
    lines = (out / LEDGER_NAME).read_text(encoding="utf-8").splitlines()
    new = []
    for line in lines:
        d = json.loads(line)
        new.append(json.dumps(edit(d) if "seq" in d else d))
    (out / LEDGER_NAME).write_text("\n".join(x for x in new if x != "null") + "\n", encoding="utf-8")
    rehash(out)


def test_hiding_the_rate_limited_call_is_caught_even_with_fixed_hashes(interrupted_run):
    edit_ledger(interrupted_run, lambda d: None if d["final_state"] == "rate_limited" else d)
    names = [c.name for c in verify(interrupted_run)[1]]
    assert "a RateLimited interruption is backed by a RateLimited call in the ledger" in names
    assert "evidence CSV rows equal the ledger's attempts, in order" in names


def test_turning_a_failed_call_into_a_success_is_caught(interrupted_run):
    edit_ledger(interrupted_run, lambda d: {**d, "final_state": "succeeded"} if d["final_state"] == "rate_limited" else d)
    assert "every ledger call is internally consistent" in [c.name for c in verify(interrupted_run)[1]]


def test_a_provider_id_invented_on_a_failed_call_is_caught(interrupted_run):
    edit_ledger(interrupted_run, lambda d: {**d, "request_id": "req_invented"} if d["final_state"] == "rate_limited" else d)
    assert "every ledger call is internally consistent" in [c.name for c in verify(interrupted_run)[1]]


def test_an_edited_ledger_without_fixed_hashes_fails_its_hash(interrupted_run):
    p = interrupted_run / LEDGER_NAME
    p.write_text(p.read_text(encoding="utf-8").replace("rate_limited", "failed_x"), encoding="utf-8")
    assert f"sha256 of {LEDGER_NAME}" in [c.name for c in verify(interrupted_run)[1]]


def test_a_dropped_prediction_attempt_in_the_ledger_is_caught(interrupted_run):
    first_test = next(i for i, d in enumerate(ledger_of(interrupted_run)) if d["phase"] == "test")

    def drop(d):
        return None if d["seq"] == first_test + 1 else d

    edit_ledger(interrupted_run, drop)
    names = [c.name for c in verify(interrupted_run)[1]]
    assert "every attempt in the predictions is in the ledger" in names or "ledger calls numbered 1..n without gaps" in names


def test_untouched_artifacts_stay_green(interrupted_run):
    assert not verify(interrupted_run)[1]
    assert copy.deepcopy(ledger_of(interrupted_run))


# ---------------------------------------------------------------- a finished live run with one retry, then tampered by a forger who fixes every hash


@pytest.fixture
def retried_run(live, dataset, tmp_path):
    out = tmp_path / "retried"
    live.rules[third_test_question(dataset).question] = [Reply(503, text="down"), Reply(200, ok_body(99, "1) a"), headers={"x-request-id": "hdr-99"})]
    assert cli(out) == 0
    return out


def retried_entry(out):
    return next(d for d in ledger_of(out) if len(d.get("attempts") or []) > 1)


def test_the_retried_run_is_green_and_has_a_retry_reason(retried_run):
    r, bad = verify(retried_run)
    assert not bad, bad
    assert retried_entry(retried_run)["attempts"][0]["retry_reason"] == "http_503"
    assert r.recomputed["evidence_levels"]["externally_reconciled"] == 0 and r.recomputed["evidence_levels"]["provider_id_available"] > 0


def test_editing_an_attempt_count_is_caught(retried_run):
    target = retried_entry(retried_run)["seq"]
    edit_ledger(retried_run, lambda d: {**d, "attempts": d["attempts"][-1:]} if d["seq"] == target else d)
    assert "evidence CSV rows equal the ledger's attempts, in order" in [c.name for c in verify(retried_run)[1]]


def test_deleting_a_retry_reason_is_caught(retried_run):
    target = retried_entry(retried_run)["seq"]

    def blank(d):
        if d["seq"] == target:
            d["attempts"][0]["retry_reason"] = ""
        return d

    edit_ledger(retried_run, blank)
    assert [c.name for c in verify(retried_run)[1]]


def test_editing_a_provider_request_id_is_caught(retried_run):
    target = retried_entry(retried_run)["seq"]
    edit_ledger(retried_run, lambda d: {**d, "request_id": "req_edited"} if d["seq"] == target else d)
    assert [c.name for c in verify(retried_run)[1]]


def test_editing_the_request_id_in_the_csv_is_caught(retried_run):
    path = retried_run / "provider_request_evidence.csv"
    assert "req_99" in path.read_text(encoding="utf-8")
    path.write_text(path.read_text(encoding="utf-8").replace("req_99", "req_edited"), encoding="utf-8")
    rehash(retried_run)
    assert [c.name for c in verify(retried_run)[1]]


def test_claiming_a_row_was_externally_reconciled_is_caught(retried_run):
    path = retried_run / "provider_request_evidence.csv"
    path.write_text(path.read_text(encoding="utf-8").replace("provider_id_available", "externally_reconciled", 1), encoding="utf-8")
    rehash(retried_run)
    assert "evidence_level follows verification_status" in [c.name for c in verify(retried_run)[1]]


def test_the_evidence_levels_are_written_and_distinguish_the_four_kinds_of_id(retried_run):
    rows = list(__import__("csv").DictReader((retried_run / "provider_request_evidence.csv").read_text(encoding="utf-8").splitlines()))
    assert {r["evidence_level"] for r in rows} == {"provider_id_available", "recorded_by_application"}
    failed_row = next(r for r in rows if r["http_status"] == "503")
    assert failed_row["evidence_level"] == "recorded_by_application" and failed_row["request_id"] == ""
    ok_row = next(r for r in rows if r["response_id"] == "chatcmpl-99")
    # correlation id (ours), request id (provider header/body), response id (provider body), attempt number and call number are five different things
    assert len({ok_row["local_correlation_id"], ok_row["request_id"], ok_row["response_id"]}) == 3 and ok_row["attempt"] == "2" and ok_row["call_seq"]
