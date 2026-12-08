# ruff: noqa: F811  (fixtures imported from other test modules)
"""P0.5: the attempt ledger, audited. Every HTTP attempt is on record with the right number, reason, time, provider and model; failures keep
their evidence; a resume neither loses nor duplicates what was recorded. HTTP is faked; nothing is recorded provider traffic."""

import json
import re
import threading
from datetime import datetime

import pytest
import requests

from autoquiz.core.exceptions import RateLimited
from autoquiz.providers.base import PARAMETER_FALLBACK
from benchmarks.ledger import LEDGER_NAME, AttemptLedger, ledgered
from benchmarks.strategies.base import invoke_model, make_live_executor
from tests.test_http_bound import R429, R503, SCENARIOS, logical_call, ok, question, transport  # noqa: F401
from tests.test_parameter_fallback import REJECT
from tests.test_rate_limit_evidence import cli, dataset, ledger_of, live, third_test_question, verify  # noqa: F401

ISO = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?Z$")


def parse(ts):
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


# ---- every attempt, whatever the scenario ----
@pytest.mark.parametrize("name", SCENARIOS)
def test_every_http_attempt_is_recorded_with_a_consecutive_number_a_reason_a_time_and_its_provider_and_model(monkeypatch, question, name):
    model, replies, actual = SCENARIOS[name]
    sent = transport(monkeypatch, replies)
    ledger = logical_call(model, question)
    attempts = [(e, a) for e in ledger.entries for a in e["attempts"]]
    assert len(sent) == len(attempts) == actual
    for entry in ledger.entries:
        numbers = [a["attempt"] for a in entry["attempts"]]
        assert numbers == list(range(1, len(numbers) + 1)), "numbers run 1..n inside one logical call"
        assert (entry["provider"], entry["model"]) == ("groq", model)
        assert ISO.match(entry["started_utc"]) and ISO.match(entry["ended_utc"]) and parse(entry["started_utc"]) <= parse(entry["ended_utc"])
        for a in entry["attempts"][:-1]:  # an attempt that another one followed says why
            assert a["retry_reason"], a
        last = entry["attempts"][-1]
        assert last["retry_reason"] == "" and ISO.match(last["started_utc"]) and last["latency_ms"] >= 0, "the final attempt is final"


@pytest.mark.parametrize(
    ("replies", "reasons"),
    [
        ([R503, ok()], ["http_503", ""]),
        ([requests.exceptions.ConnectionError(), ok()], ["connection_error", ""]),
        ([requests.exceptions.ConnectTimeout(), ok()], ["connect_timeout", ""]),
        ([REJECT, ok()], [PARAMETER_FALLBACK, ""]),
        ([R503, R503, R503], ["http_503", "http_503", ""]),
    ],
    ids=["server error", "network error", "connect timeout", "parameter fallback", "retries used up"],
)
def test_each_cause_of_another_attempt_has_its_own_reason(monkeypatch, question, replies, reasons):
    transport(monkeypatch, replies)
    ledger = logical_call("qwen/qwen3-32b", question)
    assert [a["retry_reason"] for a in ledger.entries[0]["attempts"]] == reasons


def test_a_rate_limit_that_is_repeated_is_two_ledger_entries_and_every_attempt_of_both_is_there(monkeypatch, question):
    transport(monkeypatch, [R429, ok()])
    ledger = logical_call("m", question)
    assert [(e["final_state"], len(e["attempts"])) for e in ledger.entries] == [("rate_limited", 1), ("succeeded", 1)]
    first, second = ledger.entries
    assert first["attempts"][0]["status"] == 429 and first["wait_s"] == 1.0 and first["request_id"] is None
    assert second["attempts"][0]["status"] == 200 and second["seq"] == first["seq"] + 1


def test_a_failed_call_carries_no_provider_id_token_or_cost(monkeypatch, question):
    transport(monkeypatch, [R503])
    entry = logical_call("m", question).entries[0]
    assert entry["final_state"] == "rate_limited" and entry["retries_exhausted"] is True and len(entry["attempts"]) == 3
    assert [entry[k] for k in ("request_id", "request_id_source", "response_id", "input_tokens", "output_tokens", "provider_cost_usd")] == [None] * 6
    assert ISO.match(entry["attempts"][-1]["started_utc"])


def test_an_id_exists_on_an_attempt_only_when_the_provider_sent_one(monkeypatch, question):
    from tests.test_rate_limit_evidence import Reply

    transport(monkeypatch, [Reply(503, headers={"x-request-id": "r-1"}), Reply(503), ok()])
    ledger = logical_call("m", question)
    assert [a["request_id"] for a in ledger.entries[0]["attempts"]][:2] == ["r-1", None]  # nothing is made up for the attempt without one


def test_a_cancelled_call_keeps_the_attempts_that_were_sent(monkeypatch, question):
    transport(monkeypatch, [R503])
    monkeypatch.setattr("autoquiz.providers.base.ChatProvider.backoff_base", 0.05)  # a retry wait long enough to be cancelled in
    stop = threading.Event()
    ledger = AttemptLedger()
    run = ledgered(make_live_executor({"groq": "k" * 12}, cancelled=stop.is_set, before_send=stop.set), ledger)  # stop as the first request goes out
    record = invoke_model(run, "groq", "m", question, {})  # a stop is a failed model response for the strategy, never a prediction
    assert record.raw_answer is None and "stopped" in record.error
    entry = ledger.entries[0]
    assert entry["final_state"] == "cancelled" and [a["attempt"] for a in entry["attempts"]] == [1]
    assert entry["attempts"][0]["status"] == 503 and entry["attempts"][0]["retry_reason"] == "http_503"  # the retry that was planned is explained


def test_a_read_timeout_is_one_attempt_marked_as_a_timeout(monkeypatch, question):
    transport(monkeypatch, [requests.exceptions.ReadTimeout()])
    entry = logical_call("m", question).entries[0]
    assert (entry["final_state"], len(entry["attempts"]), entry["attempts"][0]["error"], entry["attempts"][0]["status"]) == (
        "timeout",
        1,
        "read_timeout",
        None,
    )


def test_an_interruption_is_recorded_as_cancelled(monkeypatch, question):
    transport(monkeypatch, [KeyboardInterrupt()])
    ledger = AttemptLedger()
    run = ledgered(make_live_executor({"groq": "k" * 12}), ledger)
    with pytest.raises(KeyboardInterrupt):
        run("groq", "m", [{"role": "user", "content": "x"}], False, 0.0)
    assert ledger.entries[0]["final_state"] == "cancelled" and ledger.entries[0]["exception"] == "KeyboardInterrupt"


# ---- the file and a resume ----
def entries_on_disk(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip() and "_ledger" not in x]


def make_entries(path, n, start_resume=False):
    ledger = AttemptLedger(path, "exp-1", resume=start_resume)
    run = ledgered(lambda *a: (_ for _ in ()).throw(RateLimited("groq/m", 1)), ledger)
    for _ in range(n):
        try:
            run("groq", "m", [], False, 0.0)
        except RateLimited:
            pass
    return ledger


def test_a_resume_continues_the_numbering_and_the_session_without_touching_what_was_written(tmp_path):
    path = tmp_path / LEDGER_NAME
    make_entries(path, 3)
    before = path.read_bytes()
    ledger = make_entries(path, 2, start_resume=True)
    on_disk = entries_on_disk(path)
    assert path.read_bytes().startswith(before) and [e["seq"] for e in on_disk] == [1, 2, 3, 4, 5]
    assert [e["session"] for e in on_disk] == [1, 1, 1, 2, 2] and len(ledger.entries) == 5 and ledger.experiment_id == "exp-1"


def test_a_ledger_cut_off_by_a_crash_does_not_lose_the_next_record(tmp_path):
    path = tmp_path / LEDGER_NAME
    make_entries(path, 2)
    with open(path, "ab") as f:
        f.write(b'{"seq": 3, "session": 1, "provider": "gr')  # the process died in the middle of a line, no newline
    make_entries(path, 1, start_resume=True)
    on_disk = entries_on_disk_lenient(path)
    assert [e["seq"] for e in on_disk] == [1, 2, 3], "the record written after the crash is readable"


def entries_on_disk_lenient(path):
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if "seq" in d:
            out.append(d)
    return out


def test_a_damaged_line_in_the_middle_does_not_make_two_records_share_a_number(tmp_path):
    path = tmp_path / LEDGER_NAME
    make_entries(path, 4)
    lines = path.read_text(encoding="utf-8").splitlines()
    lines[3] = lines[3][:20]  # the record with seq 3 is damaged
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    make_entries(path, 1, start_resume=True)
    seqs = [e["seq"] for e in entries_on_disk_lenient(path)]
    assert len(seqs) == len(set(seqs)), seqs


def test_an_unwritable_ledger_is_reported_and_the_entry_is_still_kept_in_memory(tmp_path, monkeypatch):
    ledger = AttemptLedger(tmp_path / LEDGER_NAME, "e")
    monkeypatch.setattr("builtins.open", lambda *a, **k: (_ for _ in ()).throw(PermissionError("denied")))
    ledger.record("groq", "m", "2026-01-01T00:00:00Z", exc=RateLimited("x", 1))
    monkeypatch.undo()
    assert ledger.write_error.startswith("PermissionError") and len(ledger.entries) == 1


# ---- the whole run: failed calls are not predictions; a resume loses and repeats nothing ----
def test_a_non_retried_failure_is_a_failed_call_and_never_a_prediction(live, dataset, tmp_path):
    out = tmp_path / "live"
    q3 = third_test_question(dataset)
    from tests.test_rate_limit_evidence import Reply

    live.rules[q3.question] = [Reply(400, text="bad request")]
    assert cli(out) == 0
    entry = next(e for e in ledger_of(out) if e["question_id"] == q3.id and e["phase"] == "test")
    assert (entry["final_state"], entry["http_status"], len(entry["attempts"])) == ("failed", 400, 1) and entry["input_tokens"] is None
    ev = next(
        e for e in json.loads((out / "benchmark_results.json").read_text(encoding="utf-8"))["evaluations"]["single"] if e["question_id"] == q3.id
    )
    assert (ev["answered"], ev["correct"]) == (False, False)
    assert not verify(out)[1]


def test_a_resume_after_an_interruption_repeats_no_call_that_was_already_recorded(live, dataset, tmp_path):
    out = tmp_path / "live"
    q3 = third_test_question(dataset)
    from tests.test_rate_limit_evidence import Reply

    live.rules[q3.question] = [Reply(429, headers={"retry-after": "3600"}, text="rate limit")]
    assert cli(out) == 130
    first = ledger_of(out)
    done = {(e["strategy"], e["phase"], e["question_id"]) for e in first if e["final_state"] == "succeeded"}
    live.rules.clear()
    assert cli(out, "--resume") == 0
    after = ledger_of(out)
    assert after[: len(first)] == first and [e["seq"] for e in after] == list(range(1, len(after) + 1))
    assert {e["session"] for e in after[len(first) :]} == {2}
    again = [(e["strategy"], e["phase"], e["question_id"]) for e in after[len(first) :] if e["final_state"] == "succeeded"]
    assert not done & set(again), "a question that finished before the interruption is not asked again"
    assert any(e["question_id"] == q3.id and e["session"] == 2 for e in after), "the interrupted question is asked again, in the new session"
    assert sum(len(e["attempts"]) for e in after) == len((out / "provider_request_evidence.csv").read_text(encoding="utf-8").splitlines()) - 1
    assert not verify(out)[1]
