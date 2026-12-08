"""P0.3: an HTTP 400 answered by re-sending without the rejected parameter is a retry, so its attempt carries a retry_reason.
HTTP is faked with hand-written replies; nothing here is recorded provider traffic and no network is used."""

import hashlib
import json

import pytest

from autoquiz.providers import base, registry
from autoquiz.providers.base import PARAMETER_FALLBACK, GenerateRequest
from benchmarks.ledger import LEDGER_NAME, AttemptLedger, ledgered
from benchmarks.strategies.single_model import SingleModelStrategy
from tests.test_rate_limit_evidence import MSG, Reply, cli, dataset, ledger_of, live, ok_body, recorded, script, verify  # noqa: F401

QWEN = "qwen/qwen3-32b"
REJECT = Reply(400, text='{"error":{"message":"reasoning_effort is not supported"}}', headers={"x-request-id": "req-400"})


def qwen_call(**kw):
    return registry.get("groq").generate(GenerateRequest(model=QWEN, messages=MSG, key="k" * 12, **kw))


def reasons(result):
    return [(a.attempt, a.status, a.retry_reason) for a in result.attempts]


def test_a_groq_400_then_200_marks_the_400_as_a_parameter_fallback(monkeypatch):
    script(monkeypatch, REJECT, Reply(200, ok_body(2), headers={"x-request-id": "req-ok"}))
    r = qwen_call()
    assert reasons(r) == [(1, 400, PARAMETER_FALLBACK), (2, 200, "")]
    assert [a.request_id for a in r.attempts] == [
        "req-400",
        "req_2",
    ]  # what the provider sent for that very attempt (the final one: its body id wins over the header)
    assert r.request_id and r.attempts[-1].status == 200


def test_the_ids_are_not_invented_when_the_provider_sent_none(monkeypatch):
    script(monkeypatch, Reply(400, text="reasoning not allowed"), Reply(200, {**ok_body(2), "x_groq": {}}))
    r = qwen_call()
    assert reasons(r)[0][2] == PARAMETER_FALLBACK and r.attempts[0].request_id is None


def test_the_fallback_request_really_drops_the_parameter(monkeypatch):
    bodies = []

    def post(url, headers=None, json=None, timeout=None, **kw):
        bodies.append(dict(json))
        return REJECT if len(bodies) == 1 else Reply(200, ok_body())

    monkeypatch.setattr(base.SESSION, "post", post)
    monkeypatch.setattr(base.ChatProvider, "backoff_base", 0.001)
    qwen_call()
    assert "reasoning_effort" in bodies[0] and "reasoning_effort" not in bodies[1]


def test_a_400_that_is_not_a_fallback_is_a_single_failed_attempt(monkeypatch):
    script(monkeypatch, Reply(400, text="invalid request"))
    entry, err = recorded("groq")
    assert err is not None and [(a["attempt"], a["status"], a["retry_reason"]) for a in entry["attempts"]] == [(1, 400, "")]
    assert entry["final_state"] == "failed" and not entry["retries_exhausted"]


def test_a_failed_fallback_keeps_both_attempts_and_is_a_failure(monkeypatch):
    script(monkeypatch, REJECT, Reply(400, text="still bad"))
    ledger = AttemptLedger()
    run = ledgered(lambda *_a: qwen_call(), ledger)
    with pytest.raises(RuntimeError):
        run("groq", QWEN, MSG, False, 0.0)
    e = ledger.entries[0]
    assert [(a["attempt"], a["status"], a["retry_reason"]) for a in e["attempts"]] == [(1, 400, PARAMETER_FALLBACK), (2, 400, "")]
    assert e["final_state"] == "failed" and e["request_id"] is None and e["input_tokens"] is None


def test_a_fallback_followed_by_exhausted_retries_counts_every_attempt(monkeypatch):
    script(monkeypatch, REJECT, Reply(503))  # 503 forever: 1 (400) + 3 (1 + 2 retries)
    ledger = AttemptLedger()
    run = ledgered(lambda *_a: qwen_call(), ledger)
    with pytest.raises(Exception):  # noqa: B017 - RateLimited; its class is not the point here
        run("groq", QWEN, MSG, False, 0.0)
    e = ledger.entries[0]
    assert [(a["attempt"], a["retry_reason"]) for a in e["attempts"]] == [(1, PARAMETER_FALLBACK), (2, "http_503"), (3, "http_503"), (4, "")]
    assert e["final_state"] == "rate_limited" and e["retries_exhausted"] is True


def test_a_fallback_after_transient_retries_is_also_recorded(monkeypatch):
    script(monkeypatch, Reply(503), REJECT, Reply(200, ok_body(3)))
    r = qwen_call()
    assert reasons(r) == [(1, 503, "http_503"), (2, 400, PARAMETER_FALLBACK), (3, 200, "")]


def test_the_retry_reasons_tell_the_causes_apart(monkeypatch):
    import requests

    script(monkeypatch, Reply(503), requests.exceptions.ConnectionError(), REJECT, Reply(200, ok_body(4)))
    r = registry.get("groq").generate(GenerateRequest(model=QWEN, messages=MSG, key="k" * 12, max_retries=3))
    assert [a.retry_reason for a in r.attempts] == ["http_503", "connection_error", PARAMETER_FALLBACK, ""]


def test_a_gemini_minimal_effort_400_is_a_parameter_fallback_too(monkeypatch):
    gemini = registry.get("gemini")
    monkeypatch.setattr(gemini, "_minimal_rejected", False)
    script(monkeypatch, Reply(400, text="minimal not supported"), Reply(200, ok_body(5)))
    r = gemini.generate(GenerateRequest(model="gemini-x", messages=MSG, key="k" * 12, raw=True))
    assert reasons(r) == [(1, 400, PARAMETER_FALLBACK), (2, 200, "")]
    assert gemini._minimal_rejected is True


# ---- the whole flow: provider -> GenerateResult -> ledger -> CSV -> independent evaluator ----
@pytest.fixture
def qwen_single(monkeypatch):
    orig = SingleModelStrategy.__init__
    monkeypatch.setattr(SingleModelStrategy, "__init__", lambda self, target=None, pricing=None: orig(self, ("groq", QWEN), pricing))


@pytest.fixture
def groq_400_then_200(live, monkeypatch):  # noqa: F811
    def post(url, headers=None, json=None, timeout=None, **kw):
        live.n += 1
        if "reasoning_effort" in json:
            return REJECT
        return Reply(200, ok_body(live.n, "1) a"), headers={"x-request-id": f"hdr-{live.n}"})

    monkeypatch.setattr(base.SESSION, "post", post)
    return live


def test_a_run_whose_every_call_needed_the_fallback_passes_the_independent_evaluator(groq_400_then_200, qwen_single, dataset, tmp_path):  # noqa: F811
    out = tmp_path / "live"
    assert cli(out) == 0
    entries = ledger_of(out)
    assert entries and all(
        [(a["status"], a["retry_reason"]) for a in e["attempts"]] == [(400, PARAMETER_FALLBACK), (200, "")]
        for e in entries
        if e["final_state"] == "succeeded"
    )
    csv_text = (out / "provider_request_evidence.csv").read_text(encoding="utf-8")
    assert PARAMETER_FALLBACK in csv_text
    verdict, bad = verify(out)
    assert not bad and verdict.verdict == "PASSED"


def test_taking_the_reason_out_of_the_ledger_is_caught(groq_400_then_200, qwen_single, dataset, tmp_path):  # noqa: F811
    out = tmp_path / "live"
    assert cli(out) == 0
    path = out / LEDGER_NAME
    lines = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(raw)
        for a in row.get("attempts", []):
            a["retry_reason"] = ""
        lines.append(json.dumps(row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    man_path = out / "experiment_manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    man["files"] = {n: hashlib.sha256((out / n).read_bytes()).hexdigest() for n in man["files"]}
    man_path.write_text(json.dumps(man, indent=2), encoding="utf-8")
    failed = verify(out)[1]
    assert failed and any("retry_reason" in str(c) for c in failed), failed
