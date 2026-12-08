"""Provider request/response traceability. The response bodies below follow the shapes the vendors document
(Groq x_groq.id, Cohere v2 usage.billed_units/tokens, OpenRouter generation id and usage.cost, Gemini/Ollama OpenAI-style).
They are hand-written test fixtures, NOT recorded live responses."""

import csv
import json

import pytest
import requests

from autoquiz.core.exceptions import RateLimited
from autoquiz.providers import base, registry
from autoquiz.providers.base import ChatProvider, GenerateRequest, safe_headers
from benchmarks.evaluator import _append_checkpoint, _load_checkpoint
from benchmarks.ledger import AttemptLedger, ledgered
from benchmarks.reporter import EVIDENCE_COLUMNS, evidence_rows, write_provider_evidence
from benchmarks.schemas.question import Question
from benchmarks.schemas.result import ModelResponseRecord, QuestionEvaluation
from benchmarks.strategies.base import invoke_model, make_cached_executor

MSG = [{"role": "user", "content": "x"}]
KEY = "gsk_test_key_0123456789"


class Reply:
    def __init__(self, status=200, data=None, headers=None, lines=None):
        self.status_code, self.text, self.headers = status, "", headers or {}
        self._data, self.lines = data, lines

    def json(self):
        return self._data

    def iter_lines(self, chunk_size=512):
        yield from self.lines or []

    def close(self):
        pass


def chat(content="3) x", **extra):
    return {"choices": [{"finish_reason": "stop", "message": {"content": content}}], **extra}


def script(monkeypatch, *steps):
    queue = list(steps)

    def post(url, headers=None, json=None, timeout=None, **kw):
        step = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(step, Exception):
            raise step
        return step

    monkeypatch.setattr(base.SESSION, "post", post)
    monkeypatch.setattr(ChatProvider, "backoff_base", 0.001)


def gen(provider, **kw):
    return registry.get(provider).generate(GenerateRequest(model="m", messages=MSG, key=KEY, **kw))


def test_groq_request_id_comes_from_the_documented_body_field(monkeypatch):
    body = chat(
        id="chatcmpl-abc",
        model="openai/gpt-oss-120b",
        created=1_760_000_000,
        x_groq={"id": "req_01hxyz"},
        usage={"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16, "queue_time": 0.01},
    )
    script(monkeypatch, Reply(data=body, headers={"Date": "Thu, 04 Dec 2026 01:00:00 GMT"}))
    r = gen("groq")
    assert (r.request_id, r.request_id_source, r.response_id) == ("req_01hxyz", "body:x_groq.id", "chatcmpl-abc")
    assert (r.input_tokens, r.output_tokens) == (11, 5)
    assert r.provider_usage == {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16, "queue_time": 0.01}
    assert r.provider_model_version == "openai/gpt-oss-120b" and r.response_timestamp.endswith("Z") and r.http_status == 200
    assert r.raw_text == "3) x" and r.local_correlation_id and len(r.attempts) == 1 and r.attempts[0].status == 200


def test_a_request_id_header_is_used_only_when_present_and_says_where_it_came_from(monkeypatch):
    script(monkeypatch, Reply(data=chat(id="c1"), headers={"X-Request-Id": "hdr-123"}))
    r = gen("groq")
    assert (r.request_id, r.request_id_source) == ("hdr-123", "header:x-request-id")


def test_missing_ids_stay_none_and_nothing_is_invented(monkeypatch):
    script(monkeypatch, Reply(data=chat()))  # no id, no usage, no model, no headers
    r = gen("gemini")
    assert (r.request_id, r.request_id_source, r.response_id, r.provider_model_version) == (None, None, None, None)
    assert (r.provider_usage, r.provider_cost_usd, r.response_timestamp, r.safe_response_metadata) == (None, None, None, None)
    assert (r.input_tokens, r.output_tokens) == (None, None)  # unknown, not 0
    assert r.local_correlation_id  # only this one is made locally


def test_gemini_body_id_is_the_response_id_with_no_request_id(monkeypatch):
    script(monkeypatch, Reply(data=chat(id="resp-1", usage={"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10})))
    r = gen("gemini")
    assert (r.request_id, r.response_id, r.input_tokens, r.output_tokens) == (None, "resp-1", 7, 3)


def cohere_body(**extra):
    return {
        "id": "5a50480a-cf52",
        "finish_reason": "COMPLETE",
        "message": {"role": "assistant", "content": [{"type": "text", "text": "3) x"}]},
        **extra,
    }


def test_cohere_v2_usage_reads_tokens_and_keeps_billed_units_apart(monkeypatch):
    usage = {"billed_units": {"input_tokens": 9, "output_tokens": 415}, "tokens": {"input_tokens": 71, "output_tokens": 415}}
    script(monkeypatch, Reply(data=cohere_body(usage=usage)))
    r = gen("cohere")
    assert (r.input_tokens, r.output_tokens) == (71, 415)  # processed tokens, not billed units
    assert r.provider_usage == usage and r.response_id == "5a50480a-cf52" and r.request_id is None


def test_cohere_legacy_meta_envelope_and_missing_usage(monkeypatch):
    meta = {
        "api_version": {"version": "1"},
        "billed_units": {"input_tokens": 17, "output_tokens": 12},
        "tokens": {"input_tokens": 83, "output_tokens": 12},
    }
    script(monkeypatch, Reply(data=cohere_body(meta=meta)))
    r = gen("cohere")
    assert (r.input_tokens, r.output_tokens) == (83, 12) and "api_version" not in (r.provider_usage or {})
    script(monkeypatch, Reply(data=cohere_body()))
    r = gen("cohere")
    assert (r.input_tokens, r.output_tokens, r.provider_usage) == (None, None, None)


def test_cohere_partial_usage_is_not_filled_with_zero(monkeypatch):
    script(monkeypatch, Reply(data=cohere_body(usage={"tokens": {"input_tokens": 5}})))
    assert (gen("cohere").input_tokens, gen("cohere").output_tokens) == (5, None)


@pytest.mark.parametrize("cost, expected", [(0.0015, 0.0015), (0, 0.0), (None, None), (-1, None), ("0.1", None)])
def test_openrouter_cost_is_only_what_the_provider_reports(monkeypatch, cost, expected):
    usage = {"prompt_tokens": 10, "completion_tokens": 25}
    if cost is not None:
        usage["cost"] = cost
    script(monkeypatch, Reply(data=chat(id="gen-123", usage=usage)))
    r = gen("openrouter")
    assert r.provider_cost_usd == expected and r.response_id == "gen-123"


def test_ollama_keeps_only_a_local_correlation_id(monkeypatch):
    script(
        monkeypatch,
        Reply(data=chat(id="chatcmpl-123")),
    )
    r = gen("ollama")
    assert (r.request_id, r.response_id) == (None, None) and r.local_correlation_id


def test_only_safe_headers_are_kept_and_secrets_never_reach_the_result(monkeypatch):
    headers = {
        "Authorization": f"Bearer {KEY}",
        "Set-Cookie": "session=topsecret",
        "X-Api-Key": KEY,
        "Date": "d",
        "X-Request-Id": "r1",
        "X-RateLimit-Remaining-Requests": "99",
        "Server": "x",
    }
    assert set(safe_headers(headers)) == {"date", "x-request-id", "x-ratelimit-remaining-requests"}
    script(monkeypatch, Reply(data=chat(id="c"), headers=headers))
    r = gen("groq")
    assert KEY not in repr(r) and "topsecret" not in repr(r)


def test_every_real_http_attempt_is_recorded_with_its_reason(monkeypatch):
    script(monkeypatch, Reply(503, headers={"x-request-id": "r-first"}), requests.exceptions.ConnectionError(), Reply(data=chat(id="ok")))
    r = gen("groq", max_retries=2)
    a = r.attempts
    assert [x.attempt for x in a] == [1, 2, 3] and [x.status for x in a] == [503, None, 200]
    assert (a[0].retry_reason, a[0].request_id) == ("http_503", "r-first")
    assert (a[1].retry_reason, a[1].error) == ("connection_error", "connection_error")
    assert a[2].retry_reason == "" and all(x.started_utc.endswith("Z") and x.latency_ms >= 0 for x in a)


def test_a_failed_call_still_carries_its_attempts(monkeypatch):
    script(monkeypatch, Reply(429, headers={"retry-after": "3", "x-request-id": "r429"}))
    with pytest.raises(RateLimited) as info:
        gen("groq")
    assert [(x.status, x.request_id) for x in info.value.attempts] == [(429, "r429")]
    script(monkeypatch, requests.exceptions.ReadTimeout())
    with pytest.raises(RuntimeError) as info2:
        gen("groq")
    assert [(x.status, x.error) for x in info2.value.attempts] == [(None, "read_timeout")]


def test_a_cancelled_call_made_no_attempt(monkeypatch):
    script(monkeypatch, Reply(data=chat()))
    from autoquiz.core.exceptions import Cancelled

    with pytest.raises(Cancelled) as info:
        gen("groq", cancelled=lambda: True)
    assert info.value.attempts == ()


def test_streaming_reply_keeps_the_ids_and_usage_its_chunks_carry(monkeypatch):
    def line(obj):
        return b"data: " + json.dumps(obj).encode()

    lines = [
        line({"id": "chatcmpl-s", "model": "m1", "choices": [{"delta": {"content": "3) x"}}], "x_groq": {"id": "req_stream"}}),
        line({"choices": [{"delta": {}, "finish_reason": "stop"}], "x_groq": {"usage": {"prompt_tokens": 4, "completion_tokens": 2}}}),
        b"data: [DONE]",
    ]
    script(monkeypatch, Reply(lines=lines))
    r = gen("groq", on_delta=lambda _t: None)
    assert (r.request_id, r.response_id, r.provider_model_version) == ("req_stream", "chatcmpl-s", "m1")
    assert (r.input_tokens, r.output_tokens) == (4, 2)


# ---- benchmark side ----


def question():
    return Question(
        id="q1",
        category="mathematics",
        difficulty="easy",
        question_type="multiple_choice",
        question="2+2?",
        options={"A": "3", "B": "4"},
        correct_answer="B",
        explanation="",
        image=None,
        split="test",
        metadata={},
    )


def real_result(**kw):
    script_attempt = base.HttpAttempt(1, "2026-12-04T01:00:00.000Z", 120.5, 200, None)
    fields = dict(
        name="groq/m",
        text="2) 4",
        seconds=0.2,
        input_tokens=5,
        output_tokens=2,
        request_id="req_1",
        request_id_source="body:x_groq.id",
        response_id="chatcmpl-1",
        local_correlation_id="c1",
        http_status=200,
        attempts=(script_attempt,),
        raw_text="2) 4",
    )
    return base.GenerateResult(**{**fields, **kw})


def test_record_carries_the_provider_evidence_and_prompt_hash():
    rec = invoke_model(lambda *_a: real_result(), "groq", "m", question(), {})
    assert (rec.request_id, rec.response_id, rec.http_status, rec.raw_response, rec.cache_hit) == ("req_1", "chatcmpl-1", 200, "2) 4", False)
    assert rec.attempts[0]["status"] == 200 and len(rec.prompt_hash) == 64


def test_a_cache_hit_is_marked_and_is_not_a_new_request():
    calls = []

    def executor(*a):
        calls.append(a)
        return real_result()

    ledger = AttemptLedger()
    shared = make_cached_executor(ledgered(executor, ledger))  # the ledger is below the cache, as in the runner
    first = invoke_model(shared, "groq", "m", question(), {})
    second = invoke_model(shared, "groq", "m", question(), {})
    assert len(calls) == 1 and (first.cache_hit, second.cache_hit) == (False, True)
    assert second.request_id == first.request_id  # same provider response, shown again
    assert len(ledger.entries) == 1 and len(evidence_rows(ledger.entries)) == 1  # one real attempt, however many strategies read its answer


def test_short_rate_limit_then_success_is_one_call_with_continuous_attempts(monkeypatch):
    limited = RateLimited("groq/m", 0.01)
    limited.attempts = (base.HttpAttempt(1, "t", 1.0, 429),)
    seq = [limited, real_result()]

    def executor(*_a):
        step = seq.pop(0)
        if isinstance(step, Exception):
            raise step
        return step

    monkeypatch.setattr("time.sleep", lambda _s: None)
    rec = invoke_model(executor, "groq", "m", question(), {})
    assert [a["attempt"] for a in rec.attempts] == [1, 2] and [a["status"] for a in rec.attempts] == [429, 200]


def test_a_failed_call_is_recorded_with_its_attempts():
    def executor(*_a):
        e = RuntimeError("groq/m: request timed out")
        e.attempts = (base.HttpAttempt(1, "t", 5000.0, None, error="read_timeout"),)
        raise e

    rec = invoke_model(executor, "groq", "m", question(), {})
    assert rec.timed_out and rec.http_status is None and rec.attempts[0]["error"] == "read_timeout"


def entry(attempts, state="succeeded", **kw):
    return {
        "seq": 1,
        "session": 1,
        "strategy": "single",
        "phase": "test",
        "question_id": "q1",
        "provider": "groq",
        "model": "m",
        "final_state": state,
        "attempts": attempts,
        **kw,
    }


def test_verification_status_never_claims_more_than_the_artifact_shows():
    ok = {"attempt": 1, "started_utc": "t", "latency_ms": 1.0, "status": 200}
    assert evidence_rows([entry([ok], request_id="r", response_id="s")])[0]["verification_status"] == "provider metadata recorded"
    assert evidence_rows([entry([ok])])[0]["verification_status"] == "locally recorded only"
    assert evidence_rows([entry([{**ok, "status": None, "error": "read_timeout"}], "timeout")])[0]["verification_status"] == "unavailable"
    two = [{**ok, "status": 503, "retry_reason": "http_503"}, {**ok, "attempt": 2}]
    rows = evidence_rows([entry(two, request_id="r", response_id="s", input_tokens=5, output_tokens=2)])
    assert [r["verification_status"] for r in rows] == ["locally recorded only", "provider metadata recorded"]
    assert rows[0]["input_tokens"] == "" and rows[1]["input_tokens"] == 5  # usage belongs to the answered attempt only
    assert {r["verification_status"] for r in rows} <= {"locally recorded only", "provider metadata recorded", "unavailable"}


def test_a_failed_call_never_gets_the_ids_or_usage_of_a_success():
    bad = {"attempt": 1, "started_utc": "t", "latency_ms": 1.0, "status": 429}
    rows = evidence_rows([entry([bad], "rate_limited", request_id="would-be-wrong", input_tokens=9)])
    assert rows[0]["request_id"] == "" and rows[0]["input_tokens"] == "" and rows[0]["call_final_state"] == "rate_limited"


def test_evidence_csv_is_written_redacted_and_keeps_the_header_when_empty(tmp_path):
    failed = entry([{"attempt": 1, "started_utc": "t", "latency_ms": 1.0, "status": 500, "error": f"boom {KEY}"}], "failed")
    path = tmp_path / "e.csv"
    write_provider_evidence([failed], path, "e1", secrets=(KEY,))
    text = path.read_text()
    assert KEY not in text and "[REDACTED]" in text
    assert list(next(csv.DictReader(text.splitlines()))) == EVIDENCE_COLUMNS
    write_provider_evidence([], path)
    assert path.read_text().splitlines() == [",".join(EVIDENCE_COLUMNS)]


def evaluation(**rec):
    return QuestionEvaluation(
        strategy="single",
        question_id="q1",
        category="mathematics",
        difficulty="easy",
        split="test",
        predicted_raw="2) 4",
        predicted_label="B",
        ground_truth="B",
        correct=True,
        answered=True,
        confidence=None,
        latency_s=0.2,
        requests_count=1,
        timeout_count=0,
        error_count=0,
        input_tokens=5,
        output_tokens=2,
        cost_usd=None,
        unknown_cost_requests=1,
        model_responses=(ModelResponseRecord(model="groq/m", provider="groq", raw_answer="2) 4", normalized_key="2", latency_s=0.2, **rec),),
    )


def test_provenance_survives_checkpoint_and_resume(tmp_path):
    path = tmp_path / "ckpt.jsonl"
    path.write_text(json.dumps({"_meta": {"x": 1}}) + "\n")
    attempts = ({"attempt": 1, "started_utc": "t", "latency_ms": 2.0, "status": 200, "request_id": "r", "retry_reason": "", "error": ""},)
    ev = evaluation(request_id="r", response_id="s", provider_usage={"prompt_tokens": 5}, attempts=attempts, cache_hit=True, raw_response="2) 4")
    _append_checkpoint(path, ev)
    back = _load_checkpoint(path)[("single", "q1")]
    assert back.model_responses[0] == ev.model_responses[0] and isinstance(back.model_responses[0].attempts, tuple)


def test_checkpoint_written_before_v6_still_loads(tmp_path):
    path = tmp_path / "old.jsonl"
    d = evaluation().to_dict()
    for k in (
        "request_id",
        "request_id_source",
        "response_id",
        "local_correlation_id",
        "provider_model_version",
        "provider_usage",
        "provider_cost_usd",
        "response_timestamp",
        "http_status",
        "attempts",
        "raw_response",
        "prompt_hash",
        "cache_hit",
    ):
        d["model_responses"][0].pop(k)
    path.write_text(json.dumps(d) + "\n")
    rec = _load_checkpoint(path)[("single", "q1")].model_responses[0]
    assert (rec.request_id, rec.attempts, rec.cache_hit, rec.provider_cost_usd) == (None, (), False, None)


def test_clean_id_accepts_only_a_short_printable_string():
    from autoquiz.providers.base import clean_id

    assert clean_id("  req_1 ") == "req_1"
    assert [clean_id(v) for v in ("x" * 201, "a\nb", "", "  ", None, 7)] == [None] * 6
