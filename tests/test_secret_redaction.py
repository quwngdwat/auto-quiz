"""Phase A hardening, P0.1: no credential reaches a file, a log or an error message of a benchmark.

The canaries are distinct strings, so a failure says which one leaked. Every file a run writes is read back and searched; nothing here is
mocked away except the HTTP session of the live run (the same fake the other live tests use)."""

import json
import logging
from pathlib import Path

import pytest
import requests

from autoquiz.core.config import INVALID_ENDPOINT, normalize_ollama_base, sanitize_endpoint
from autoquiz.providers import base, registry
from autoquiz.providers.base import GenerateRequest
from benchmarks import runner
from benchmarks.artifact_guard import SecretInArtifact, assert_no_credentials
from benchmarks.manifest import write_manifest
from tests.test_rate_limit_evidence import FakeApi, cli

V2 = Path(__file__).resolve().parent.parent / "benchmarks" / "datasets" / "v2"
USER, PASSWORD, QUERY_TOKEN, API_KEY, AUTH = (
    "canary-user",
    "canary-password",
    "canary-query-token",
    "gsk_canary_api_key_0123456789",
    "canary-auth-value",
)
HMAC_KEY = "canary-hmac-key-0123456789"
CANARIES = (USER, PASSWORD, QUERY_TOKEN, API_KEY, AUTH, "canary-fragment", HMAC_KEY)
HOST_WITH_SECRETS = f"https://{USER}:{PASSWORD}@example.test:9443/v1?token={QUERY_TOKEN}&authorization={AUTH}#canary-fragment"


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://user:pass@example.com/api", "https://example.com/api"),
        ("http://user@example.com:8080/api", "http://example.com:8080/api"),
        ("https://example.com/api?token=secret", "https://example.com/api"),
        ("https://example.com/api?key=secret&model=test", "https://example.com/api"),
        ("http://[::1]:11434/api", "http://[::1]:11434/api"),
        ("example.com:11434", "http://example.com:11434"),
        ("https://user:pass@example.com:8443/api?token=secret", "https://example.com:8443/api"),  # the example of the task
        ("user:pass@example.com:11434/v1", "http://example.com:11434/v1"),  # no scheme, with credentials
        ("http://user:pass@[fe80::1]:11434", "http://[fe80::1]:11434"),  # IPv6 with credentials
        ("HTTPS://Example.COM/Api#frag", "https://example.com/Api"),  # scheme and host are case-insensitive; the path is not
        ("http://127.0.0.1:11434", "http://127.0.0.1:11434"),
        ("https://user:p%40ss@example.com", "https://example.com"),  # an encoded @ in the password
        ("", ""),
        (None, ""),
    ],
)
def test_sanitize_endpoint_keeps_what_identifies_the_endpoint_and_drops_the_rest(url, expected):
    assert sanitize_endpoint(url) == expected


@pytest.mark.parametrize(
    "bad",
    [
        f"http://{USER}:{PASSWORD}@host:notaport/x",  # malformed port
        f"ftp://{USER}:{PASSWORD}@example.com/x",  # not http(s)
        f"http://{USER}:{PASSWORD}@[::1/x",  # unterminated IPv6
        f"http://{USER}:{PASSWORD}@/x",  # no host
        f"file://{USER}:{PASSWORD}@/etc/passwd",
    ],
)
def test_a_malformed_endpoint_fails_safe_and_echoes_nothing(bad):
    out = sanitize_endpoint(bad)
    assert out == INVALID_ENDPOINT and USER not in out and PASSWORD not in out


def test_the_url_that_is_called_is_not_changed(monkeypatch):
    """Sanitising is for what is stored. normalize_ollama_base and the provider still give the real URL, credentials included."""
    monkeypatch.setenv("OLLAMA_HOST", HOST_WITH_SECRETS)
    real = f"https://{USER}:{PASSWORD}@example.test:9443/v1"
    assert normalize_ollama_base(HOST_WITH_SECRETS) == real  # query and fragment were already dropped there; userinfo must stay for the request
    seen: list[str] = []

    class Ok:
        status_code, headers, text = 200, {}, ""

        @staticmethod
        def json():
            return {"choices": [{"finish_reason": "stop", "message": {"content": "1) a"}}]}

        @staticmethod
        def close():
            pass

    monkeypatch.setattr(base.SESSION, "post", lambda url, **kw: (seen.append(url), Ok())[1])
    registry.get("ollama").generate(GenerateRequest(model="m", messages=[{"role": "user", "content": "x"}]))
    assert seen == [f"{real}/v1/chat/completions"]


def files_of(out: Path) -> dict[str, str]:
    return {str(f.relative_to(out)): f.read_text(encoding="utf-8", errors="replace") for f in out.rglob("*") if f.is_file()}


def assert_clean(out: Path, *streams: str) -> None:
    files = files_of(out)
    assert {"checkpoint.jsonl", "experiment_manifest.json", "benchmark_results.json", "benchmark_metadata.json"} <= set(files)
    for name, text in {**files, **{f"<stream {i}>": s for i, s in enumerate(streams)}}.items():
        for canary in CANARIES:
            assert canary not in text, f"{canary!r} leaked into {name}"


def test_a_mock_run_writes_no_credential_anywhere(tmp_path, monkeypatch, capsys, caplog):
    monkeypatch.setenv("OLLAMA_HOST", HOST_WITH_SECRETS)
    monkeypatch.setenv("GROQ_API_KEY", API_KEY)
    out = tmp_path / "o"
    with caplog.at_level(logging.DEBUG):
        assert runner.main(["--dataset", str(V2), "--strategy", "single,majority", "--seed", "1", "--mock", "--out-dir", str(out)]) == 0
    shown = capsys.readouterr()
    assert_clean(out, shown.out, shown.err, caplog.text)
    cfg = json.loads((out / "checkpoint.jsonl").read_text(encoding="utf-8").splitlines()[0])["_meta"]["config"]
    assert cfg["endpoints"]["ollama"] == "https://example.test:9443/v1/v1/chat/completions"  # host, port and path are kept


def test_a_live_run_writes_no_credential_anywhere_and_resumes(tmp_path, monkeypatch, capsys, caplog):
    monkeypatch.setenv("OLLAMA_HOST", HOST_WITH_SECRETS)
    monkeypatch.setenv("GROQ_API_KEY", API_KEY)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("AUTOQUIZ_IDENTITY_HMAC_KEY", HMAC_KEY)  # without it the accounts are unknown and the resume is (rightly) refused
    FakeApi(monkeypatch)
    out = tmp_path / "o"
    with caplog.at_level(logging.DEBUG):
        assert cli(out) == 0
        assert cli(out, "--resume") == 0  # a resume reads the sanitised header back and finds the same configuration
    shown = capsys.readouterr()
    assert_clean(out, shown.out, shown.err, caplog.text)
    assert (out / "provider_attempt_ledger.jsonl").is_file()


def test_the_error_of_a_refused_resume_holds_no_credential(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OLLAMA_HOST", HOST_WITH_SECRETS)
    monkeypatch.setenv("GROQ_API_KEY", API_KEY)
    out = tmp_path / "o"
    argv = ["--dataset", str(V2), "--strategy", "single", "--mock", "--out-dir", str(out)]
    assert runner.main([*argv, "--seed", "1"]) == 0
    capsys.readouterr()
    assert runner.main([*argv, "--seed", "2", "--resume"]) == 2  # the diff of the two configurations is printed
    err = capsys.readouterr().err
    assert "RESUME REJECTED" in err and all(c not in err for c in CANARIES)


def test_a_provider_error_holds_no_credential(monkeypatch):
    """The exception a failed request raises (and the ledger records) is built without the URL; redact() is the second net."""
    monkeypatch.setenv("OLLAMA_HOST", HOST_WITH_SECRETS)
    monkeypatch.setattr(
        base.SESSION, "post", lambda *a, **k: (_ for _ in ()).throw(requests.exceptions.ConnectionError(f"failed for {HOST_WITH_SECRETS}"))
    )
    with pytest.raises(Exception) as e:
        registry.get("ollama").generate(GenerateRequest(model="m", messages=[{"role": "user", "content": "x"}]))
    assert all(c not in str(e.value) for c in CANARIES)


def test_the_guard_refuses_a_credential_it_is_handed(tmp_path):
    with pytest.raises(SecretInArtifact) as e:
        assert_no_credentials(json.dumps({"endpoint": f"http://{USER}:{PASSWORD}@h/x"}), "checkpoint header")
    assert USER not in str(e.value) and PASSWORD not in str(e.value) and "checkpoint header" in str(e.value)
    with pytest.raises(SecretInArtifact):
        assert_no_credentials('{"x": "has ' + API_KEY + '"}', "manifest", (API_KEY,))
    assert_no_credentials('{"a": "https://example.com:8443/api", "m": "a@b.c"}', "manifest", (API_KEY,))  # an e-mail address and a clean URL pass


def test_the_manifest_writer_refuses_a_config_that_holds_a_credential(tmp_path, monkeypatch):
    out = tmp_path / "o"
    assert runner.main(["--dataset", str(V2), "--strategy", "single", "--mock", "--out-dir", str(out)]) == 0
    before = (out / "experiment_manifest.json").read_bytes()
    with pytest.raises(SecretInArtifact):
        write_manifest(out, {"endpoint": f"https://{USER}:{PASSWORD}@example.test/v1"}, V2, V2.parent)
    assert (out / "experiment_manifest.json").read_bytes() == before  # refused before any byte was written


def test_the_checkpoint_writer_refuses_a_header_that_holds_a_credential(tmp_path):
    from benchmarks.evaluator import _ensure_checkpoint_header

    path = tmp_path / "c.jsonl"
    with pytest.raises(SecretInArtifact):
        _ensure_checkpoint_header(path, {"config": {"endpoints": {"ollama": f"https://{USER}:{PASSWORD}@example.test"}}})
    assert not path.exists()
