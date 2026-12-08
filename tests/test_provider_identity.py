"""Phase A hardening, P0.3: a resume must not silently continue under another account.

The identity is stored as a user-chosen label and/or an HMAC-SHA256 keyed with a secret the user keeps; never the API key, never a plain hash
of it. A key that nothing identifies is `unknown`, and a resume under `unknown` is refused unless the user accepts that explicitly."""

import hashlib
import json
from pathlib import Path

import pytest

from benchmarks import runner
from benchmarks.run_config import (
    ResumeRejected,
    UnknownIdentityWarning,
    check_resume,
    checkpoint_header,
    config_diff,
    config_fingerprint,
    credential_identity,
    identity_inputs,
)
from tests.test_run_config import cfg, ds  # noqa: F401  (the dataset fixture and the config helper)

V2 = Path(__file__).resolve().parent.parent / "benchmarks" / "datasets" / "v2"
KEY_A, KEY_B = "gsk_account_A_0123456789abcdef", "gsk_account_B_0123456789abcdef"
HMAC_1, HMAC_2 = "first-hmac-secret-0123456789", "second-hmac-secret-9876543210"


def live(ds, key="k" * 12, **kw):  # noqa: F811
    keys = kw.pop("keys", {"groq": key, "gemini": ""})
    return cfg(ds, mock=False, keys=keys, **kw)


def ident(c, pid="groq"):
    return c["provider_identity"][pid]


def test_the_same_key_gives_the_same_identity_and_another_key_another(ds):  # noqa: F811
    first, again, other = (live(ds, k, identity_hmac_key=HMAC_1) for k in (KEY_A, KEY_A, KEY_B))
    assert ident(first) == ident(again) and config_fingerprint(first) == config_fingerprint(again)
    assert ident(first)["state"] == "identified" and ident(other)["hmac_sha256"] != ident(first)["hmac_sha256"]
    assert config_fingerprint(other) != config_fingerprint(first)


def test_the_same_provider_and_endpoint_under_another_account_has_another_fingerprint(ds):  # noqa: F811
    a, b = live(ds, KEY_A, account_labels={"groq": "team-a"}), live(ds, KEY_A, account_labels={"groq": "team-b"})
    assert a["endpoints"] == b["endpoints"] and a["strategy_map"] == b["strategy_map"]  # same provider type, endpoint and models
    assert config_fingerprint(a) != config_fingerprint(b)
    assert [d[0] for d in config_diff(a, b)] == ["provider_identity.groq.account"]


def test_the_same_endpoint_with_another_credential_has_another_fingerprint(ds):  # noqa: F811
    a, b = live(ds, KEY_A, identity_hmac_key=HMAC_1), live(ds, KEY_B, identity_hmac_key=HMAC_1)
    assert a["endpoints"] == b["endpoints"] and config_fingerprint(a) != config_fingerprint(b)


def test_the_key_of_one_provider_does_not_look_like_the_same_key_at_another():
    one = credential_identity("groq", KEY_A, "", None, HMAC_1, mock=False)
    two = credential_identity("gemini", KEY_A, "", None, HMAC_1, mock=False)
    assert one["hmac_sha256"] != two["hmac_sha256"]


def test_the_identity_is_a_keyed_hmac_not_a_plain_hash_of_the_key():
    got = credential_identity("groq", KEY_A, "", None, HMAC_1, mock=False)["hmac_sha256"]
    assert got not in {hashlib.sha256(KEY_A.encode()).hexdigest(), hashlib.sha256(f"groq{KEY_A}".encode()).hexdigest()}
    assert got != credential_identity("groq", KEY_A, "", None, HMAC_2, mock=False)["hmac_sha256"]  # nothing but the HMAC key makes it computable


def test_a_changed_hmac_key_is_refused_and_the_message_says_what_may_have_changed(ds):  # noqa: F811
    old, new = live(ds, KEY_A, identity_hmac_key=HMAC_1), live(ds, KEY_A, identity_hmac_key=HMAC_2)
    with pytest.raises(ResumeRejected, match=r"provider_identity\.groq\.hmac_sha256") as e:
        check_resume(checkpoint_header(old), new)
    assert "AUTOQUIZ_IDENTITY_HMAC_KEY changed" in str(e.value)
    assert KEY_A not in str(e.value) and HMAC_1 not in str(e.value) and HMAC_2 not in str(e.value)


def test_a_missing_hmac_key_does_not_pass_for_the_one_that_was_used(ds):  # noqa: F811
    old, missing = live(ds, KEY_A, identity_hmac_key=HMAC_1), live(ds, KEY_A)
    assert ident(missing)["state"] == "unknown"
    with pytest.raises(ResumeRejected, match="provider_identity"):
        check_resume(checkpoint_header(old), missing)  # known -> unknown is a difference, not a pass


def test_resume_under_another_account_is_refused_under_both_policies(ds):  # noqa: F811
    old, new = live(ds, KEY_A, identity_hmac_key=HMAC_1), live(ds, KEY_B, identity_hmac_key=HMAC_1)
    for policy in ("strict", "warn"):
        with pytest.raises(ResumeRejected, match=r"provider_identity\.groq"):
            check_resume(checkpoint_header(old), new, policy)


def test_resume_with_the_same_identity_passes_silently(ds, recwarn):  # noqa: F811
    c = live(ds, KEY_A, identity_hmac_key=HMAC_1, account_labels={"groq": "team-a"})
    check_resume(checkpoint_header(c), live(ds, KEY_A, identity_hmac_key=HMAC_1, account_labels={"groq": "team-a"}))
    assert not recwarn.list


def test_an_unknown_identity_is_not_claimed_to_be_the_same_and_the_resume_is_refused_by_default(ds):  # noqa: F811
    a, b = live(ds, KEY_A), live(ds, KEY_B)
    assert ident(a) == ident(b) == {"state": "unknown", "reason": ident(a)["reason"]}  # two different keys, indistinguishable: so no claim
    assert config_fingerprint(a) == config_fingerprint(b)  # ...which is exactly why the policy, not the fingerprint, must stop it
    with pytest.raises(ResumeRejected, match="unknown") as e:
        check_resume(checkpoint_header(a), b)
    assert "--allow-unknown-identity" in str(e.value) and "AUTOQUIZ_ACCOUNT_" in str(e.value)
    assert KEY_A not in str(e.value) and KEY_B not in str(e.value)


def test_unknown_identity_may_be_accepted_explicitly_and_then_warns(ds):  # noqa: F811
    a, b = live(ds, KEY_A), live(ds, KEY_B)
    with pytest.warns(UnknownIdentityWarning, match="groq"):
        check_resume(checkpoint_header(a), b, "warn")


def test_an_unknown_policy_name_is_an_error_not_a_silent_default(ds):  # noqa: F811
    with pytest.raises(ValueError):
        check_resume(checkpoint_header(live(ds)), live(ds), "lenient")


def test_no_credential_means_no_identity_to_check(ds, recwarn):  # noqa: F811
    c = live(ds, keys={"groq": "", "ollama": "local"})
    assert ident(c, "groq") == {"state": "absent"} and ident(c, "ollama") == {"state": "none"}
    check_resume(checkpoint_header(c), live(ds, keys={"groq": "", "ollama": "local"}))  # nothing unknown: strict has nothing to refuse
    assert not recwarn.list


def test_a_mock_run_has_no_real_credential_and_needs_no_identity(ds):  # noqa: F811
    c = cfg(ds, keys={"groq": "mock-key", "ollama": "mock-key"})
    assert ident(c) == {"state": "mock"}
    check_resume(checkpoint_header(c), cfg(ds, keys={"groq": "mock-key", "ollama": "mock-key"}))


def test_credentials_in_the_ollama_url_are_part_of_the_identity(ds, monkeypatch):  # noqa: F811
    def with_host(host):
        monkeypatch.setenv("OLLAMA_HOST", host)
        return live(ds, keys={"groq": "", "ollama": "local"}, identity_hmac_key=HMAC_1)

    a, b = with_host("https://alice:pw1@example.test:9443"), with_host("https://bob:pw2@example.test:9443")
    assert a["endpoints"] == b["endpoints"] and ident(a, "ollama")["hmac_sha256"] != ident(b, "ollama")["hmac_sha256"]
    assert config_fingerprint(a) != config_fingerprint(b)
    assert "alice" not in json.dumps(a) and "pw1" not in json.dumps(a)


def test_a_label_must_be_plain_and_may_not_contain_the_credential():
    with pytest.raises(ValueError, match="AUTOQUIZ_ACCOUNT_GROQ") as e:
        identity_inputs({"AUTOQUIZ_ACCOUNT_GROQ": "bad label with spaces"})
    assert "bad label" not in str(e.value)  # the variable is named, its value is not
    with pytest.raises(ValueError, match="contains the credential") as e:
        credential_identity("groq", KEY_A, "", f"x-{KEY_A}", None, mock=False)
    assert KEY_A not in str(e.value)
    with pytest.raises(ValueError, match="at least 16"):
        identity_inputs({"AUTOQUIZ_IDENTITY_HMAC_KEY": "short"})
    assert identity_inputs({"AUTOQUIZ_ACCOUNT_GROQ": " team-a ", "AUTOQUIZ_IDENTITY_HMAC_KEY": HMAC_1}) == ({"groq": "team-a"}, HMAC_1)


def test_no_key_and_no_hmac_key_appears_in_the_configuration(ds):  # noqa: F811
    text = json.dumps(live(ds, KEY_A, identity_hmac_key=HMAC_1, account_labels={"groq": "team-a"}))
    assert KEY_A not in text and HMAC_1 not in text and "team-a" in text


# ---- through the runner (live runs; no network: the HTTP session is the fake the other live tests use) ----
def run_live(out, *extra):
    from tests.test_rate_limit_evidence import cli

    return cli(out, *extra)


@pytest.fixture
def fake(monkeypatch):
    from tests.test_rate_limit_evidence import FakeApi

    for name in ("AUTOQUIZ_IDENTITY_HMAC_KEY", "AUTOQUIZ_ACCOUNT_GROQ", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GROQ_API_KEY", KEY_A)
    return FakeApi(monkeypatch)


def test_the_runner_refuses_an_unidentified_resume_and_accepts_an_identified_one(fake, tmp_path, monkeypatch, capsys):
    out = tmp_path / "o"
    assert run_live(out) == 0  # a fresh run needs no identity
    ckpt = out / "checkpoint.jsonl"
    before = ckpt.read_bytes()
    capsys.readouterr()
    assert run_live(out, "--resume") == 2
    err = capsys.readouterr().err
    assert "RESUME REJECTED" in err and "--allow-unknown-identity" in err and KEY_A not in err and ckpt.read_bytes() == before
    monkeypatch.setenv("AUTOQUIZ_ACCOUNT_GROQ", "team-a")  # a resume that names an account when the run did not: a different configuration
    assert run_live(out, "--resume") == 2 and "provider_identity" in capsys.readouterr().err and ckpt.read_bytes() == before


def test_the_runner_resumes_under_the_same_account_and_refuses_another(fake, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("AUTOQUIZ_ACCOUNT_GROQ", "team-a")
    monkeypatch.setenv("AUTOQUIZ_IDENTITY_HMAC_KEY", HMAC_1)
    out = tmp_path / "o"
    assert run_live(out) == 0 and run_live(out, "--resume") == 0
    capsys.readouterr()
    monkeypatch.setenv("GROQ_API_KEY", KEY_B)  # another key, the same label: the HMAC still tells them apart
    assert run_live(out, "--resume") == 2
    assert "provider_identity.groq.hmac_sha256" in capsys.readouterr().err
    monkeypatch.setenv("GROQ_API_KEY", KEY_A)
    monkeypatch.setenv("AUTOQUIZ_IDENTITY_HMAC_KEY", HMAC_2)
    assert run_live(out, "--resume") == 2
    err = capsys.readouterr().err
    assert "AUTOQUIZ_IDENTITY_HMAC_KEY changed" in err and HMAC_1 not in err and HMAC_2 not in err
    files = "".join(f.read_text(encoding="utf-8", errors="replace") for f in out.iterdir() if f.is_file())
    assert KEY_A not in files and KEY_B not in files and HMAC_1 not in files and HMAC_2 not in files


def test_allow_unknown_identity_resumes_with_a_warning(fake, tmp_path, recwarn):
    out = tmp_path / "o"
    assert run_live(out) == 0 and run_live(out, "--resume", "--allow-unknown-identity") == 0
    assert any(issubclass(w.category, UnknownIdentityWarning) for w in recwarn.list)


def test_a_malformed_identity_setting_stops_the_runner_without_echoing_it(fake, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("AUTOQUIZ_ACCOUNT_GROQ", "not valid!!")
    assert runner.main(["--dataset", str(V2), "--strategy", "single", "--mock", "--out-dir", str(tmp_path / "o")]) == 2
    err = capsys.readouterr().err
    assert "AUTOQUIZ_ACCOUNT_GROQ" in err and "not valid" not in err
