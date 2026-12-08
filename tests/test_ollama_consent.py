"""A non-local Ollama (LAN or internet) must not receive a screenshot before the user agrees."""

import pytest
from helpers import KEYS, aq
from PIL import Image

from autoquiz.core.config import classify_endpoint, endpoint_origin, is_local_endpoint
from autoquiz.core.logger import redact
from autoquiz.engine import pipeline


@pytest.mark.parametrize(
    ("url", "kind"),
    [
        ("http://localhost:11434", "loopback"),
        ("http://127.0.0.1:11434", "loopback"),
        ("http://127.5.5.5", "loopback"),
        ("http://[::1]:11434", "loopback"),
        ("http://[::ffff:127.0.0.1]:11434", "loopback"),
        ("https://localhost", "loopback"),
        ("http://192.168.1.50:11434", "private"),
        ("http://10.0.0.2:11434", "private"),
        ("http://172.16.4.4", "private"),
        ("http://169.254.10.1", "private"),
        ("http://[fe80::1]:11434", "private"),
        ("http://0.0.0.0:11434", "private"),
        ("http://8.8.8.8:11434", "public"),
        ("https://[2001:4860:4860::8888]", "public"),
        ("https://ollama.example.com", "hostname"),
        ("http://localhost.evil.com:11434", "hostname"),  # looks local, is not
        ("http://127.0.0.1.evil.com", "hostname"),
        ("http://127.0.0.1@evil.com", "hostname"),  # userinfo trick: the host is evil.com
        ("http://2130706433:11434", "hostname"),  # decimal IP form: never trusted as loopback
        ("http://foo.localhost", "hostname"),
        ("ftp://127.0.0.1", "invalid"),
        ("http://", "invalid"),
        ("http://127.0.0.1:99999", "invalid"),
        ("not a url", "invalid"),
        ("", "invalid"),
        (None, "invalid"),
    ],
)
def test_classify_endpoint(url, kind):
    assert classify_endpoint(url) == kind
    assert is_local_endpoint(url) is (kind == "loopback")


def test_origin_drops_credentials_path_and_query():
    assert endpoint_origin("http://user:s3cret@Ollama.LAN:11434/v1?x=1") == "http://ollama.lan:11434"
    assert "s3cret" not in redact("connection to http://user:s3cret@host:11434/api failed")


# ---- the Solver sends nothing before consent -------------------------------------------------------------------------
class Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, provider, key, model, messages, raw=False, min_timeout=0, **_):
        self.calls.append((provider, messages))
        return f"{provider}/{model}", "3) Tokyo", 0.0


def solver(monkeypatch, host, consent=None):
    monkeypatch.setenv("OLLAMA_HOST", host)
    listed = []
    rec = Recorder()
    app = pipeline.Solver(
        capture=lambda _r: Image.new("RGB", (200, 100), "white"),
        llm=rec,
        list_local_models=lambda: listed.append(1) or ["llava:latest"],
        has_ocr=False,
        ollama_consent=consent,
    )
    app.running.set()
    app.ollama_target(fresh=True)  # what the app does at start-up and every 20 s
    app.opts = {"keys": KEYS, "region": None, "model": "Ollama (Local AI)", "mode": aq.MODES[1], "sound": False}
    return app, rec, listed


def ollama_calls(rec):
    return [c for c in rec.calls if c[0] == "ollama"]


@pytest.mark.parametrize("host", ["192.168.1.50:11434", "http://8.8.8.8:11434", "https://ollama.example.com", "evil.example:11434"])
def test_remote_ollama_without_consent_gets_nothing(monkeypatch, host):
    app, rec, listed = solver(monkeypatch, host)
    app.solve_once()
    assert ollama_calls(rec) == [] and listed == []  # not even the model list is requested
    assert app.ollama_target(fresh=True) is None
    assert any("not on this computer" in str(v) for k, v in list(app.q.queue) if k == "log")  # said once


def test_remote_ollama_with_consent_for_another_address_gets_nothing(monkeypatch):
    app, rec, _ = solver(monkeypatch, "192.168.1.50:11434", consent=lambda origin: origin == "http://192.168.1.99:11434")
    app.solve_once()
    assert ollama_calls(rec) == []


def test_remote_ollama_with_consent_is_used(monkeypatch):
    asked = []
    app, rec, listed = solver(monkeypatch, "192.168.1.50:11434", consent=lambda origin: asked.append(origin) or True)
    app.solve_once()
    assert ollama_calls(rec) and listed and set(asked) == {"http://192.168.1.50:11434"}


@pytest.mark.parametrize("host", ["", "localhost:11434", "127.0.0.1:11434", "http://[::1]:11434"])
def test_local_ollama_needs_no_consent(monkeypatch, host):
    app, rec, _ = solver(monkeypatch, host)
    app.solve_once()
    assert ollama_calls(rec)


def test_consent_can_be_withdrawn_between_solves(monkeypatch):
    allowed = [True]
    app, rec, _ = solver(monkeypatch, "10.1.1.1:11434", consent=lambda _o: allowed[0])
    app.solve_once()
    assert ollama_calls(rec)
    rec.calls.clear()
    allowed[0] = False
    app.solve_once()
    assert ollama_calls(rec) == []
