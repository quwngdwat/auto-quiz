"""Unit tests for UI logic (_ensure_consent, save_keys, answer display, mark) using fakes."""
import queue
import sys
import types

from autoquiz.core.config import CLOUD_PROVIDERS, PROVIDERS
from autoquiz.storage.history_store import HistoryStore
from autoquiz.storage.secrets import SecretStore


def _import_app_module():
    try:
        import tkinter  # noqa: F401
    except ImportError:
        tk_stub = types.ModuleType("tkinter")
        tk_stub.ttk = types.ModuleType("tkinter.ttk")
        tk_stub.font = types.ModuleType("tkinter.font")
        tk_stub.messagebox = types.ModuleType("tkinter.messagebox")
        tk_stub.Tk = object
        tk_stub.Toplevel = object
        sys.modules.setdefault("tkinter", tk_stub)
        sys.modules.setdefault("tkinter.ttk", tk_stub.ttk)
        sys.modules.setdefault("tkinter.font", tk_stub.font)
        sys.modules.setdefault("tkinter.messagebox", tk_stub.messagebox)
    if "keyboard" not in sys.modules:
        sys.modules["keyboard"] = types.ModuleType("keyboard")

    from autoquiz.ui import app as app_mod

    return app_mod


class FakeVar:
    def __init__(self, value=""):
        self._value = value

    def get(self):
        return self._value

    def set(self, value):
        self._value = value


class FakeLabel:
    def __init__(self):
        self.props = {}

    def config(self, **kw):
        self.props.update(kw)

    def cget(self, key):
        return self.props.get(key, "")


class FakeRoot:
    def __init__(self):
        self.clipboard = ""

    def clipboard_clear(self):
        self.clipboard = ""

    def clipboard_append(self, text):
        self.clipboard += text

    def after(self, *_a):
        pass


class FakeVault:
    def __init__(self):
        self.data = {}

    def get_password(self, service, name):
        return self.data.get((service, name))

    def set_password(self, service, name, value):
        self.data[service, name] = value

    def delete_password(self, service, name):
        self.data.pop((service, name), None)


def _make_fake_app(app_mod, cfg=None, vault=None):
    app = app_mod.App.__new__(app_mod.App)
    app.root = FakeRoot()
    app.cfg = {} if cfg is None else cfg
    app.secrets = SecretStore(app.cfg, vault or FakeVault())
    app.q = queue.Queue()
    app.allow_vars = {p: FakeVar(p in app.allowed()) for p in CLOUD_PROVIDERS}
    app.key_vars = {p: FakeVar(app.secrets.get_saved(PROVIDERS[p]["cfg"])) for p in CLOUD_PROVIDERS}
    app.key_lbl = FakeLabel()
    app.ans_num = FakeLabel()
    app.ans_lbl = FakeLabel()
    app.ollama_name = None
    app.history = HistoryStore(enabled=True)
    app.solver = types.SimpleNamespace(cooldown={}, last=None, mark=lambda ok: False)
    return app


def test_ensure_consent_respects_refusal_and_approval(monkeypatch):
    app_mod = _import_app_module()
    app = _make_fake_app(app_mod)
    monkeypatch.setattr(app_mod, "save_cfg", lambda cfg: None)

    monkeypatch.setattr(app_mod, "ask_consent", lambda _r, _p: False)
    assert app._ensure_consent({"groq": "k", "gemini": ""}) is True
    assert app.allowed() == []
    assert app.cfg["consent_asked"] == ["groq"]
    assert app.allow_vars["groq"].get() is False

    # Already asked -> prompt is not shown again
    monkeypatch.setattr(app_mod, "ask_consent", lambda *_a: (_ for _ in ()).throw(AssertionError("re-asked")))
    assert app._ensure_consent({"groq": "k"}) is True

    # New provider approved
    monkeypatch.setattr(app_mod, "ask_consent", lambda _r, _p: True)
    assert app._ensure_consent({"groq": "k", "gemini": "g"}) is True
    assert app.allowed() == ["gemini"]
    assert app.allow_vars["gemini"].get() is True


def test_save_keys_does_not_persist_env_vars(monkeypatch):
    app_mod = _import_app_module()
    monkeypatch.setenv("GROQ_API_KEY", "env-groq-secret")
    monkeypatch.setattr(app_mod, "save_cfg", lambda cfg: None)
    vault = FakeVault()
    app = _make_fake_app(app_mod, vault=vault)

    # Env var is available at runtime, but never prefilled into the editable box
    assert app.get_key("groq") == "env-groq-secret"
    assert app.key_vars["groq"].get() == ""

    app.key_vars["gemini"].set("user-gemini-key")
    app.save_keys()

    assert vault.get_password("auto-solve", "api_key") is None
    assert vault.get_password("auto-solve", "gemini_key") == "user-gemini-key"
    assert app.get_key("groq") == "env-groq-secret"


def test_set_answer_and_copy_answer():
    app_mod = _import_app_module()
    app = _make_fake_app(app_mod)

    app.set_answer("6")
    assert app.ans_num.cget("text") == "·" and app.ans_lbl.cget("text") == "6"
    app.copy_answer()
    assert app.root.clipboard == "6"

    app.root.clipboard = ""
    app.set_answer("Option 3")
    assert app.ans_num.cget("text") == "3" and app.ans_lbl.cget("text") == "(pick by position)"
    app.copy_answer()
    assert app.root.clipboard == ""

    app.set_answer("3) Tokyo")
    assert app.ans_num.cget("text") == "3" and app.ans_lbl.cget("text") == "Tokyo"
    app.copy_answer()
    assert app.root.clipboard == "Tokyo"


def test_ui_mark_reports_when_history_disabled():
    app_mod = _import_app_module()
    app = _make_fake_app(app_mod)
    app.history = HistoryStore(enabled=False)
    from autoquiz.engine.pipeline import Solver

    app.solver = Solver(capture=lambda _r: None, history=app.history, events=app.q)
    app.solver.last = {"final": "3) Tokyo", "answers": {}}
    app.mark(True)
    logged = []
    while not app.q.empty():
        logged.append(app.q.get())
    assert any(k == "log" and "History is disabled" in v for k, v in logged)
    assert not any(k == "log" and "Recorded:" in v for k, v in logged)
