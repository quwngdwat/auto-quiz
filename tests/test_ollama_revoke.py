"""Revoking remote-Ollama consent: persisted, effective on the next request, re-asked on the next Start."""

import json
import types

import pytest
from test_ollama_consent import ollama_calls, solver
from test_ui import _import_app_module, _make_fake_app

from autoquiz.core.config import data_path
from autoquiz.storage.config_store import load_cfg

ORIGIN = "http://10.1.1.1:11434"
OTHER = "http://10.2.2.2:11434"


class Cache:
    def __init__(self):
        self.cleared = 0

    def clear(self):
        self.cleared += 1


class Running:
    def __init__(self, on):
        self.on = on

    def is_set(self):
        return self.on

    def clear(self):
        self.on = False


def make_app(cfg, running=False):
    app = _make_fake_app(_import_app_module(), cfg=cfg)
    app.solver = types.SimpleNamespace(cache=Cache(), phash_cache=Cache(), running=Running(running))
    app.log = lambda text: app.q.put(("log", text))
    return app


def test_lists_only_what_was_allowed():
    assert make_app({}).ollama_consents() == []
    assert make_app({"ollama_remote_consent": [ORIGIN, OTHER]}).ollama_consents() == [ORIGIN, OTHER]


def test_revoke_removes_one_address_and_forgets_that_it_was_asked():
    cfg = {"ollama_remote_consent": [ORIGIN, OTHER], "ollama_remote_asked": [ORIGIN, OTHER]}
    app = make_app(cfg)
    app.revoke_ollama_consent(ORIGIN)
    assert app.ollama_consents() == [OTHER]
    assert cfg["ollama_remote_asked"] == [OTHER]  # asked again on the next Start


def test_revoke_is_saved_to_disk():
    app = make_app({"ollama_remote_consent": [ORIGIN], "ollama_remote_asked": [ORIGIN]})
    app.revoke_ollama_consent(ORIGIN)
    saved = json.loads(open(data_path("quiz_config.json"), encoding="utf-8").read())
    assert saved["ollama_remote_consent"] == [] and load_cfg().get("ollama_remote_consent") == []


def test_revoke_clears_caches_and_stops_a_running_request():
    app = make_app({"ollama_remote_consent": [ORIGIN]}, running=True)
    app.revoke_ollama_consent(ORIGIN)
    assert app.solver.cache.cleared == 1 and app.solver.phash_cache.cleared == 1
    assert app.solver.running.on is False
    logs = []
    while not app.q.empty():
        k, v = app.q.get()
        logs.append(v)
    assert any("Revoked" in m and ORIGIN in m for m in logs)


def test_revoking_an_address_that_was_never_allowed_changes_nothing():
    cfg = {"ollama_remote_consent": [OTHER]}
    app = make_app(cfg)
    app.revoke_ollama_consent(ORIGIN)
    assert app.ollama_consents() == [OTHER]


def test_revoke_takes_effect_for_a_real_solver_on_the_next_request(monkeypatch):
    cfg = {"ollama_remote_consent": [ORIGIN]}
    app = make_app(cfg)
    solve, rec, listed = solver(monkeypatch, "10.1.1.1:11434", consent=lambda origin: origin in app.ollama_consents())
    solve.solve_once()
    assert ollama_calls(rec)  # allowed: used
    rec.calls.clear()
    before = len(listed)
    app.revoke_ollama_consent(ORIGIN)
    solve.solve_once()
    assert ollama_calls(rec) == []  # no screenshot, no prompt
    assert solve.ollama_target(fresh=True) is None
    assert len(listed) == before  # the remote model list is not queried either


def test_start_asks_again_after_revoke(monkeypatch):
    app_mod = _import_app_module()
    cfg = {"ollama_remote_consent": [ORIGIN], "ollama_remote_asked": [ORIGIN]}
    app = make_app(cfg)
    app.revoke_ollama_consent(ORIGIN)
    asked = []
    monkeypatch.setattr(app_mod.messagebox, "askyesno", lambda *a, **k: asked.append(a) or False)
    monkeypatch.setattr(app_mod, "ollama_base", lambda: ORIGIN)
    monkeypatch.setattr(app_mod, "save_cfg", lambda c: None)
    app._ensure_ollama_consent()
    assert len(asked) == 1  # not silently refused: the user is asked again
    assert app.ollama_consents() == []  # and "no" stays no


@pytest.mark.parametrize("bad", [None, "", "not a url"])
def test_revoke_tolerates_odd_input(bad):
    app = make_app({"ollama_remote_consent": [ORIGIN]})
    app.revoke_ollama_consent(bad)
    assert app.ollama_consents() == [ORIGIN]


class Node:
    def __init__(self, parent=None, text="", command=None):
        self.children, self.text, self.command = [], text, command
        if parent is not None:
            parent.children.append(self)

    def pack(self, **_kw):
        return self

    def destroy(self):
        self.children.clear()
        self.text = ""


def shown(node):
    return [node.text] if node.text else [t for c in node.children for t in shown(c)]


def test_settings_lists_allowed_addresses_and_revoke_button_updates_the_list(monkeypatch):
    _import_app_module()
    from autoquiz.ui import settings

    fake_tk = types.SimpleNamespace(Frame=lambda parent=None, **kw: Node(parent), Label=lambda parent=None, text="", **kw: Node(parent, text))
    monkeypatch.setattr(settings, "tk", fake_tk)
    app = make_app({"ollama_remote_consent": [ORIGIN, OTHER]})
    buttons = []
    app._font = lambda *a, **k: None
    app._flat_btn = lambda parent, text, cmd, **kw: buttons.append((text, cmd)) or Node(parent)
    root = Node()
    settings.build_ollama_consent(app, root)
    box = root.children[0]
    assert ORIGIN in shown(box) and OTHER in shown(box) and [b[0] for b in buttons] == ["Revoke", "Revoke"]
    buttons[0][1]()  # revoke the first address
    assert shown(box).count(ORIGIN) == 0 and OTHER in shown(box)
    assert app.ollama_consents() == [OTHER]


def test_settings_says_none_when_nothing_was_allowed(monkeypatch):
    _import_app_module()
    from autoquiz.ui import settings

    monkeypatch.setattr(
        settings,
        "tk",
        types.SimpleNamespace(Frame=lambda parent=None, **kw: Node(parent), Label=lambda parent=None, text="", **kw: Node(parent, text)),
    )
    app = make_app({})
    app._font = lambda *a, **k: None
    app._flat_btn = lambda *a, **k: pytest.fail("no Revoke button when nothing is allowed")
    root = Node()
    settings.build_ollama_consent(app, root)
    assert "none" in shown(root.children[0])
