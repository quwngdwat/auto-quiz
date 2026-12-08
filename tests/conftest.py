import os
from concurrent.futures import ThreadPoolExecutor

import helpers
import pytest


@pytest.fixture(autouse=True)
def _restore_environ():
    """load_dotenv() and friends write os.environ directly: whatever a test sets must not reach the next test.
    Requested by _isolate_user_data below, so it is set up first and torn down last (after monkeypatch's own undo)."""
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


@pytest.fixture(autouse=True)
def _isolate_user_data(_restore_environ, monkeypatch, tmp_path):
    """Never read or modify the developer's real %APPDATA%\\AutoSolve during tests."""
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))


@pytest.fixture(autouse=True)
def _drain_solver_workers(monkeypatch):
    """A Solver leaves model calls running after the winner is known. Without a wait they outlive their test and hit the
    next test's fake SESSION.post, which showed up as a flaky call count. Requesting monkeypatch tears this down before the
    test's own patches are undone, so stragglers still talk to the fakes they were started with.
    Tests that count calls across two solves use helpers.settle() in between."""
    helpers.PENDING.clear()
    real_submit = ThreadPoolExecutor.submit

    def submit(self, fn, /, *args, **kwargs):
        fut = real_submit(self, fn, *args, **kwargs)
        if getattr(self, "_thread_name_prefix", "") == "autoquiz":
            helpers.PENDING.append(fut)
        return fut

    monkeypatch.setattr(ThreadPoolExecutor, "submit", submit)
    yield
    helpers.settle()
