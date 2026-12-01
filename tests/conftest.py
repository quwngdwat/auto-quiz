import pytest


@pytest.fixture(autouse=True)
def _isolate_user_data(monkeypatch, tmp_path):
    """Never read or modify the developer's real %APPDATA%\\AutoSolve during tests."""
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
