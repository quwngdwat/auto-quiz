"""API keys live in the OS credential store (Windows Credential Manager through `keyring`)."""

import os
from typing import Any

SERVICE = "auto-solve"


def system_backend() -> Any | None:
    """The keyring module when it has a working OS backend, else None."""
    try:
        import keyring
        from keyring.backends import fail
    except ImportError:
        return None
    if isinstance(keyring.get_keyring(), fail.Keyring):
        return None
    return keyring


class SecretStore:
    def __init__(self, cfg: dict[str, Any], backend: Any | None = None):
        self.cfg = cfg
        self.backend = backend

    @property
    def secure(self) -> bool:
        return self.backend is not None

    def get_saved(self, name: str) -> str:
        """Return only a key explicitly saved in the store/config, never from env vars."""
        if name in self.cfg:
            return str(self.cfg[name] or "").strip()
        value = ""
        if self.backend is not None:
            try:
                value = self.backend.get_password(SERVICE, name) or ""
            except Exception:
                value = ""
        return value.strip()

    def get(self, name: str, env: str = "") -> str:
        return (self.get_saved(name) or (os.environ.get(env, "") if env else "")).strip()

    def set(self, name: str, value: str) -> bool:
        """-> True when stored securely (or removed). The caller saves cfg afterwards."""
        value = value.strip()
        if self.backend is None:
            if value:
                self.cfg[name] = value  # plain text fallback: the UI warns about it
            else:
                self.cfg.pop(name, None)
            return False
        try:
            if value:
                self.backend.set_password(SERVICE, name, value)
                if self.backend.get_password(SERVICE, name) != value:
                    raise RuntimeError("read-back failed")
            elif self.backend.get_password(SERVICE, name) is not None:
                self.backend.delete_password(SERVICE, name)
        except Exception:
            # Override stale vault entry (new value or "" deletion tombstone) so revoked keys cannot leak back.
            self.cfg[name] = value
            return False
        self.cfg.pop(name, None)
        return True

    def migrate(self, names: list[str]) -> int:
        """Move plain-text keys out of the config file. A key is removed only after it was stored."""
        if self.backend is None:
            return 0
        return sum(1 for n in names if n in self.cfg and self.set(n, str(self.cfg[n] or "")))
