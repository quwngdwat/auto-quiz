import json
import os
import threading
import time
from typing import Any

from autoquiz.core.config import HISTORY_FILE, data_path

TIME_FORMAT = "%Y-%m-%d %H:%M:%S"


class HistoryStore:
    def __init__(self, path: str | None = None, enabled: bool = True, retention_days: int = 0):
        self._default_path = path is None
        self.path = path if path is not None else data_path(HISTORY_FILE)
        self.enabled = enabled
        self.retention_days = retention_days  # 0 = keep until deleted
        self._lock = threading.Lock()

    def append(self, record: dict[str, Any]) -> None:
        if not self.enabled:
            return
        try:
            if self._default_path:
                os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with self._lock, open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def read(self) -> list[dict[str, Any]]:
        """Skip damaged lines instead of losing the whole history."""
        rows = []
        try:
            with open(self.path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(row, dict):
                        rows.append(row)
        except OSError:
            pass
        return rows

    def purge_expired(self, now: float = 0) -> int:
        """Delete rows older than the retention period. Rows without a readable time are deleted too."""
        if self.retention_days <= 0:
            return 0
        cutoff = time.strftime(TIME_FORMAT, time.localtime((now or time.time()) - self.retention_days * 86400))
        with self._lock:
            rows = self.read()
            kept = [r for r in rows if str(r.get("t", "")) >= cutoff]
            if len(kept) == len(rows):
                return 0
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in kept)
            os.replace(tmp, self.path)
        return len(rows) - len(kept)

    def clear(self) -> None:
        with self._lock:
            for path in (self.path, self.path + ".tmp"):
                try:
                    os.remove(path)
                except FileNotFoundError:
                    pass
