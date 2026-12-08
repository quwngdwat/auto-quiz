import json
import os
import threading
import time
from typing import Any

from autoquiz.core.atomic import atomic_write_text
from autoquiz.core.config import HISTORY_FILE, data_path
from autoquiz.storage.failures import WriteFailures

TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
HISTORY_SCHEMA = 1  # rows without a "schema" key are schema 1 (every row written so far); the stamp starts with the first change of the row format


def migrate_row(row: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Pure: -> (row, status). "legacy": no schema stamp, read as schema 1 and returned as it is (no field is added or guessed).
    "current": schema 1. "newer": written by a newer app, returned untouched and never rewritten by this one."""
    version = row.get("schema")
    if version is None:
        return dict(row), "legacy"
    if isinstance(version, int) and not isinstance(version, bool) and version <= HISTORY_SCHEMA:
        return dict(row), "current"
    return dict(row), "newer"


class HistoryStore:
    def __init__(self, path: str | None = None, enabled: bool = True, retention_days: int = 0):
        self._default_path = path is None
        self.path = path if path is not None else data_path(HISTORY_FILE)
        self.enabled = enabled
        self.retention_days = retention_days  # 0 = keep until deleted
        self._lock = threading.Lock()
        self.failures = WriteFailures("history")
        self.damaged_lines = 0  # lines the last read() could not use; they stay in the file

    def append(self, record: dict[str, Any]) -> bool:
        """True when the row is on disk. A failure is logged and reported through `failures`, never raised."""
        if not self.enabled:
            return False
        try:
            line = json.dumps(record, ensure_ascii=False) + "\n"
        except (TypeError, ValueError) as e:
            self.failures.fail("history row is not serialisable", e)
            return False
        try:
            if self._default_path:
                os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with self._lock:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(("\n" if self._ends_mid_line() else "") + line)  # a crash may have cut the last line: never glue a new row to it
        except OSError as e:
            self.failures.fail(f"cannot write history ({os.path.basename(self.path)})", e)
            return False
        self.failures.ok()
        return True

    def _ends_mid_line(self) -> bool:
        try:
            with open(self.path, "rb") as f:
                if not f.seek(0, os.SEEK_END):
                    return False
                f.seek(-1, os.SEEK_END)
                return f.read(1) != b"\n"
        except OSError:
            return False  # missing file, or unreadable: the write that follows reports its own error

    def _scan(self) -> tuple[list[dict[str, Any]], list[str]]:
        """-> (usable rows, damaged lines as they are on disk). A missing file is empty; other read errors are reported."""
        rows: list[dict[str, Any]] = []
        damaged: list[str] = []
        try:
            with open(self.path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except ValueError:
                        row = None
                    if isinstance(row, dict):
                        rows.append(row)
                    else:
                        damaged.append(line.rstrip("\n"))
        except FileNotFoundError:
            pass
        except OSError as e:
            self.failures.fail(f"cannot read history ({os.path.basename(self.path)})", e)
            return [], []
        return rows, damaged

    def read(self) -> list[dict[str, Any]]:
        """Every usable row. A damaged line (cut off by a crash, edited by hand) is skipped, counted in `damaged_lines`, logged, and stays in the
        file: reading never changes it. A missing file is empty; other read errors are reported through `failures`."""
        rows, damaged = self._scan()
        if len(damaged) != self.damaged_lines:
            self.failures.log.warning("%d damaged line(s) skipped in %s; the file is unchanged", len(damaged), os.path.basename(self.path))
        self.damaged_lines = len(damaged)
        return rows

    def purge_expired(self, now: float = 0) -> int:
        """Delete rows older than the retention period. Rows without a readable time are deleted too. A damaged line is never deleted: it is
        copied to `<file>.corrupt` first, and if that fails nothing is purged."""
        if self.retention_days <= 0:
            return 0
        cutoff = time.strftime(TIME_FORMAT, time.localtime((now or time.time()) - self.retention_days * 86400))
        with self._lock:
            rows, damaged = self._scan()
            kept = [r for r in rows if str(r.get("t", "")) >= cutoff]
            if len(kept) == len(rows):
                return 0
            try:
                if damaged:
                    with open(self.path + ".corrupt", "a", encoding="utf-8") as q:
                        q.write("\n".join(damaged) + "\n")
                atomic_write_text(self.path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept))
            except OSError as e:
                self.failures.fail(f"cannot purge old history ({os.path.basename(self.path)})", e)
                return 0
        return len(rows) - len(kept)

    def clear(self) -> bool:
        """Delete the history file and the quarantine file of damaged lines. True when none is left; False (reported) when one is still there."""
        with self._lock:
            ok = True
            for path in (self.path, self.path + ".tmp", self.path + ".corrupt"):
                try:
                    os.remove(path)
                except FileNotFoundError:
                    pass
                except OSError as e:
                    self.failures.fail(f"cannot delete history ({os.path.basename(path)})", e)
                    ok = False
            return ok
