"""Local counters only (no question content). Never uploaded; the user can delete them.

File format (schema 2): {"schema_version": 2, "models": {"provider/model": {"ok": 3, "seconds": 4.2, ...}}}. The first version of the app wrote the
inner dict only ("schema 1"); `migrate_metrics` reads it. Reading never changes the file. What happens to a file that is not a clean schema 1 or 2:

    missing            normal on a first run: start empty
    unreadable         (permission, I/O) start empty IN MEMORY and refuse to save: the file may be fine and is not overwritten
    corrupt / invalid  (not JSON, truncated, not an object, entries of the wrong type) the usable entries are kept, a copy of the file is
                       quarantined as `<name>.corrupt-<time>` and saving stays off until that copy exists; without it nothing is overwritten
    newer schema       written by a newer app: read-only, never overwritten
`recover()` merges what can be salvaged from a quarantined file. Nothing is deleted without being asked and nothing is invented."""

import json
import os
import threading
from dataclasses import dataclass
from typing import Any

from autoquiz.core.atomic import atomic_write_text, quarantine_copy
from autoquiz.core.config import METRICS_FILE, data_path
from autoquiz.storage.failures import WriteFailures

FIELDS = ("ok", "fail", "timeout", "retry", "cache_hit", "seconds")
SCHEMA_VERSION = 2


@dataclass(frozen=True)
class Migration:
    data: dict[str, dict[str, float]]
    from_version: int | None  # None: could not tell
    dropped: tuple[str, ...] = ()  # what was not usable, by name: reported, never silently lost
    problem: str = ""  # "" = a clean file; otherwise why the file as a whole is not clean


def _number(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


def migrate_metrics(raw: Any) -> Migration:
    """Pure: whatever json.load returned -> the usable counters plus what was dropped. A file written by a newer schema is not interpreted."""
    if not isinstance(raw, dict):
        return Migration({}, None, (), f"the file holds {type(raw).__name__}, not an object")
    if "schema_version" in raw:
        version = raw["schema_version"]
        if not isinstance(version, int) or isinstance(version, bool):
            return Migration({}, None, (), f"schema_version {version!r} is not a number")
        if version > SCHEMA_VERSION:
            return Migration({}, version, (), f"written by a newer version of the app (schema {version}, this one reads up to {SCHEMA_VERSION})")
        models, v = raw.get("models"), version
        if not isinstance(models, dict):
            return Migration({}, v, (), "schema 2 file without a 'models' object")
    else:
        models, v = raw, 1  # schema 1: the models were the whole file
    data: dict[str, dict[str, float]] = {}
    dropped: list[str] = []
    for name, row in models.items():
        if isinstance(row, dict) and all(isinstance(k, str) and _number(x) for k, x in row.items()):
            data[str(name)] = {k: x for k, x in row.items()}
        else:
            dropped.append(str(name))
    return Migration(
        data, v, tuple(dropped), f"{len(dropped)} entr{'y' if len(dropped) == 1 else 'ies'} with invalid values were not usable" if dropped else ""
    )


@dataclass(frozen=True)
class Recovery:
    ok: bool
    recovered: int
    message: str


class Metrics:
    def __init__(self, path: str | None = None):
        self._default_path = path is None
        self.path = path if path is not None else data_path(METRICS_FILE)
        self._lock = threading.Lock()
        self.failures = WriteFailures("metrics")
        self.data: dict[str, dict[str, float]] = {}
        self.state = "missing"  # missing | ok | unreadable | corrupt | newer_schema
        self.can_save = True
        self.quarantined: str = ""  # path of the copy made of a damaged file
        self._already_loaded: set[str] = set()  # entries taken from that file at load time: recovering the same file must not count them twice
        self._load()

    # ---- loading ----
    def _load(self) -> None:
        name = os.path.basename(self.path)
        try:
            with open(self.path, encoding="utf-8") as f:
                text = f.read()
        except FileNotFoundError:
            return  # the only case that starts empty without a word: there is nothing to lose
        except OSError as e:
            self.state, self.can_save = "unreadable", False
            self.failures.fail(f"cannot read statistics ({name}); it is left as it is and not overwritten", e)
            return
        try:
            raw = json.loads(text)
        except ValueError as e:
            self.state = "corrupt"
            self._quarantine(name, f"statistics file is not valid JSON ({e})")
            return
        m = migrate_metrics(raw)
        self.data = m.data
        self._already_loaded = set(m.data)
        if m.problem and m.from_version is not None and m.from_version > SCHEMA_VERSION:
            self.state, self.can_save = "newer_schema", False
            self.failures.fail(f"statistics file {name}: {m.problem}; it is read-only here", ValueError(m.problem))
        elif m.problem:
            self.state = "corrupt"
            self._quarantine(name, f"statistics file {name}: {m.problem}")
        else:
            self.state = "ok"

    def _quarantine(self, name: str, why: str) -> None:
        try:
            self.quarantined = str(quarantine_copy(self.path))
        except OSError as e:
            self.can_save = False  # without a copy, saving would destroy the only evidence
            self.failures.fail(f"{why}; a backup copy could not be made, so the file is not overwritten", e)
            return
        self.failures.fail(f"{why}; a copy was kept as {os.path.basename(self.quarantined)}", ValueError(why))

    # ---- use ----
    def add(self, name: str, field: str, value: float = 1) -> None:
        with self._lock:
            row = self.data.setdefault(name, {})
            row[field] = row.get(field, 0) + value

    def save(self) -> bool:
        """True when the file on disk now holds the counters. False (reported through `failures`) otherwise; the old file is then untouched."""
        with self._lock:
            if not self.can_save:
                self.failures.fail(
                    f"statistics are not saved ({os.path.basename(self.path)}): the existing file could not be used safely", RuntimeError(self.state)
                )
                return False
            try:
                if self._default_path:
                    os.makedirs(os.path.dirname(self.path), exist_ok=True)
                atomic_write_text(self.path, json.dumps({"schema_version": SCHEMA_VERSION, "models": self.data}))
            except OSError as e:
                self.failures.fail(f"cannot save statistics ({os.path.basename(self.path)})", e)
                return False
            self.state = "ok"
        self.failures.ok()
        return True

    def clear(self) -> bool:
        """Forget the counters and delete the file. True when no file is left; False (reported) when it could not be removed."""
        with self._lock:
            self.data = {}
            try:
                os.remove(self.path)
            except FileNotFoundError:
                pass
            except OSError as e:
                self.failures.fail(f"cannot delete statistics ({os.path.basename(self.path)})", e)
                return False
            self.state, self.can_save = "missing", True  # the user asked for this file to go: a fresh start is what they want
        return True

    def recover(self, path: str) -> Recovery:
        """Merge the usable counters of a quarantined (or any) statistics file into the current ones and save. Adds to existing counters."""
        try:
            with open(path, encoding="utf-8") as f:
                raw = json.loads(f.read())
        except (OSError, ValueError) as e:
            return Recovery(False, 0, f"{os.path.basename(path)} cannot be read: {type(e).__name__}: {e}")
        m = migrate_metrics(raw)
        skip = self._already_loaded if os.path.abspath(path) == os.path.abspath(self.quarantined or os.devnull) else set()
        usable = {n: row for n, row in m.data.items() if n not in skip}
        if not usable:
            return Recovery(False, 0, f"nothing new and usable in {os.path.basename(path)}" + (f" ({m.problem})" if m.problem else ""))
        with self._lock:
            for name, row in usable.items():
                mine = self.data.setdefault(name, {})
                for k, x in row.items():
                    mine[k] = mine.get(k, 0) + x
        if not self.save():
            return Recovery(False, len(usable), "the counters were recovered in memory but could not be saved: " + self.failures.last_error)
        return Recovery(
            True,
            len(usable),
            f"recovered {len(usable)} model(s)"
            + (f"; {len(m.dropped)} unusable entr{'y' if len(m.dropped) == 1 else 'ies'} left out" if m.dropped else ""),
        )

    def report(self, prices: dict[str, float] | None = None) -> str:
        """prices: user-supplied cost per request by model; free tiers default to 0."""
        prices = prices or {}
        out = [f"{'Model':<34}{'OK':>5}{'Fail':>5}{'T/O':>4}{'Retry':>6}{'Cache':>6}{'Avg s':>7}{'Cost':>8}"]
        tot_ok = tot_fail = tot_cache = 0.0
        tot_secs = 0.0
        with self._lock:
            for name, r in sorted(self.data.items()):
                ok, fail, cache = r.get("ok", 0), r.get("fail", 0), r.get("cache_hit", 0)
                secs = r.get("seconds", 0)
                avg = secs / ok if ok else 0.0
                cost = prices.get(name, 0.0) * (ok + fail)
                tot_ok += ok
                tot_fail += fail
                tot_cache += cache
                tot_secs += secs
                out.append(f"{name:<34}{ok:>5g}{fail:>5g}{r.get('timeout', 0):>4g}{r.get('retry', 0):>6g}{cache:>6g}{avg:>7.2f}{cost:>8.4f}")
        if len(out) <= 1:
            return "No requests recorded yet."
        reqs = tot_ok + tot_fail
        hit_rate = (100 * tot_cache / (reqs + tot_cache)) if (reqs + tot_cache) else 0.0
        avg_lat = (tot_secs / tot_ok) if tot_ok else 0.0
        out.append(f"Summary: {tot_ok:g} OK, {tot_fail:g} fail, avg {avg_lat:.2f}s, cache hit rate {hit_rate:.0f}%")
        return "\n".join(out)
