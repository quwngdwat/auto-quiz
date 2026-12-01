"""Local counters only (no question content). Never uploaded; the user can delete them."""
import json
import os
import threading

from autoquiz.core.config import METRICS_FILE, data_path

FIELDS = ("ok", "fail", "timeout", "retry", "cache_hit", "seconds")


class Metrics:
    def __init__(self, path: str | None = None):
        self._default_path = path is None
        self.path = path if path is not None else data_path(METRICS_FILE)
        self._lock = threading.Lock()
        self.data: dict[str, dict[str, float]] = {}
        try:
            with open(self.path, encoding="utf-8") as f:
                loaded = json.load(f)
            self.data = {k: dict(v) for k, v in loaded.items()}
        except (OSError, ValueError, AttributeError, TypeError):
            pass

    def add(self, name: str, field: str, value: float = 1) -> None:
        with self._lock:
            row = self.data.setdefault(name, {})
            row[field] = row.get(field, 0) + value

    def save(self) -> None:
        with self._lock:
            try:
                if self._default_path:
                    os.makedirs(os.path.dirname(self.path), exist_ok=True)
                with open(self.path + ".tmp", "w", encoding="utf-8") as f:
                    json.dump(self.data, f)
                os.replace(self.path + ".tmp", self.path)
            except OSError:
                pass

    def clear(self) -> None:
        with self._lock:
            self.data = {}
            try:
                os.remove(self.path)
            except FileNotFoundError:
                pass

    def report(self, prices: dict[str, float] | None = None) -> str:
        """prices: user-supplied cost per request by model; free tiers default to 0."""
        prices = prices or {}
        out = [f"{'Model':<34}{'OK':>5}{'Fail':>5}{'T/O':>4}{'Retry':>6}{'Cache':>6}{'Avg s':>7}{'Cost':>8}"]
        with self._lock:
            for name, r in sorted(self.data.items()):
                ok, fail = r.get("ok", 0), r.get("fail", 0)
                avg = r.get("seconds", 0) / ok if ok else 0.0
                cost = prices.get(name, 0.0) * (ok + fail)
                out.append(
                    f"{name:<34}{ok:>5g}{fail:>5g}{r.get('timeout', 0):>4g}{r.get('retry', 0):>6g}"
                    f"{r.get('cache_hit', 0):>6g}{avg:>7.2f}{cost:>8.4f}"
                )
        return "\n".join(out) if len(out) > 1 else "No requests recorded yet."
