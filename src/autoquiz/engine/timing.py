"""Per-turn latency timeline (numbers only, never question or OCR content).

Uses `time.perf_counter()` relative to `t0` (hotkey press / solve start).
Thread-safe so concurrent provider worker threads can record `first_byte` and `first_delta`.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any


def _fmt_ms(ms: float) -> str:
    return f"{ms / 1000:.1f}s" if ms >= 1000 else f"{ms:.0f}ms"


@dataclass
class Timeline:
    t0: float = field(default_factory=time.perf_counter)
    marks: dict[str, float] = field(default_factory=dict)
    request_sent: dict[str, float] = field(default_factory=dict)
    first_byte: dict[str, float] = field(default_factory=dict)
    first_delta: dict[str, float] = field(default_factory=dict)
    model_ms: dict[str, float] = field(default_factory=dict)
    note: str = ""  # short non-sensitive label, e.g. "cache", "phash", "bank", "fast", "vision", "accurate"
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.marks.setdefault("hotkey", 0.0)

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.t0) * 1000.0

    def mark(self, name: str, *, overwrite: bool = False) -> float:
        val = self.elapsed_ms()
        with self._lock:
            if overwrite or name not in self.marks:
                self.marks[name] = val
            return self.marks[name]

    def mark_sent(self, model: str) -> None:
        val = self.elapsed_ms()
        with self._lock:
            self.request_sent.setdefault(model, val)

    def mark_first_byte(self, model: str, header_latency_ms: float | None = None) -> None:
        now = self.elapsed_ms()
        with self._lock:
            if model in self.first_byte:
                return
            if header_latency_ms is not None and model in self.request_sent:
                self.first_byte[model] = self.request_sent[model] + max(0.0, header_latency_ms)
            else:
                self.first_byte[model] = now

    def mark_first_delta(self, model: str) -> None:
        val = self.elapsed_ms()
        with self._lock:
            self.first_delta.setdefault(model, val)

    def mark_model_done(self, model: str, duration_ms: float) -> None:
        with self._lock:
            self.model_ms[model] = max(0.0, duration_ms)

    def ttfa_ms(self) -> float | None:
        with self._lock:
            return self.marks.get("first_answer_shown")

    def ttf_ms(self) -> float | None:
        with self._lock:
            return self.marks.get("final_shown")

    def to_dict(self) -> dict[str, Any]:
        """Serialisable summary containing strictly numeric timing fields (no prompt/OCR text)."""
        with self._lock:
            out: dict[str, Any] = {}
            if self.note:
                out["path"] = self.note
            for key, out_key in (
                ("capture_done", "capture_ms"),
                ("cache_checked", "cache_ms"),
                ("ocr_done", "ocr_ms"),
                ("first_answer_shown", "ttfa_ms"),
                ("final_shown", "ttf_ms"),
                ("publish_done", "publish_ms"),
            ):
                if key in self.marks:
                    out[out_key] = round(self.marks[key], 1)
            models: dict[str, dict[str, float]] = {}
            all_names = sorted(set(self.request_sent) | set(self.first_byte) | set(self.first_delta) | set(self.model_ms))
            for name in all_names:
                row: dict[str, float] = {}
                if name in self.request_sent:
                    row["sent_ms"] = round(self.request_sent[name], 1)
                if name in self.first_byte:
                    row["first_byte_ms"] = round(self.first_byte[name], 1)
                if name in self.first_delta:
                    row["first_delta_ms"] = round(self.first_delta[name], 1)
                if name in self.model_ms:
                    row["done_ms"] = round(self.model_ms[name], 1)
                if row:
                    models[name] = row
            if models:
                out["models"] = models
            return out

    def summary_line(self) -> str:
        """One compact log line, e.g.: `capture 120ms | ocr 95ms | gemini/flash 640ms first-token | TTFA 1.1s | TTF 3.4s`."""
        parts: list[str] = []
        with self._lock:
            if "capture_done" in self.marks:
                parts.append(f"capture {_fmt_ms(self.marks['capture_done'])}")
            if "ocr_done" in self.marks:
                base = self.marks.get("cache_checked", self.marks.get("capture_done", 0.0))
                ocr_dur = max(0.0, self.marks["ocr_done"] - base) if self.marks["ocr_done"] >= base else self.marks["ocr_done"]
                parts.append(f"ocr {_fmt_ms(ocr_dur)}")
            if self.note in ("cache", "phash", "bank"):
                parts.append(self.note)
            # Pick the earliest first-token / first-byte model event for the summary line.
            best: tuple[float, str, str] | None = None
            for name in self.request_sent:
                sent = self.request_sent[name]
                if name in self.first_delta:
                    dt = max(0.0, self.first_delta[name] - sent)
                    cand = (dt, name, "first-token")
                elif name in self.first_byte:
                    dt = max(0.0, self.first_byte[name] - sent)
                    cand = (dt, name, "first-byte")
                else:
                    continue
                if best is None or cand[0] < best[0]:
                    best = cand
            if best is not None:
                parts.append(f"{best[1]} {_fmt_ms(best[0])} {best[2]}")
            if "first_answer_shown" in self.marks:
                parts.append(f"TTFA {_fmt_ms(self.marks['first_answer_shown'])}")
            if "final_shown" in self.marks:
                parts.append(f"TTF {_fmt_ms(self.marks['final_shown'])}")
        return " | ".join(parts) if parts else "timing unavailable"
