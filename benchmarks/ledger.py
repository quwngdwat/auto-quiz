"""Ledger of every provider call a benchmark makes, written as it happens.

It sits at the executor, below the response cache, so it sees each real HTTP request exactly once and nothing else: a cache hit never
reaches it. It records calls that failed (rate limit, timeout, retries used up, cancelled) and calls made during preparation, the validation
pass and a question that the run was interrupted on, none of which end up in the predictions. One JSON line per call, appended and flushed
at once, so a crash or a resume keeps what was already spent. Nothing here is invented: a field the provider did not send stays None."""

import json
import threading
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from autoquiz.core.exceptions import Cancelled, RateLimited
from autoquiz.core.logger import redact
from autoquiz.providers.base import TRANSIENT, GenerateResult

LEDGER_NAME = "provider_attempt_ledger.jsonl"
LEDGER_VERSION = 1
FINAL_STATES = ("succeeded", "rate_limited", "timeout", "cancelled", "failed")
PHASES = ("prepare", "validation", "test", "image", "")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def classify(exc: BaseException | None, attempts: list[dict[str, Any]]) -> tuple[str, bool]:
    """-> (final_state, retries_exhausted). Exhausted: every allowed retry was used and the last answer was still a transient failure."""
    if exc is None:
        return "succeeded", False
    if isinstance(exc, Cancelled | KeyboardInterrupt):
        return "cancelled", False
    last = attempts[-1] if attempts else {}
    if last.get("error") == "read_timeout":
        return "timeout", False
    exhausted = len(attempts) > 1 and not last.get("retry_reason") and (last.get("status") is None or last["status"] in TRANSIENT)
    return ("rate_limited" if isinstance(exc, RateLimited) else "failed"), exhausted


class AttemptLedger:
    def __init__(self, path: Path | None = None, experiment_id: str = "", resume: bool = False, secrets: tuple[str, ...] = ()) -> None:
        self.path = path
        self.experiment_id = experiment_id
        self.secrets = secrets
        self.entries: list[dict[str, Any]] = []
        self.write_error = ""
        self.session = 1
        self._lock = threading.Lock()
        self._context = ("", "", "")
        if path is not None:
            if resume and path.is_file():
                self._load(path)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                self._append({"_ledger": {"version": LEDGER_VERSION, "experiment_id": experiment_id, "created_utc": utc_now()}}, truncate=True)

    def _load(self, path: Path) -> None:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                d = json.loads(line)
            except ValueError:
                continue  # a line cut off by a crash; everything before it is kept
            if not isinstance(d, dict):
                continue
            if "_ledger" in d:
                self.experiment_id = self.experiment_id or str(d["_ledger"].get("experiment_id", ""))
            elif "seq" in d:
                self.entries.append(d)
        self.session = max((e.get("session", 1) for e in self.entries), default=0) + 1
        data = path.read_bytes()
        if data and not data.endswith(b"\n"):  # the process died mid-line: end it, or the next record would join it and be lost
            try:
                with open(path, "ab") as f:
                    f.write(b"\n")
            except OSError as e:
                self.write_error = f"{type(e).__name__}: {e}"

    def _append(self, obj: dict[str, Any], truncate: bool = False) -> None:
        if self.path is None:
            return
        try:
            with open(self.path, "w" if truncate else "a", encoding="utf-8") as f:
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")
                f.flush()
        except OSError as e:  # never lose a result that was already paid for because the log could not be written; the runner reports it
            self.write_error = f"{type(e).__name__}: {e}"

    def set_context(self, strategy: str, phase: str, question_id: str = "") -> None:
        """Called by the run loop between questions; the calls of one question run together, so one context covers them."""
        self._context = (strategy, phase, question_id)

    def record(
        self, provider: str, model: str, started_utc: str, result: GenerateResult | None = None, exc: BaseException | None = None
    ) -> dict[str, Any]:
        source = result if result is not None else exc
        attempts = [asdict(a) if hasattr(a, "__dataclass_fields__") else dict(a) for a in getattr(source, "attempts", ())]
        state, exhausted = classify(exc, attempts)
        error = "" if exc is None else redact((str(exc) or type(exc).__name__)[:300], self.secrets)
        strategy, phase, question_id = self._context
        with self._lock:
            entry = {
                "seq": max((e["seq"] for e in self.entries), default=0) + 1,  # not len(): a damaged line that was skipped must not free its number
                "session": self.session,
                "strategy": strategy,
                "phase": phase,
                "question_id": question_id,
                "provider": provider,
                "model": model,
                "started_utc": attempts[0]["started_utc"] if attempts else started_utc,
                "ended_utc": utc_now(),
                "final_state": state,
                "retries_exhausted": exhausted,
                "exception": "" if exc is None else type(exc).__name__,
                "error": error,
                "http_status": attempts[-1]["status"] if attempts else None,
                "wait_s": getattr(exc, "wait", None),
                "local_correlation_id": getattr(source, "local_correlation_id", None),
                "request_id": getattr(result, "request_id", None),
                "request_id_source": getattr(result, "request_id_source", None),
                "response_id": getattr(result, "response_id", None),
                "input_tokens": getattr(result, "input_tokens", None),
                "output_tokens": getattr(result, "output_tokens", None),
                "provider_cost_usd": getattr(result, "provider_cost_usd", None),
                "attempts": attempts,
            }
            self.entries.append(entry)
            self._append(entry)
        return entry


def ledgered(executor: Callable[..., GenerateResult], ledger: AttemptLedger) -> Callable[..., GenerateResult]:
    """Wrap the executor that really sends requests. Put it BELOW the response cache so a cache hit is not counted as a request."""

    def _exec(provider: str, model: str, messages: list[dict[str, Any]], raw: bool, min_timeout: float) -> GenerateResult:
        started = utc_now()
        try:
            res = executor(provider, model, messages, raw, min_timeout)
        except BaseException as e:
            ledger.record(provider, model, started, exc=e)
            raise
        ledger.record(provider, model, started, result=res)
        return res

    return _exec
