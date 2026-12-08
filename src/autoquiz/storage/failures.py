import logging
from collections.abc import Callable

from autoquiz.core.logger import RedactingFilter, redact


class WriteFailures:
    """Keeps the last storage error, logs each distinct one once (with the original traceback) and tells a listener.
    A broken disk must never crash the app, but it must never be silent either."""

    def __init__(self, name: str):
        self.log = logging.getLogger(f"autoquiz.{name}")
        if not any(isinstance(f, RedactingFilter) for f in self.log.filters):
            self.log.addFilter(RedactingFilter())
        self.last_error = ""
        self.count = 0
        self.on_error: Callable[[str], None] | None = None

    def fail(self, what: str, exc: BaseException) -> str:
        self.count += 1
        msg = redact(f"{what}: {type(exc).__name__}: {getattr(exc, 'strerror', None) or exc}")
        if msg != self.last_error:
            self.last_error = msg
            self.log.warning("%s", msg, exc_info=exc)
            if self.on_error is not None:
                try:
                    self.on_error(msg)
                except Exception:  # a broken UI listener must not break storage
                    self.log.exception("storage error listener failed")
        return msg

    def ok(self) -> None:
        self.last_error = ""
