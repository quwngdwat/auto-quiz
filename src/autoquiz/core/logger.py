"""Redaction: nothing that looks like a credential may reach a log, a status line or a file."""

import logging
import os
import re

_PATTERNS = re.compile(
    r"(?i)(bearer\s+)[A-Za-z0-9._\-]{8,}"
    r"|\b(?:gsk_|sk-or-|sk-)[A-Za-z0-9_\-]{8,}"
    r"|\bAIza[A-Za-z0-9_\-]{16,}"
    r"|([?&](?:key|api_key|token)=)[^&\s]+"
    r"|(://)[^/\s@]+(?=@)"  # user:password@host
)


def redact(text, secrets=()):
    """Mask known secret values and common key shapes, and the user's home folder (a private path)."""
    out = str(text)
    home = os.path.expanduser("~")
    if len(home) > 3:  # "~" itself or "/" would blank out ordinary text
        out = out.replace(home, "~").replace(home.replace("\\", "/"), "~")
    for secret in secrets:
        if secret and len(secret) >= 8:
            out = out.replace(secret, "[REDACTED]")
    return _PATTERNS.sub(lambda m: (m.group(1) or m.group(2) or m.group(3) or "") + "[REDACTED]", out)


class RedactingFilter(logging.Filter):
    """Redacts the message and the formatted traceback of a record, so an exception text cannot carry a key or a private path to a log."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg, record.args = redact(record.getMessage()), None
        if record.exc_info:
            record.exc_text = redact(logging.Formatter().formatException(record.exc_info))
        return True
