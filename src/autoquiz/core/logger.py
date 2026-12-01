"""Redaction: nothing that looks like a credential may reach a log, a status line or a file."""
import re

_PATTERNS = re.compile(
    r"(?i)(bearer\s+)[A-Za-z0-9._\-]{8,}"
    r"|\b(?:gsk_|sk-or-|sk-)[A-Za-z0-9_\-]{8,}"
    r"|\bAIza[A-Za-z0-9_\-]{16,}"
    r"|([?&](?:key|api_key|token)=)[^&\s]+"
)


def redact(text, secrets=()):
    """Mask known secret values and common key shapes."""
    out = str(text)
    for secret in secrets:
        if secret and len(secret) >= 8:
            out = out.replace(secret, "[REDACTED]")
    return _PATTERNS.sub(lambda m: (m.group(1) or m.group(2) or "") + "[REDACTED]", out)
