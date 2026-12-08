"""Last line of defence at every place a benchmark writes configuration to disk (checkpoint header, manifest).

The configuration is built without credentials (endpoints go through `sanitize_endpoint`, keys are never copied). This guard does not rely on
that: it refuses to write text that still holds a URL with `user[:password]@` or a known secret value, and it names the artifact, never the
value. It is a net, not a filter: it cannot recognise a secret it was not told about and that has no URL-credential shape."""

import re

URL_CREDENTIALS = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*://[^/\s\"'@\\]+@")
MIN_SECRET_LEN = 8  # the same floor `redact` uses: a shorter value would match ordinary text


class SecretInArtifact(ValueError):
    """A write was refused because its text holds a credential. The message never contains the credential."""


def assert_no_credentials(text: str, where: str, secrets: tuple[str, ...] = ()) -> None:
    if URL_CREDENTIALS.search(text) or any(len(s) >= MIN_SECRET_LEN and s in text for s in secrets if s):
        raise SecretInArtifact(f"refusing to write the {where}: it holds a credential (URL user[:password]@ or an API key). Nothing was written.")
