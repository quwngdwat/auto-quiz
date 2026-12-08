"""Write a file so that a crash or an error never leaves it half written: temp file in the SAME directory, flush, fsync, atomic replace.
If anything fails the old file is untouched and the temp file is removed."""

import contextlib
import os
import tempfile
from pathlib import Path


def atomic_write_text(path: str | Path, text: str, encoding: str = "utf-8") -> None:
    target = Path(path)
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")  # same directory: os.replace stays on one volume
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)  # atomic on POSIX and on Windows (which raises PermissionError if the target is open elsewhere)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    if os.name == "posix":  # make the rename itself durable; Windows cannot open a directory
        with contextlib.suppress(OSError):
            dfd = os.open(target.parent, os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)


def quarantine_copy(path: str | Path) -> Path:
    """Copy a file we cannot use to `<name>.corrupt-<time>` next to it, WITHOUT touching the original. Raises OSError if the copy fails,
    and the caller must then leave the original alone. Never overwrites an earlier quarantine copy."""
    import shutil
    import time

    src = Path(path)
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    n = 0
    while True:
        dest = src.with_name(f"{src.name}.corrupt-{stamp}" + (f"-{n}" if n else ""))
        if not dest.exists():
            break
        n += 1
    shutil.copy2(src, dest)
    return dest


def append_line(path: str | Path, line: str, encoding: str = "utf-8") -> None:
    """Append one line to a JSONL file and flush it to disk. If a crash left the file ending mid-line, the line is first ended, so the new record
    does not join the damaged one. Raises OSError; nothing is reported as written that was not."""
    target = Path(path)
    prefix = ""
    try:
        with open(target, "rb") as f:
            if f.seek(0, os.SEEK_END):
                f.seek(-1, os.SEEK_END)
                prefix = "" if f.read(1) == b"\n" else "\n"
    except FileNotFoundError:
        pass
    with open(target, "a", encoding=encoding, newline="") as f:
        f.write(prefix + line.rstrip("\n") + "\n")
        f.flush()
        os.fsync(f.fileno())
