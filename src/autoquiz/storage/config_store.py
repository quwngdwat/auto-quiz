import json
import os
from typing import Any

from autoquiz.core.config import CONFIG_FILE


def load_cfg(path: str = CONFIG_FILE) -> dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_cfg(cfg: dict[str, Any], path: str = CONFIG_FILE) -> None:
    # write to a temp file first so a crash never leaves a half-written config
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    os.replace(tmp, path)
