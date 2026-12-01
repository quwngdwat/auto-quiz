import json
import os
from typing import Any

from autoquiz.core.config import CONFIG_FILE, data_path


def load_cfg(path: str | None = None) -> dict[str, Any]:
    target = path if path is not None else data_path(CONFIG_FILE)
    try:
        with open(target, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_cfg(cfg: dict[str, Any], path: str | None = None) -> None:
    target = path if path is not None else data_path(CONFIG_FILE)
    if path is None:
        os.makedirs(os.path.dirname(target), exist_ok=True)
    # write to a temp file first so a crash never leaves a half-written config
    tmp = target + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    os.replace(tmp, target)
