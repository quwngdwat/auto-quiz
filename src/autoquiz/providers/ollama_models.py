import requests

from autoquiz.core.config import (
    OLLAMA_GOOD_READERS,
    OLLAMA_TEXT_ONLY,
    OLLAMA_VISION_HINTS,
    OLLAMA_WEAK_READERS,
    ollama_base,
)


def ollama_kind(model):
    low = model.lower()
    if any(h in low for h in OLLAMA_TEXT_ONLY):
        return "text"
    return "vision" if any(h in low for h in OLLAMA_VISION_HINTS) else "text"


def ollama_rank(model):
    """Smaller is a better reader."""
    low = model.lower()
    for i, hint in enumerate(OLLAMA_GOOD_READERS):
        if hint in low:
            return i
    return len(OLLAMA_GOOD_READERS) + any(h in low for h in OLLAMA_WEAK_READERS)


def is_cloud_model(name):
    """Ollama can proxy hosted models (tag ending in "cloud"); those are not local."""
    return name.lower().endswith(("-cloud", ":cloud"))


def ollama_models():
    """Installed local models. Ollama answers /api/tags; llama.cpp (llama-server) and vLLM answer /v1/models, so
    pointing OLLAMA_HOST at them (http://127.0.0.1:8080, http://127.0.0.1:8000) works for chat and discovery."""
    base = ollama_base()
    try:
        tags = requests.get(base + "/api/tags", timeout=1.0).json().get("models")
        if tags is not None:
            return [m["name"] for m in tags if not is_cloud_model(m["name"])]
    except Exception:
        pass
    try:
        r = requests.get(base + "/v1/models", timeout=1.0)
        return [m["id"] for m in r.json().get("data", []) if m.get("id") and not is_cloud_model(m["id"])]
    except Exception:
        return []
