import os

CONFIG_FILE = "quiz_config.json"

HISTORY_FILE = "quiz_history.jsonl"

METRICS_FILE = "quiz_metrics.json"


def data_dir() -> str:
    """Persistent per-user directory for config, history, and metrics."""
    base = os.environ.get("APPDATA") or os.path.expanduser("~")
    return os.path.join(base, "AutoSolve")


def data_path(filename: str) -> str:
    return os.path.join(data_dir(), filename)

EARLY_STOP_AGREE = 3

HARD_DEADLINE = 15

ACCURATE_DEADLINE = 20  # the question is read twice before text models start

STRICT_DEADLINE = 35

HOTKEYS = [
    "`", "f1", "f2", "f4", "f8", "f9", "f10",
    "alt+q", "alt+s", "ctrl+space", "insert",
]

PROVIDERS = {
    "groq": {
        "label": "Groq",
        "url": "https://api.groq.com/openai/v1/chat/completions",
        "cfg": "api_key",
        "env": "GROQ_API_KEY",
        "hint": "console.groq.com/keys",
    },
    "gemini": {
        "label": "Gemini",
        "url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "cfg": "gemini_key",
        "env": "GEMINI_API_KEY",
        "hint": "aistudio.google.com/apikey",
    },
    "openrouter": {
        "label": "OpenRouter",
        "url": "https://openrouter.ai/api/v1/chat/completions",
        "cfg": "openrouter_key",
        "env": "OPENROUTER_API_KEY",
        "hint": "openrouter.ai/keys",
    },
    "ollama": {
        "label": "Ollama (Local AI)",
        "url": "http://127.0.0.1:11434/v1/chat/completions",
        "cfg": "",
        "env": "",
        "hint": "Runs on your machine, no key needed",
    },
    "cohere": {
        "label": "Cohere",
        "url": "https://api.cohere.com/v2/chat",
        "cfg": "cohere_key",
        "env": "COHERE_API_KEY",
        "hint": "dashboard.cohere.com/api-keys",
    },
}

MODELS = {
    "Auto (race all)": None,
    "Gemini 3.5 Flash-Lite (Vision)": ("gemini", "gemini-3.5-flash-lite", "vision"),
    "Gemini 3.1 Flash-Lite (Vision)": ("gemini", "gemini-3.1-flash-lite", "vision"),
    "Qwen 3.8 27B (Vision)": ("groq", "qwen/qwen3.8-27b", "vision"),
    "GPT OSS 20B (Fast)": ("groq", "openai/gpt-oss-20b", "text"),
    "GPT OSS 120B": ("groq", "openai/gpt-oss-120b", "text"),
    "OpenRouter Free Router (Vision)": ("openrouter", "openrouter/free", "vision"),
    "Gemma 3 27B :free (Vision)": ("openrouter", "google/gemma-3-27b-it:free", "vision"),
    "Cohere Command R+ (Strong Text)": ("cohere", "command-r-plus-08-2024", "text"),
    "Cohere Command R (Nhanh)": ("cohere", "command-r-08-2024", "text"),
    "Ollama (Local AI)": ("ollama", "", "vision"),
}

ALL_TARGETS = [v for v in MODELS.values() if v and v[0] != "ollama"]

MODES = ["Fastest (less accurate)", "Accurate (vote)", "Max accuracy (slow)"]

CAPTURE_MODES = ["Full screen", "Custom region"]

QWEN_EFFORT = "medium"

OLLAMA_BASE = "http://127.0.0.1:11434"

OLLAMA_VISION_HINTS = (
    "llava", "vision", "gemma3", "qwen2.5vl", "qwen2-vl", "qwen3-vl", "minicpm-v",
    "moondream", "bakllava", "llama4", "mistral-small3",
)

# local models that read screen text well (best first), and models that often misread it
OLLAMA_GOOD_READERS = ("qwen3-vl", "qwen2.5vl", "qwen2-vl", "gemma3", "llama4", "mistral-small3", "minicpm-v")

OLLAMA_WEAK_READERS = ("llava", "bakllava", "moondream")

OLLAMA_TEXT_ONLY = ("gemma3:1b", "gemma3:270m", "gemma3n")  # match a vision hint but cannot see images

WEIGHTS = {
    "groq/openai/gpt-oss-120b": 1.6,
    "gemini/gemini-3.5-flash-lite": 1.4,
    "gemini/gemini-3.1-flash-lite": 1.3,
    "groq/openai/gpt-oss-120b#verify": 1.5,
    "cohere/command-r-plus-08-2024": 0.45,
    "cohere/command-r-08-2024": 0.3,
    "groq/qwen/qwen3.8-27b": 0.7,
}

WEIGHTS_LOCAL: dict[str, float] = {}

WEAK_PROVIDERS = {"cohere"}

STRONG = "groq/openai/gpt-oss-120b"

BACKUP = {
    "openrouter/openrouter/free",
    "openrouter/google/gemma-3-27b-it:free",
}

LETTER_TO_NUM = {"A": "1", "B": "2", "C": "3", "D": "4", "E": "5", "F": "6"}

MAX_IMAGE_CHARS = 3_800_000  # base64 length of one image, small enough for every provider

CLOUD_PROVIDERS = ("groq", "gemini", "openrouter", "cohere")
DEFAULT_HOTKEY = "f9"
