import ipaddress
import os
import urllib.parse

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

FAST_DEADLINE = 5.0

FAST_TIMEOUT = 5.0

HARD_DEADLINE = 15

ACCURATE_DEADLINE = 20  # the question is read twice before text models start

STRICT_DEADLINE = 35

FAST_MAX_DIM = 720

FAST_JPEG_QUALITY = 78

JPEG_BUDGET_BYTES = 40_000  # target size of one Fast-mode image on the wire

OCR_BUDGET = 0.45  # seconds the local OCR triage may run (calibrated from Windows LAT-0 baseline: 252-295 ms)
OCR_HEAD_START = 0.08  # seconds to wait for OCR before starting vision in parallel (0 = race immediately)
PHASH_TTL = 3600.0  # seconds a perceptual-cache answer may be reused (exact-screenshot cache has its own 10 min TTL)

FAST_PATH_TIMEOUT = 0.7  # seconds the text-only fast path gets before vision models join the race

FAST_TEXT_TARGETS = [("groq", "openai/gpt-oss-20b", "text"), ("groq", "openai/gpt-oss-120b", "text")]

CAPTURE_SETTLE_DELAY = 0.06

HOTKEYS = [
    "`",
    "f1",
    "f2",
    "f4",
    "f8",
    "f9",
    "f10",
    "alt+q",
    "alt+s",
    "ctrl+space",
    "insert",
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
    "llava",
    "vision",
    "gemma3",
    "qwen2.5vl",
    "qwen2-vl",
    "qwen3-vl",
    "minicpm-v",
    "moondream",
    "bakllava",
    "llama4",
    "mistral-small3",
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


def fast_timeout() -> float:
    """Bounded per-request HTTP timeout (default 5.0s) for Fastest mode."""
    raw = os.environ.get("AUTOQUIZ_FAST_TIMEOUT", "")
    if not raw.strip():
        return FAST_TIMEOUT
    try:
        return max(1.0, min(30.0, float(raw)))
    except ValueError:
        return FAST_TIMEOUT


def ocr_budget() -> float:
    """OCR triage budget in seconds (default 0.08); AUTOQUIZ_OCR_BUDGET tunes it for slower machines."""
    try:
        return max(0.02, min(2.0, float(os.environ.get("AUTOQUIZ_OCR_BUDGET", ""))))
    except ValueError:
        return OCR_BUDGET


def phash_ttl() -> float:
    """Perceptual-cache lifetime in seconds (default 3600); AUTOQUIZ_PHASH_TTL overrides it, clamped to 10 s .. 24 h."""
    try:
        return max(10.0, min(86400.0, float(os.environ.get("AUTOQUIZ_PHASH_TTL", ""))))
    except ValueError:
        return PHASH_TTL


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return default


def async_publish() -> bool:
    """Move slow post-answer work (history append, metrics.save, pHash proof) off the UI critical path (default True)."""
    return _env_bool("AUTOQUIZ_ASYNC_PUBLISH", True)


def poll_interval_ms(active: bool) -> int:
    """Tk queue polling interval in ms: responsive (default 30 ms) while solving, >= 100 ms when idle."""
    if not active:
        return 100
    raw = os.environ.get("AUTOQUIZ_POLL_MS", "").strip()
    if not raw:
        return 30
    try:
        return max(15, min(100, int(raw)))
    except ValueError:
        return 30


def capture_exclude_self() -> bool:
    """Try Win32 WDA_EXCLUDEFROMCAPTURE to skip hiding the window during capture (default False; opt-in for Windows testing)."""
    return _env_bool("AUTOQUIZ_CAPTURE_EXCLUDE_SELF", False)


def fast_path_timeout() -> float:
    """Fast-path hedge timeout in seconds (default 0.7); AUTOQUIZ_FAST_PATH_TIMEOUT overrides it."""
    raw = os.environ.get("AUTOQUIZ_FAST_PATH_TIMEOUT", "").strip()
    if not raw:
        return FAST_PATH_TIMEOUT
    try:
        return max(0.1, min(10.0, float(raw)))
    except ValueError:
        return FAST_PATH_TIMEOUT


def ocr_head_start() -> float:
    """Seconds hybrid race waits for OCR before launching vision in parallel (default 0.08 s)."""
    raw = os.environ.get("AUTOQUIZ_OCR_HEAD_START", "").strip()
    if not raw:
        return OCR_HEAD_START
    try:
        return max(0.0, min(2.0, float(raw)))
    except ValueError:
        return OCR_HEAD_START


def stream_early_stop() -> bool:
    """Stop streaming SSE on fast path as soon as the closing quote of \"answer\" arrives (default True)."""
    return _env_bool("AUTOQUIZ_STREAM_EARLY_STOP", True)


def fast_effort() -> str | None:
    """Reasoning effort override for fast/hybrid path (default 'low'; 'none'/'default'/'' leaves model default)."""
    raw = os.environ.get("AUTOQUIZ_FAST_EFFORT", "low").strip().lower()
    if raw in ("", "default"):
        return None
    if raw in ("minimal", "low", "medium", "high", "none"):
        return raw
    return "low"


def prelim_enabled() -> bool:
    """Show a fast OCR -> text preliminary answer in Accurate mode while voting runs (default True)."""
    return _env_bool("AUTOQUIZ_PRELIM_ENABLED", True)


def prelim_early_stop() -> bool:
    """Allow early stop when preliminary voter + 1 vision model agree (default False until validated live)."""
    return _env_bool("AUTOQUIZ_PRELIM_EARLY_STOP", False)


def fast_exclude_qwen() -> bool:
    """Exclude qwen/qwen3.8-27b (medium effort, 6000 tokens, 30s timeout) from fast/hybrid vision race (default True)."""
    return _env_bool("AUTOQUIZ_FAST_EXCLUDE_QWEN", True)


def domain_effort() -> bool:
    """Adjust reasoning effort on fast/prelim paths by question domain (default True)."""
    return _env_bool("AUTOQUIZ_DOMAIN_EFFORT", True)


def normalize_ollama_base(host: str | None) -> str:
    """Normalize an OLLAMA_HOST value (with or without scheme/trailing slash) to an http(s) base URL."""
    raw = (host or "").strip()
    if not raw:
        return OLLAMA_BASE
    if "://" not in raw:
        raw = "http://" + raw
    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return OLLAMA_BASE
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path.rstrip("/"), "", ""))


def classify_endpoint(url: str | None) -> str:
    """Where does this http(s) URL point? -> "loopback", "private", "public", "hostname" or "invalid".
    Only the literal name `localhost` and loopback IPs (127.0.0.0/8, ::1, ::ffff:127.x) are "loopback". A DNS name
    is never resolved here (resolution can change, and must not leak a lookup), so it is "hostname": treat it as remote.
    "private" (LAN, link-local) is deliberately not trusted: another machine still receives what is sent."""
    try:
        parts = urllib.parse.urlsplit((url or "").strip())
        host = parts.hostname
        _ = parts.port  # raises ValueError for a malformed port
    except ValueError:
        return "invalid"
    if parts.scheme not in ("http", "https") or not host:
        return "invalid"
    if host == "localhost":
        return "loopback"
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return "hostname"
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    if ip.is_loopback:
        return "loopback"
    return "private" if ip.is_private or ip.is_link_local else "public"


def is_local_endpoint(url: str | None) -> bool:
    return classify_endpoint(url) == "loopback"


def endpoint_origin(url: str) -> str:
    """scheme://host[:port] without credentials, path or query: safe to show, log and store as a consent key."""
    parts = urllib.parse.urlsplit(url.strip())
    return f"{parts.scheme.lower()}://{parts.netloc.rpartition('@')[2].lower()}"


INVALID_ENDPOINT = "invalid-endpoint"


def sanitize_endpoint(url: str | None) -> str:
    """The form of an http(s) URL that may be stored, logged and fingerprinted: scheme://host[:port][/path].
    Username, password, query and fragment are dropped (any of them can carry a credential). Never use the result to send a request: it is not
    the URL that is called. A URL without a scheme is read as http, like normalize_ollama_base. Anything that does not parse as an http(s)
    URL with a host gives INVALID_ENDPOINT, never a part of the input: a malformed value could still hold a secret.
    shortcut: a secret placed in the path itself cannot be recognised, and is kept."""
    raw = (url or "").strip()
    if not raw:
        return ""
    if "://" not in raw:
        raw = "http://" + raw
    try:
        parts = urllib.parse.urlsplit(raw)
        host, port = parts.hostname, parts.port
    except ValueError:
        return INVALID_ENDPOINT
    if parts.scheme.lower() not in ("http", "https") or not host:
        return INVALID_ENDPOINT
    shown = f"[{host}]" if ":" in host else host
    return f"{parts.scheme.lower()}://{shown}{'' if port is None else f':{port}'}{parts.path}"


def ollama_base(override: str | None = None) -> str:
    """Resolve the active Ollama base URL from an explicit override, OLLAMA_HOST, or default."""
    return normalize_ollama_base(override or os.environ.get("OLLAMA_HOST") or OLLAMA_BASE)


def load_dotenv(path: str = ".env", override: bool = False) -> dict[str, str]:
    """Minimal zero-dependency .env loader. Existing OS environment variables win unless override=True."""
    if not path or not os.path.isfile(path):
        return {}
    loaded: dict[str, str] = {}
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
    except OSError:
        return {}
    for line in lines:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("export "):
            s = s[7:].strip()
        if "=" not in s:
            continue
        key, val = s.split("=", 1)
        key = key.strip()
        if not key:
            continue
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        elif " #" in val:
            val = val.split(" #", 1)[0].rstrip()
        loaded[key] = val
        if override or key not in os.environ:
            os.environ[key] = val
    return loaded
