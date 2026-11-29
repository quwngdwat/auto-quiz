"""
autoquiz.py - Auto Solve: press one button -> capture the screen or a region -> ask several free cloud AIs + local AI -> show the answer.
Works with any subject and question type. Keeps LaTeX characters as they are.

Install:
    py -m pip install mss requests keyboard pillow
    (optional) py -m pip install pytesseract + install Tesseract-OCR
"""
import base64
import functools
import hashlib
import io
import json
import os
import queue
import re
import shutil
import threading
import time
import tkinter as tk
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from difflib import SequenceMatcher
from tkinter import font as tkfont
from tkinter import ttk

import keyboard
import mss
import requests
from PIL import Image, ImageTk

HAS_OCR = False
HAS_PYTESS = False
try:
    import pytesseract

    HAS_PYTESS = True
    for _p in (
        os.environ.get("TESSERACT_CMD"),
        shutil.which("tesseract"),
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Tesseract-OCR", "tesseract.exe"),
    ):
        if _p and os.path.exists(_p):
            pytesseract.pytesseract.tesseract_cmd = _p
            HAS_OCR = True
            break
except ImportError:
    pass

try:
    import winsound
except ImportError:
    winsound = None

# Sounds: soft sine waves with an envelope, synthesized in memory and played asynchronously (non-blocking).
SFX = {
    "start": [(587, 40, 0.22), (880, 70, 0.22)],
    "ok": [(523, 90, 0.28), (659, 90, 0.28), (784, 90, 0.28), (1047, 260, 0.30)],
    "fail": [(440, 110, 0.28), (349, 130, 0.28), (262, 280, 0.28)],
    "stop": [(784, 60, 0.22), (587, 60, 0.22), (392, 140, 0.22)],
}
_SFX_WAV = {}


def _make_wav(notes, rate=22050):
    import io, math, struct, wave
    total = sum(int(rate * ms / 1000) for _f, ms, _v in notes) + int(rate * 0.25)
    mix = [0.0] * total
    pos = 0
    for freq, ms, vol in notes:
        n = int(rate * ms / 1000)
        ring = n + int(rate * 0.18)
        for i in range(min(ring, total - pos)):
            att = min(1.0, i / max(1, int(rate * 0.004)))
            env = att * math.exp(-5.5 * i / ring)
            ph = 2 * math.pi * freq * i / rate
            v = math.sin(ph) + 0.35 * math.sin(2 * ph) + 0.12 * math.sin(3 * ph)
            mix[pos + i] += vol * env * v / 1.47
        pos += n
    peak = max(1.0, max(abs(x) for x in mix))
    frames = b"".join(struct.pack("<h", int(max(-32000, min(32000, 52000 * x)))) for x in mix)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(frames)
    return buf.getvalue()


def sfx(kind):
    if winsound is None:
        return
    try:
        if kind not in _SFX_WAV:
            _SFX_WAV[kind] = _make_wav(SFX[kind])
        winsound.PlaySound(_SFX_WAV[kind], winsound.SND_MEMORY | winsound.SND_ASYNC)
    except Exception:
        pass


def mix_color(c1, c2, t):
    """Blend two #rrggbb colors: t=0 -> c1, t=1 -> c2."""
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b))


UI_SCALE = 0.85

CONFIG_FILE = "quiz_config.json"
HISTORY_FILE = "quiz_history.jsonl"

EARLY_STOP_AGREE = 3
HARD_DEADLINE = 15

HOTKEYS = [
    "`", "f1", "f2", "f4", "f8", "f9", "f10",
    "alt+q", "alt+s", "ctrl+space", "caps lock", "insert",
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
        "cfg": "ollama_key",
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

SESSION = requests.Session()
try:
    from requests.adapters import HTTPAdapter

    _ad = HTTPAdapter(pool_connections=8, pool_maxsize=16)
    SESSION.mount("https://", _ad)
    SESSION.mount("http://", _ad)
except Exception:
    pass
EFFORT_BAD = set()

OLLAMA_BASE = "http://127.0.0.1:11434"
OLLAMA_VISION_HINTS = (
    "llava", "vision", "gemma3", "qwen2.5vl", "qwen2-vl", "qwen3-vl", "minicpm-v",
    "moondream", "bakllava", "llama4", "mistral-small3",
)


def ollama_kind(model):
    return "vision" if any(h in model.lower() for h in OLLAMA_VISION_HINTS) else "text"


def ollama_models():
    try:
        r = requests.get(OLLAMA_BASE + "/api/tags", timeout=1.0)
        return [m["name"] for m in r.json().get("models", [])]
    except Exception:
        return []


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
STRICT_DEADLINE = 35

WEIGHTS_LOCAL = {}
WEAK_PROVIDERS = {"cohere"}
STRONG = "groq/openai/gpt-oss-120b"

WEIGHTS = {
    "groq/openai/gpt-oss-120b": 1.6,
    "gemini/gemini-3.5-flash-lite": 1.4,
    "gemini/gemini-3.1-flash-lite": 1.3,
    "groq/openai/gpt-oss-120b#verify": 1.5,
    "cohere/command-r-plus-08-2024": 0.45,
    "cohere/command-r-08-2024": 0.3,
    "groq/qwen/qwen3.8-27b": 0.7,
}

DYN_MULT = {}


def wt(name):
    if name in WEIGHTS_LOCAL:
        return WEIGHTS_LOCAL[name]
    return WEIGHTS.get(name, 0.6 if name.startswith("ollama/") else 1.0) * DYN_MULT.get(name, 1.0)


BACKUP = {
    "openrouter/openrouter/free",
    "openrouter/google/gemma-3-27b-it:free",
}

# ============================
# UNIVERSAL PROMPTS - ANY SUBJECT
# ============================

VISION_PROMPT = (
    "There is a question on the screen. "
    "If it is multiple choice (boxes or radio buttons arranged top to bottom or left to right): "
    "count the choices in order as 1, 2, 3, 4... (matching A=1, B=2, C=3, D=4) "
    "and reply with EXACTLY ONE LINE in the format: 'Number) Exact_text_of_the_answer' "
    "(for example: '3) Tokyo' or '2) H₂O'). "
    "KEEP all math symbols, LaTeX, formulas and codes in the answer unchanged, in the question's original language. "
    "If there is a data table: check every row carefully before choosing. "
    "If it is an open or fill-in-the-blank question: write only a short answer. "
    "Do not explain."
)

TEXT_PROMPT_HEAD = (
    "Solve the multiple-choice or open question below:\n"
    "- If there are choices 1, 2, 3, 4 (or A, B, C, D): pick the correct one by its position (1, 2, 3, 4) "
    "and reply with EXACTLY ONE LINE in the format: 'Number) Exact_text_of_the_answer'.\n"
    "- Keep symbols, formulas and codes exactly as written in the choices, in the question's original language.\n"
    "- If it is a short-answer question: write only a short answer.\n"
    "- For calculations: work carefully step by step before choosing.\n"
    "- For questions with data tables: check every row before choosing.\n"
    "- If there is no question, or it can only be answered by seeing an image: write only 'CANNOT'.\n"
    "Do not explain."
)


def text_prompt(question_text=""):
    return TEXT_PROMPT_HEAD


TEXT_PROMPT = text_prompt("")

TRANSCRIBE_PROMPT = (
    "Transcribe EXACTLY the whole question on the screen as text, in its original language: "
    "the question, everything inside tables/figures/charts (one table row per line, columns separated by ' | ', "
    "including the table name), and the choices: ONE choice per line, "
    "numbered 1), 2), 3), 4) in the order they appear from top to bottom, "
    "even if the screen shows only radio buttons without numbers or letters. "
    "Keep every math symbol (σ, Π, ⋈, ∧, ≥, ∫, Σ, √, ∞, ≤, ≠, ∈, ⊂, ∀, ∃, α, β, γ, δ, ε, θ, λ, μ, π, ρ, φ, ω...), "
    "keep all LaTeX formulas (\\frac, \\sqrt, ^, _, \\cdot...), "
    "keep codes, source code and subscripts. "
    "If there is a diagram or chart: describe its structure in text. "
    "If there is code or SQL: copy it verbatim and keep line breaks. "
    "Only transcribe. Do not solve or comment."
)

# No Unicode/LaTeX conversion needed: keep characters so they display correctly
UNICODE_CLEAN = {}

LETTER_TO_NUM = {"A": "1", "B": "2", "C": "3", "D": "4", "E": "5", "F": "6"}

# ============================
# COLOR PALETTE - Cyberpunk Dark
# ============================
BG = "#0d0f1a"            # dark blue-black background
CARD = "#141829"          # card background
CARD2 = "#0f1222"         # darker card
BORDER = "#2a3050"        # navy border
ORANGE = "#00e5ff"        # neon cyan accent
TEXT = "#e0e6f0"          # bluish white text
MUTED = "#6b7a99"         # secondary text
GREEN = "#39ff14"         # neon green
BRICK = "#6c2bd9"         # purple main button
BRICK_HI = "#8b3ff5"      # light purple hover
BRICK_RUN = "#4a1a9e"     # button while running
CREDIT = "by quwngdwat"
SPIN = "◐◓◑◒"

FONTS = {"serif": "Segoe UI", "mono": "Cascadia Code"}


def pick_fonts(root):
    have = set(tkfont.families(root))
    for key, cands in (
        ("serif", ("Segoe UI", "Inter", "Poppins", "Helvetica Neue", "Arial", "Georgia")),
        ("mono", ("Cascadia Code", "JetBrains Mono", "Fira Code", "Consolas", "Courier New")),
    ):
        FONTS[key] = next((c for c in cands if c in have), FONTS[key])


def load_cfg():
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_cfg(cfg):
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)


def crop_quiz_region(img):
    try:
        gray = img.convert("L")
        mask = gray.point(lambda p: 255 if p > 160 else 0)
        bbox = mask.getbbox()
        if bbox:
            w, h = img.size
            bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
            if (bw * bh) > 0.08 * (w * h) and (bw * bh) < 0.92 * (w * h):
                pad = 28
                return img.crop((
                    max(0, bbox[0] - pad),
                    max(0, bbox[1] - pad),
                    min(w, bbox[2] + pad),
                    min(h, bbox[3] + pad),
                ))
    except Exception:
        pass
    return img


def grab_screen():
    with mss.mss() as sct:
        shot = sct.grab(sct.monitors[1])
    return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")


def grab(region=None):
    """region = (x1, y1, x2, y2) as 0..1 fractions of the primary screen; None = full screen."""
    img = grab_screen()
    if region:
        w, h = img.size
        x1, y1, x2, y2 = region
        return img.crop((round(x1 * w), round(y1 * h), round(x2 * w), round(y2 * h)))
    return crop_quiz_region(img)


def to_b64(img, maxw=2000, minw=1400):
    if minw and img.width < minw:
        k = min(minw / img.width, 3)
        img = img.resize((int(img.width * k), int(img.height * k)), Image.LANCZOS)
    if img.width > maxw:
        img = img.resize((maxw, int(img.height * maxw / img.width)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode()


def ocr_fallback(img):
    if not HAS_OCR:
        return ""
    try:
        return pytesseract.image_to_string(img, lang="eng+vie").strip()
    except Exception:
        try:
            return pytesseract.image_to_string(img).strip()
        except Exception:
            return ""


def clean_display_text(s):
    """Keep LaTeX/Unicode characters, only light cleanup."""
    s = (s or "").strip()
    return s


REFUSAL = re.compile(
    r"unable|cannot|can't|can't|can not|sorry|screenshot|type out|provide the|please provide|i don't see|i do not see|"
    r"vui lòng (cung cấp|gửi|nhập)|không thể|xin lỗi|không có nội dung|không xem được|không thấy",
    re.I,
)
OPTION_RE = re.compile(r"^(?:Option\s*)?[1-6](?:\)|$)")
ANS_SPLIT = re.compile(r"^(?:Option\s*)?([1-6])(?:\)\s*(.*))?$", re.S)
OPT_LINE = re.compile(r"^\s*([1-6])\s*[\)\.\:]\s*(.+?)\s*$")


def valid_answer(ans):
    if not ans:
        return False
    cleaned = clean_display_text(ans)
    if REFUSAL.search(cleaned):
        return False
    return True


def parse_answer(text):
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    if not t:
        return None
    lines = [ln.strip().strip("*` ") for ln in t.splitlines() if ln.strip()]
    if not lines:
        return None
    first = clean_display_text(lines[0])
    if REFUSAL.search(first):
        return first[:120]

    m = re.match(r"^\W{0,3}([1-6ABCDEF])(?:\s*[\)\.\:\-\]]\s*(.*))?$", first, re.I)
    if m:
        idx = m.group(1).upper()
        idx = LETTER_TO_NUM.get(idx, idx)
        rest = (m.group(2) or "").strip()
        return f"{idx}) {rest}" if rest else f"Option {idx}"

    for ln in reversed(lines):
        ln_clean = clean_display_text(ln)
        m_line = re.match(r"^\W{0,3}([1-6ABCDEF])\s*[\)\.\:\-]\s*(.+)$", ln_clean, re.I)
        if m_line:
            idx = LETTER_TO_NUM.get(m_line.group(1).upper(), m_line.group(1).upper())
            return f"{idx}) {m_line.group(2).strip()}"
        m2 = re.search(
            r"(?:đáp án|answer|option|choice|position|number|lựa chọn|vị trí|số)\D{0,6}([1-6ABCDEF])\b",
            ln_clean,
            re.I,
        )
        if m2:
            idx = LETTER_TO_NUM.get(m2.group(1).upper(), m2.group(1).upper())
            return f"Option {idx}"
    return first[:150]


def answer_key(ans):
    m = re.match(r"^(?:Option\s*)?([1-6])(?:\)|$)", ans or "")
    if m:
        return m.group(1)
    return re.sub(r"\W+", " ", (ans or "").lower()).strip()


class RateLimited(Exception):
    def __init__(self, name, wait, reason="rate limited (429)"):
        super().__init__(f"{name}: {reason}, skipping for ~{int(wait)}s")
        self.name, self.wait = name, wait


def parse_wait(r):
    try:
        return float(r.headers["retry-after"])
    except (KeyError, ValueError):
        pass
    m = re.search(r"try again in\s*((?:\d+(?:\.\d+)?(?:ms|h|m|s)\s*)+)", r.text)
    if m:
        scale = {"h": 3600, "m": 60, "s": 1, "ms": 0.001}
        return sum(
            float(v) * scale[u]
            for v, u in re.findall(r"(\d+(?:\.\d+)?)(ms|h|m|s)", m.group(1))
        )
    m = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', r.text)
    if m:
        return float(m.group(1))
    if "per-day" in r.text.lower() or "per day" in r.text.lower():
        t = time.gmtime()
        return 86400 - (t.tm_hour * 3600 + t.tm_min * 60 + t.tm_sec)
    return 60.0


def call_llm(provider, key, model, messages, raw=False):
    body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": 1024}
    if "gpt-oss" in model:
        body["reasoning_effort"] = "high" if "120b" in model else "medium"
        body["max_tokens"] = 4000 if "120b" in model else 2048
    if provider == "gemini":
        body["reasoning_effort"] = "medium"
        body["max_tokens"] = 4096
    if raw:
        body["max_tokens"] = 3000
        if "reasoning_effort" in body:
            body["reasoning_effort"] = "low"

    if raw and provider == "gemini":
        body["reasoning_effort"] = "low" if "gemini-minimal" in EFFORT_BAD else "minimal"

    is_qwen = provider == "groq" and model.startswith("qwen/")
    if is_qwen:
        body["reasoning_format"] = "hidden"
        body["reasoning_effort"] = "none" if raw else QWEN_EFFORT
        body["temperature"] = 0.6
        body["max_tokens"] = 3000 if raw else 6000

    if provider == "cohere":
        msgs = []
        for m_ in messages:
            c = m_["content"]
            if isinstance(c, list):
                c = "\n".join(x.get("text", "") for x in c if x.get("type") == "text")
            msgs.append({"role": m_["role"], "content": c})
        body = {"model": model, "messages": msgs, "temperature": 0, "max_tokens": 2048}

    headers = {"Authorization": f"Bearer {key}"}
    if provider == "ollama":
        body.pop("reasoning_effort", None)
        headers = {}

    name = f"{provider}/{model}"
    t0 = time.time()
    timeout_sec = 120 if provider == "ollama" else (30 if is_qwen and not raw else (25 if provider == "cohere" else 15))

    try:
        r = SESSION.post(
            PROVIDERS[provider]["url"],
            headers=headers,
            json=body,
            timeout=timeout_sec,
        )
    except requests.exceptions.ConnectionError:
        if provider == "ollama":
            raise RateLimited(name, 20, "Ollama is not running, open the Ollama app")
        raise RuntimeError(f"{name}: network connection error")
    except requests.exceptions.ReadTimeout:
        if provider == "ollama":
            raise RateLimited(name, 60, "Ollama took too long (heavy model or overloaded machine)")
        raise RuntimeError(f"{name}: request timed out")

    if r.status_code == 400 and provider == "gemini" and body.get("reasoning_effort") == "minimal":
        EFFORT_BAD.add("gemini-minimal")
        body["reasoning_effort"] = "low"
        r = SESSION.post(PROVIDERS[provider]["url"], headers=headers, json=body, timeout=timeout_sec)

    if r.status_code == 400 and is_qwen and "reasoning" in r.text.lower():
        for k in ("reasoning_effort", "reasoning_format"):
            body.pop(k, None)
        r = SESSION.post(PROVIDERS[provider]["url"], headers=headers, json=body, timeout=timeout_sec)

    if r.status_code == 429:
        raise RateLimited(name, parse_wait(r))
    if r.status_code == 404:
        if provider == "ollama":
            raise RateLimited(name, 300, f"{model} is not installed, run: ollama pull {model}")
        raise RateLimited(name, 3600, "no access to model or it was removed (404)")
    if r.status_code in (500, 502, 503, 504) and provider != "ollama":
        raise RateLimited(name, 15, f"overloaded ({r.status_code})")
    if r.status_code != 200:
        raise RuntimeError(f"{name}: HTTP {r.status_code} {r.text[:120]}")

    choice = {}
    if provider == "cohere":
        blocks = (r.json().get("message") or {}).get("content") or []
        text = "".join(b_.get("text", "") for b_ in blocks if b_.get("type", "text") == "text")
    else:
        choice = r.json().get("choices", [{}])[0]
        text = choice.get("message", {}).get("content", "")

    if not (text or "").strip() and not raw:
        why = (
            "ran out of tokens while reasoning"
            if choice.get("finish_reason") == "length"
            else "empty or blocked response"
        )
        raise RuntimeError(f"{name}: {why}")
    if raw:
        return (
            name,
            re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip(),
            time.time() - t0,
        )
    return name, parse_answer(text), time.time() - t0


def norm_text(s):
    s = clean_display_text(s or "").lower()
    return re.sub(r"\s+", "", s)


def parse_options(transcript):
    opts = {}
    for line in (transcript or "").splitlines():
        m = OPT_LINE.match(line)
        if m and int(m.group(1)) not in opts:
            opts[int(m.group(1))] = clean_display_text(m.group(2))
    return opts if len(opts) >= 2 and 1 in opts and 2 in opts else {}


def similarity_score(content, opt_text):
    t1, t2 = norm_text(content), norm_text(opt_text)
    if not t1 or not t2:
        return 0.0
    if t1 == t2:
        return 1.0
    ratio = SequenceMatcher(None, t1, t2).ratio()

    items1 = [x.strip() for x in re.split(r"[,;]", content.strip("{}()[] ")) if x.strip()]
    items2 = [x.strip() for x in re.split(r"[,;]", opt_text.strip("{}()[] ")) if x.strip()]
    if len(items1) >= 1 and len(items1) == len(items2):
        tail1 = [re.findall(r"\d+", x)[-1].lstrip("0") or "0" for x in items1 if re.findall(r"\d+", x)]
        tail2 = [re.findall(r"\d+", x)[-1].lstrip("0") or "0" for x in items2 if re.findall(r"\d+", x)]
        if tail1 and tail1 == tail2:
            return max(ratio, 0.92)
    return ratio


def resolve_answer(ans, opts):
    m = ANS_SPLIT.match(ans or "")
    if not m:
        return None, ans, False
    idx = int(m.group(1))
    content = (m.group(2) or "").strip()
    if not opts:
        return idx, content, False
    if not content:
        return (idx, opts.get(idx, ""), False) if idx in opts else (idx, "", False)
    scores = {i: similarity_score(content, t) for i, t in opts.items()}
    best = max(scores.values())
    if best < 0.72:
        return idx, content, False
    near = [i for i, v in scores.items() if v >= best - 0.02]
    pick = idx if idx in near else max(near, key=lambda i: scores[i])
    return pick, opts[pick], pick != idx


def vote_key(ans, opts):
    idx, content, _ = resolve_answer(ans, opts)
    if idx is not None and (opts or not content):
        return str(idx)
    if idx is not None:
        return str(idx)
    return answer_key(ans)


def iter_done(jobs, timeout, stop_when=None):
    end = time.time() + timeout
    waiting = set(jobs)
    while waiting and time.time() < end:
        if stop_when and stop_when():
            return
        done, waiting = wait(waiting, timeout=0.2, return_when=FIRST_COMPLETED)
        for f in done:
            yield f


def log_history(record):
    try:
        with open(HISTORY_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass


def same_answer(a, b):
    if not a or not b:
        return False
    ma, mb = ANS_SPLIT.match(a), ANS_SPLIT.match(b)
    ca = (ma.group(2) or "").strip() if ma else ""
    cb = (mb.group(2) or "").strip() if mb else ""
    if ca and cb:
        return similarity_score(ca, cb) >= 0.9
    return answer_key(a) == answer_key(b)


def load_dynamic_weights(min_samples=8):
    DYN_MULT.clear()
    try:
        with open(HISTORY_FILE, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
    except Exception:
        return
    per = {}
    for r in rows:
        if "correct" not in r:
            continue
        final = r.get("final") or ""
        for name, ans in r.get("answers", {}).items():
            if "#" in name or name in WEIGHTS_LOCAL:
                continue
            same = bool(ans) and same_answer(ans, final)
            d = per.setdefault(name, [0, 0])
            if r["correct"]:
                d[0 if same else 1] += 1
            elif same:
                d[1] += 1
    for name, (good, bad) in per.items():
        n = good + bad
        if n >= min_samples:
            acc = (good + 1) / (n + 2)
            DYN_MULT[name] = round(min(1.6, max(0.5, 0.4 + 1.2 * acc)), 2)


def stats_text():
    try:
        with open(HISTORY_FILE, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
    except FileNotFoundError:
        return "No data yet. Solve a few questions first."
    if not rows:
        return "History is empty."
    solved = [r for r in rows if "correct" not in r]
    labeled = [r for r in rows if "correct" in r]
    per = {}
    for r in solved:
        final = r.get("final") or ""
        for name, ans in r.get("answers", {}).items():
            s = per.setdefault(name, {"n": 0, "agree": 0, "odd": 0, "lat": []})
            s["n"] += 1
            s["lat"].append(r.get("latency", {}).get(name, 0))
            if ans and same_answer(ans, final):
                s["agree"] += 1
            elif not OPTION_RE.match(ans or ""):
                s["odd"] += 1
    secs = [r["secs"] for r in solved if "secs" in r]
    out = [f"Questions solved: {len(solved)}  (graded: {len(labeled)})"]
    if secs:
        out.append(f"Time per question: avg {sum(secs) / len(secs):.1f}s, max {max(secs):.1f}s")
    out += ["", f"{'Model':<34}{'Runs':>5}{'Agreement':>11}{'Avg s':>9}{'Odd':>4}"]
    for name, s in sorted(per.items(), key=lambda kv: -kv[1]["agree"] / max(kv[1]["n"], 1)):
        pct = 100 * s["agree"] / s["n"]
        avg = sum(s["lat"]) / len(s["lat"])
        out.append(f"{name:<34}{s['n']:>5}{pct:>10.0f}%{avg:>9.2f}{s['odd']:>4}")

    ok = {}
    final_right = 0
    for r in labeled:
        final = r.get("final") or ""
        final_right += 1 if r["correct"] else 0
        for name, ans in r.get("answers", {}).items():
            same = bool(ans) and same_answer(ans, final)
            d = ok.setdefault(name, [0, 0])
            if r["correct"]:
                d[0 if same else 1] += 1
            elif same:
                d[1] += 1
    if labeled:
        out += ["", f"REAL ACCURACY ({len(labeled)} questions you graded) - final answer correct {final_right}/{len(labeled)}:"]
        for name, (good, bad) in sorted(ok.items(), key=lambda kv: -kv[1][0] / max(sum(kv[1]), 1)):
            out.append(f"{name:<34}{good:>3} right / {bad:>3} wrong  ({100 * good / max(good + bad, 1):.0f}%)")
        if DYN_MULT:
            out += ["", "Weights auto-adjusted by real accuracy: " +
                    ", ".join(f"{k.split('/', 1)[1]} x{v}" for k, v in sorted(DYN_MULT.items()))]
    else:
        out += ["", "Press ✓ Correct / ✗ Wrong under each answer to measure every model's real accuracy."]
    return "\n".join(out)


def _tx_one(keys, cand, b64):
    content = [
        {"type": "text", "text": TRANSCRIBE_PROMPT},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
    ]
    prov, model, _ = cand
    try:
        _n, text, _dt = call_llm(prov, keys[prov], model, [{"role": "user", "content": content}], raw=True)
    except Exception:
        return None
    if text and len(text.strip()) > 20 and not REFUSAL.search(text[:200]):
        return text.strip()
    return None


def transcribe(keys, vision, b64, hedge=2.5, limit=20):
    if not vision:
        return None
    ex = ThreadPoolExecutor(max_workers=len(vision))
    end = time.time() + limit
    futs, nxt = set(), 0
    try:
        while time.time() < end:
            if not futs:
                if nxt >= len(vision):
                    return None
                futs.add(ex.submit(_tx_one, keys, vision[nxt], b64))
                nxt += 1
            timeout = hedge if nxt < len(vision) else max(0.1, end - time.time())
            done, futs = wait(futs, timeout=timeout, return_when=FIRST_COMPLETED)
            for f in done:
                r = f.result()
                if r:
                    return r
            if not done and nxt < len(vision):
                futs.add(ex.submit(_tx_one, keys, vision[nxt], b64))
                nxt += 1
        return None
    finally:
        ex.shutdown(wait=False, cancel_futures=True)


# ---------- UI ----------
class App:
    def __init__(self, root):
        self.root = root
        root.title("Auto Solve  ⚡")
        root.configure(bg=BG)
        root.attributes("-topmost", True)
        root.resizable(False, False)

        pick_fonts(root)
        self.cfg = load_cfg()
        self._tick = 0
        self.q = queue.Queue()
        self.running = threading.Event()
        self.opts = {}
        self.selecting = False
        self.region = self.cfg.get("region")
        self.cooldown = {}
        self.hotkey = self.cfg.get("hotkey", "`")
        self._hotkey_ref = None

        self._style()
        self._build()
        if HAS_PYTESS and not HAS_OCR:
            self.log("pytesseract found, but Tesseract-OCR was not.")
        elif not HAS_PYTESS:
            self.log("OCR off: run 'py -m pip install pytesseract' and install Tesseract-OCR to enable it.")
        self._bind_hotkey(self.hotkey)
        self.root.after(100, self._poll)
        self.ollama_name = None
        self._ol_names = []
        self._cache, self._img_hash = {}, None
        load_dynamic_weights()
        threading.Thread(target=self._ollama_init, daemon=True).start()
        threading.Thread(target=self._bg_refresh, daemon=True).start()

    def mark(self, ok):
        if not self.last:
            self.log("No result to grade yet.")
            return
        log_history({**self.last, "correct": bool(ok), "labeled_at": time.strftime("%Y-%m-%d %H:%M:%S")})
        if not ok and self._img_hash:
            self._cache.pop(self._img_hash, None)
        self.log(f"Recorded: {'CORRECT' if ok else 'WRONG'} for '{self.last['final'][:40]}'")
        load_dynamic_weights()
        self.last = None

    def copy_answer(self, _event=None):
        txt = self.ans_lbl.cget("text")
        if txt and txt not in ("—", "…", "(pick by position)"):
            self.root.clipboard_clear()
            self.root.clipboard_append(txt)
            self.log("Copied: " + (txt[:40] + "..." if len(txt) > 40 else txt))

    def ollama_target(self, fresh=False):
        if fresh:
            self._ol_names = ollama_models()
        names = getattr(self, "_ol_names", [])
        if not names:
            return None
        pref = (self.cfg.get("ollama_model") or "").strip()
        pick = pref if pref in names else next(
            (n for n in names if ollama_kind(n) == "vision"), names[0]
        )
        return ("ollama", pick, ollama_kind(pick))

    def _bg_refresh(self):
        from urllib.parse import urlsplit

        for pr, info in PROVIDERS.items():
            if pr != "ollama" and self.get_key(pr):
                u = urlsplit(info["url"])
                try:
                    SESSION.head(f"{u.scheme}://{u.netloc}", timeout=4)
                except Exception:
                    pass
        while True:
            time.sleep(20)
            self._ol_names = ollama_models()

    def _ollama_init(self):
        t = self.ollama_target(fresh=True)
        if not t:
            self.log("Ollama is not running or has no model. Open Ollama, then run: ollama pull llava")
        else:
            self.ollama_name = t[1]
            self.log(f"Ollama: using {t[1]} ({t[2]}), loading into RAM...")
            try:
                requests.post(OLLAMA_BASE + "/api/generate",
                              json={"model": t[1], "keep_alive": "30m"}, timeout=180)
                self.log("Ollama: ready.")
            except Exception as e:
                self.log(f"Ollama failed to load model: {e}")
        self.root.after(0, self._refresh_key_label)

    def _btn_label(self, running=False):
        hk = self.hotkey.upper()
        return f"■ Stop ({hk})" if running else f"⚡ Solve now ({hk})"

    def _bind_hotkey(self, new_key):
        new_key = (new_key or "`").strip().lower()
        if self._hotkey_ref is not None:
            try:
                keyboard.remove_hotkey(self._hotkey_ref)
            except Exception:
                pass
            self._hotkey_ref = None
        try:
            self._hotkey_ref = keyboard.add_hotkey(
                new_key, lambda: self.root.after(0, self.toggle), suppress=True
            )
            self.hotkey = new_key
            self.cfg["hotkey"] = new_key
            save_cfg(self.cfg)
            self.btn.config(text=self._btn_label(self.running.is_set()))
            self.log(f"Active hotkey: {self.hotkey.upper()}")
        except Exception as e:
            self.log(f"Could not bind key '{new_key}': {e}")

    def _style(self):
        st = ttk.Style()
        st.theme_use("clam")
        st.configure(
            "D.TCombobox",
            fieldbackground=CARD2, background=CARD2, foreground=TEXT,
            arrowcolor=ORANGE, bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER,
            padding=5,
        )
        st.map(
            "D.TCombobox",
            fieldbackground=[("readonly", CARD2)],
            foreground=[("readonly", TEXT)],
            selectbackground=[("readonly", CARD2)],
            selectforeground=[("readonly", TEXT)],
        )
        ro = self.root.option_add
        ro("*TCombobox*Listbox.background", CARD2)
        ro("*TCombobox*Listbox.foreground", TEXT)
        ro("*TCombobox*Listbox.selectBackground", BRICK)
        ro("*TCombobox*Listbox.selectForeground", TEXT)
        ro("*TCombobox*Listbox.font", (FONTS["serif"], 10))
        ro("*TCombobox*font", (FONTS["serif"], 10))

    def _font(self, size=10, bold=False, italic=False, mono=False):
        f = [FONTS["mono"] if mono else FONTS["serif"], max(7, round(size * UI_SCALE))]
        if bold:
            f.append("bold")
        if italic:
            f.append("italic")
        return tuple(f)

    def _flat_btn(self, parent, text, cmd, bg=BORDER, hi=None, fg=TEXT, size=9, **kw):
        hi = hi or "#3d4a70"
        b = tk.Button(
            parent, text=text, command=cmd, bg=bg, fg=fg, activebackground=hi,
            activeforeground=fg, relief="flat", bd=0, cursor="hand2",
            font=self._font(size, bold=True), **kw,
        )
        b.bind("<Enter>", lambda _e: b.config(bg=hi))
        b.bind("<Leave>", lambda _e: b.config(bg=bg))
        return b

    def _panel(self, parent, **pack):
        f = tk.Frame(parent, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        f.pack(fill="x", padx=12, **pack)
        return f

    def _build(self):
        r = self.root
        F = self._font

        # --- title ---
        head = tk.Frame(r, bg=BG)
        head.pack(fill="x", pady=(10, 0))
        tk.Label(head, text="⚡ Auto Solve", font=F(22, bold=True), fg=ORANGE, bg=BG).pack()
        tk.Label(
            head, text="UNIVERSAL QUIZ SOLVER", font=F(9, italic=True), fg=MUTED, bg=BG
        ).pack()
        tk.Label(r, text="─────  ◆  ─────", font=F(9), fg=BORDER, bg=BG).pack(pady=(2, 8))

        # --- status bar: key / OCR ---
        ban = self._panel(r, pady=(0, 8))
        self.key_lbl = tk.Label(ban, bg=CARD, fg=GREEN, font=F(9, bold=True))
        self.key_lbl.pack(side="left", padx=10, pady=6)
        tk.Label(
            ban, bg=CARD, fg=GREEN if HAS_OCR else MUTED, font=F(9, italic=True),
            text="OCR: ON" if HAS_OCR else "OCR: OFF",
        ).pack(side="right", padx=10)

        # --- main button ---
        self.btn = tk.Button(
            r, text=self._btn_label(False), command=self.toggle, bg=BRICK, fg=TEXT,
            activebackground=BRICK_HI, activeforeground=TEXT, relief="flat",
            font=F(14, bold=True), pady=7, cursor="hand2", bd=0,
        )
        self.btn.pack(fill="x", padx=12, pady=(0, 7))
        self.btn.bind("<Enter>", lambda _e: self.running.is_set() or self.btn.config(bg=BRICK_HI))
        self.btn.bind("<Leave>", lambda _e: self.running.is_set() or self.btn.config(bg=BRICK))

        # --- answer box ---
        ans = self._panel(r, pady=(0, 6))
        inner = tk.Frame(ans, bg=CARD)
        inner.pack(fill="x", padx=10, pady=10)
        self.ans_num = tk.Label(
            inner, text="·", font=F(28, bold=True), fg=TEXT, bg=BRICK, width=2,
        )
        self.ans_num.pack(side="left", padx=(0, 10), fill="y")

        self.ans_lbl = tk.Label(
            inner, text="—", font=F(13, bold=True), fg=ORANGE, bg=CARD,
            wraplength=215, justify="left", anchor="w", cursor="hand2"
        )
        self.ans_lbl.pack(side="left", fill="both", expand=True)
        self.ans_lbl.bind("<Button-1>", self.copy_answer)

        self.last = None
        fb = tk.Frame(r, bg=BG)
        fb.pack(pady=(0, 8))
        self._flat_btn(fb, "✓ Correct", lambda: self.mark(True), bg="#1a5c2a", hi="#22773a", padx=14, pady=3).pack(side="left", padx=4)
        self._flat_btn(fb, "✗ Wrong", lambda: self.mark(False), bg="#7a2234", hi="#922b3f", padx=14, pady=3).pack(side="left", padx=4)

        # --- mode ---
        mrow = self._panel(r, pady=(0, 8))
        tk.Label(mrow, text="Mode", bg=CARD, fg=MUTED, font=F(9, italic=True)).pack(anchor="w", padx=10, pady=(6, 0))
        self.mode_var = tk.StringVar(value=MODES[1])
        ttk.Combobox(
            mrow, textvariable=self.mode_var, values=MODES, state="readonly", style="D.TCombobox",
        ).pack(fill="x", padx=10, pady=(2, 8))

        # --- capture area ---
        crow = self._panel(r, pady=(0, 8))
        tk.Label(crow, text="Capture area", bg=CARD, fg=MUTED, font=F(9, italic=True)).pack(anchor="w", padx=10, pady=(6, 0))
        cline = tk.Frame(crow, bg=CARD)
        cline.pack(fill="x", padx=10, pady=(2, 8))
        saved = self.cfg.get("capture_mode")
        self.capture_var = tk.StringVar(value=saved if saved in CAPTURE_MODES else CAPTURE_MODES[0])
        cap_box = ttk.Combobox(
            cline, textvariable=self.capture_var, values=CAPTURE_MODES, state="readonly",
            width=16, style="D.TCombobox",
        )
        cap_box.pack(side="left", fill="x", expand=True)
        cap_box.bind("<<ComboboxSelected>>", lambda _e: self._on_capture_mode())
        self._flat_btn(cline, "Select", self.select_region, padx=8, pady=3).pack(side="left", padx=(8, 0))

        # --- collapsible settings ---
        has_key = any(self.get_key(p) and p != "ollama" for p in PROVIDERS)
        self.settings_open = bool(self.cfg.get("ui_settings_open", not has_key))
        self.settings_btn = tk.Button(
            r, command=self._toggle_settings, bg=BG, fg=MUTED, activebackground=BG,
            activeforeground=ORANGE, relief="flat", bd=0, anchor="w", cursor="hand2",
            font=F(9, bold=True),
        )
        self.settings_btn.pack(fill="x", padx=18)
        self.settings_body = tk.Frame(r, bg=CARD, highlightbackground=BORDER, highlightthickness=1)

        sb = self.settings_body
        tk.Label(sb, text="Model AI", bg=CARD, fg=MUTED, font=F(9, italic=True)).pack(anchor="w", padx=10, pady=(8, 0))
        self.model_var = tk.StringVar(value=list(MODELS)[0])
        ttk.Combobox(
            sb, textvariable=self.model_var, values=list(MODELS), state="readonly", style="D.TCombobox",
        ).pack(fill="x", padx=10, pady=(2, 8))

        hk_row = tk.Frame(sb, bg=CARD)
        hk_row.pack(fill="x", padx=10, pady=(0, 6))
        tk.Label(hk_row, text="Hotkey", bg=CARD, fg=MUTED, font=F(9, italic=True)).pack(side="left")
        self.hk_var = tk.StringVar(value=self.hotkey)
        hk_box = ttk.Combobox(hk_row, textvariable=self.hk_var, values=HOTKEYS, width=11, style="D.TCombobox")
        hk_box.pack(side="left", padx=8)
        hk_box.bind("<<ComboboxSelected>>", lambda _e: self._bind_hotkey(self.hk_var.get()))
        self._flat_btn(hk_row, "Set", lambda: self._bind_hotkey(self.hk_var.get()), padx=10, pady=3).pack(side="left")

        row = tk.Frame(sb, bg=CARD)
        row.pack(fill="x", padx=10, pady=(0, 8))
        self.loop_var = tk.BooleanVar(value=False)
        self.sound_var = tk.BooleanVar(value=True)
        self.delay_var = tk.DoubleVar(value=1.5)
        for txt, var in (("Auto loop", self.loop_var), ("Sound", self.sound_var)):
            tk.Checkbutton(
                row, text=txt, variable=var, bg=CARD, fg=TEXT, selectcolor=CARD2,
                activebackground=CARD, activeforeground=ORANGE, font=F(10),
            ).pack(side="left", padx=(0, 8))
        tk.Label(row, text="delay (s)", bg=CARD, fg=MUTED, font=F(9, italic=True)).pack(side="left")
        tk.Spinbox(
            row, from_=0.5, to=30, increment=0.5, width=4, textvariable=self.delay_var,
            bg=CARD2, fg=TEXT, buttonbackground=CARD, relief="flat", font=F(9),
        ).pack(side="left", padx=4)

        # API keys
        c3 = tk.Frame(sb, bg=CARD)
        c3.pack(fill="x")
        self.keys_open = not has_key
        self.keys_btn = tk.Button(
            c3, command=self._toggle_keys, bg=CARD, fg=MUTED,
            activebackground=CARD, activeforeground=ORANGE, relief="flat",
            bd=0, anchor="w", font=F(9, bold=True), cursor="hand2",
        )
        self.keys_btn.pack(fill="x", padx=10, pady=(0, 6))
        self.keys_body = tk.Frame(c3, bg=CARD)
        self.key_vars = {}
        for pr, info in PROVIDERS.items():
            if pr == "ollama":
                continue
            tk.Label(
                self.keys_body, text=f"{info['label']}  ({info['hint']})", bg=CARD, fg=MUTED,
                font=F(8, italic=True), anchor="w",
            ).pack(fill="x", padx=10)
            var = tk.StringVar(value=self.get_key(pr))
            self.key_vars[pr] = var
            tk.Entry(
                self.keys_body, textvariable=var, show="•", bg=CARD2, fg=TEXT,
                insertbackground=TEXT, relief="flat", font=F(10, mono=True),
            ).pack(fill="x", padx=10, pady=(0, 5), ipady=3)
        self._flat_btn(self.keys_body, "Save keys", self.save_keys, padx=10, pady=3).pack(anchor="e", padx=10, pady=(0, 8))
        self._apply_keys_visibility()
        self._refresh_key_label()

        # --- statistics ---
        self.stats_btn = self._flat_btn(
            r, "☰ Model stats", self.show_stats, bg=CARD, hi="#1e2440", fg=MUTED, pady=5,
        )
        self.stats_btn.pack(fill="x", padx=16, pady=(8, 6))

        # --- status + log ---
        self.status = tk.Label(
            r, text="Ready", bg=BG, fg=MUTED, font=F(9, italic=True),
            wraplength=285, justify="left", anchor="w",
        )
        self.status.pack(fill="x", padx=18)
        self.log_open = bool(self.cfg.get("ui_log_open", True))
        self.log_btn = tk.Button(
            r, command=self._toggle_log, bg=BG, fg=MUTED, activebackground=BG,
            activeforeground=ORANGE, relief="flat", bd=0, anchor="w", cursor="hand2",
            font=F(9, bold=True),
        )
        self.log_btn.pack(fill="x", padx=18, pady=(4, 0))
        self.log_box = tk.Text(
            r, height=5, width=38, bg=CARD2, fg=MUTED, relief="flat",
            font=F(8, mono=True), state="disabled", highlightbackground=BORDER, highlightthickness=1,
        )

        # --- footer ---
        foot = tk.Frame(r, bg=BG)
        foot.pack(fill="x", side="bottom")
        tk.Label(foot, text="◆", font=F(9), fg=BORDER, bg=BG).pack(side="left", padx=(16, 0), pady=(2, 8))
        tk.Label(
            foot, text=CREDIT, font=F(8, italic=True), fg=MUTED, bg=BG,
        ).pack(side="right", padx=(0, 14), pady=(2, 8))

        self._apply_settings()
        self._apply_log()

    def _on_capture_mode(self):
        self.cfg["capture_mode"] = self.capture_var.get()
        save_cfg(self.cfg)
        if self.capture_var.get() == CAPTURE_MODES[1] and not self.region:
            self.select_region()

    def select_region(self, then=None):
        """Cover the screen with a screenshot so the user can drag to select a region."""
        if self.selecting:
            return
        if self.running.is_set():
            self.log("Solving in progress. Press Stop before selecting a region.")
            return
        self.selecting = True
        self.root.withdraw()
        self.root.after(200, lambda: self._open_selector(then))

    def _open_selector(self, then):
        win = None
        try:
            shot = grab_screen()
            sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
            win = tk.Toplevel(self.root)
            win.overrideredirect(True)
            win.geometry(f"{sw}x{sh}+0+0")
            win.attributes("-topmost", True)
            cv = tk.Canvas(win, width=sw, height=sh, highlightthickness=0, cursor="crosshair")
            cv.pack()
            win.bg_img = ImageTk.PhotoImage(shot.resize((sw, sh)), master=win)
            cv.create_image(0, 0, image=win.bg_img, anchor="nw")
            cv.create_rectangle(sw // 2 - 260, 12, sw // 2 + 260, 48, fill=BG, outline=BORDER)
            cv.create_text(sw // 2, 30, text="Drag to select a region  ·  Esc / right-click: cancel",
                           fill=TEXT, font=self._font(13, bold=True))
        except Exception as e:
            self.log(f"Could not open the region selector: {e}")
            self._close_selector(win, None, None)
            return

        start = {}

        def press(e):
            cv.delete("sel")
            start["p"] = (e.x, e.y)

        def drag(e):
            if "p" in start:
                cv.delete("sel")
                cv.create_rectangle(*start["p"], e.x, e.y, outline="#ff2d75", width=2, dash=(6, 3), tags="sel")

        def release(e):
            if "p" not in start:
                return
            x0, y0 = start.pop("p")
            x1, x2 = sorted((max(0, min(sw, x0)), max(0, min(sw, e.x))))
            y1, y2 = sorted((max(0, min(sh, y0)), max(0, min(sh, e.y))))
            if x2 - x1 < 20 or y2 - y1 < 20:
                cv.delete("sel")
                return
            self._close_selector(win, [x1 / sw, y1 / sh, x2 / sw, y2 / sh], then)

        def cancel(_e=None):
            self._close_selector(win, None, None)

        cv.bind("<ButtonPress-1>", press)
        cv.bind("<B1-Motion>", drag)
        cv.bind("<ButtonRelease-1>", release)
        cv.bind("<Button-3>", cancel)
        win.bind("<Escape>", cancel)
        win.focus_force()

    def _close_selector(self, win, region, then):
        if win is not None:
            win.destroy()
        self.root.deiconify()
        self.root.attributes("-topmost", True)
        self.selecting = False
        if region:
            self.region = region
            self.cfg["region"] = region
            self.capture_var.set(CAPTURE_MODES[1])
            self.cfg["capture_mode"] = CAPTURE_MODES[1]
            save_cfg(self.cfg)
            self.log("Capture region saved.")
            if then:
                self.root.after(200, then)
        elif not self.region:
            self.capture_var.set(CAPTURE_MODES[0])
            self.cfg["capture_mode"] = CAPTURE_MODES[0]
            save_cfg(self.cfg)

    def _toggle_settings(self):
        self.settings_open = not self.settings_open
        self.cfg["ui_settings_open"] = self.settings_open
        save_cfg(self.cfg)
        self._apply_settings()

    def _apply_settings(self):
        if self.settings_open:
            self.settings_body.pack(fill="x", padx=16, pady=(2, 0), after=self.settings_btn)
            self.settings_btn.config(text="▾ Settings")
        else:
            self.settings_body.pack_forget()
            self.settings_btn.config(text="▸ Settings")

    def _toggle_log(self):
        self.log_open = not self.log_open
        self.cfg["ui_log_open"] = self.log_open
        save_cfg(self.cfg)
        self._apply_log()

    def _apply_log(self):
        if self.log_open:
            self.log_box.pack(fill="x", padx=16, pady=(2, 4), after=self.log_btn)
            self.log_btn.config(text="▾ Log")
        else:
            self.log_box.pack_forget()
            self.log_btn.config(text="▸ Log")

    def _flash(self, step):
        try:
            if step == 0:
                self.ans_num.config(bg=BRICK_HI)
                self.root.after(80, lambda: self._flash(1))
            else:
                self.ans_num.config(bg=BRICK)
        except Exception:
            pass

    def set_answer(self, val):
        m = re.match(r"^\s*(?:Option\s*)?([1-6])(?:\)\s*(.*))?$", val or "", re.S)
        if m:
            self.ans_num.config(text=m.group(1), bg=BRICK)
            self.ans_lbl.config(text=(m.group(2) or "").strip() or "(pick by position)", fg=ORANGE)
            self._flash(0)
        else:
            self.ans_num.config(text="·", bg=BORDER)
            self.ans_lbl.config(text=val, fg=ORANGE if val not in ("…", "—") else MUTED)

    def get_key(self, p):
        if p == "ollama":
            return "local"
        info = PROVIDERS[p]
        return (self.cfg.get(info["cfg"]) or os.environ.get(info["env"], "")).strip()

    def _toggle_keys(self):
        self.keys_open = not self.keys_open
        self._apply_keys_visibility()

    def _apply_keys_visibility(self):
        if self.keys_open:
            self.keys_body.pack(fill="x")
            self.keys_btn.config(text="▾ API KEYS")
        else:
            self.keys_body.pack_forget()
            self.keys_btn.config(text="▸ API KEYS (click to open)")

    def _refresh_key_label(self):
        parts, any_key = [], False
        for p, info in PROVIDERS.items():
            ok = bool(self.get_key(p))
            if p == "ollama":
                ok = bool(getattr(self, "ollama_name", None))
            else:
                any_key = any_key or ok
            parts.append(f"{info['label'].split(' ')[0]} {'✓' if ok else '✗'}")
        self.key_lbl.config(
            text="Key: " + "  ".join(parts), fg=GREEN if any_key else "#ff6b6b"
        )

    def save_keys(self):
        for p, info in PROVIDERS.items():
            if p not in self.key_vars:
                continue
            v = self.key_vars[p].get().strip()
            if v:
                self.cfg[info["cfg"]] = v
            else:
                self.cfg.pop(info["cfg"], None)
        save_cfg(self.cfg)
        self._refresh_key_label()
        self.cooldown.clear()
        self.log("Keys saved.")

    def log(self, text):
        self.q.put(("log", text))

    def _poll(self):
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == "log":
                    self.log_box.config(state="normal")
                    self.log_box.insert("end", val + "\n")
                    self.log_box.see("end")
                    self.log_box.config(state="disabled")
                elif kind == "status":
                    self.status.config(text=val)
                elif kind == "answer":
                    self.set_answer(val)
                elif kind == "done":
                    self.btn.config(text=self._btn_label(False), bg=BRICK)
        except queue.Empty:
            pass
        if self.running.is_set():
            self._tick += 1
            if self._tick % 3 == 0:
                self.btn.config(text=f"{self._btn_label(True)}  {SPIN[(self._tick // 3) % 4]}")

        self.root.after(100, self._poll)

    def toggle(self):
        if self.selecting:
            return
        if self.running.is_set():
            self.running.clear()
            self.log("Stopping...")
            if self.sound_var.get():
                sfx("stop")
            return
        use_region = self.capture_var.get() == CAPTURE_MODES[1]
        if use_region and not self.region:
            self.select_region(then=self.toggle)
            return
        keys = {p: self.get_key(p) for p in PROVIDERS}
        if not any(v for k, v in keys.items() if k != "ollama"):
            self.log("No API key set. Only local Ollama will be used, if available.")

        self.opts = {
            "keys": keys,
            "region": self.region if use_region else None,
            "model": self.model_var.get(),
            "mode": self.mode_var.get(),
            "loop": self.loop_var.get(),
            "delay": float(self.delay_var.get()),
            "sound": self.sound_var.get(),
        }
        if self.opts["sound"]:
            sfx("start")
        self.running.set()
        self.btn.config(text=self._btn_label(True), bg=BRICK_RUN)
        threading.Thread(target=self.worker, daemon=True).start()

    def worker(self):
        try:
            while self.running.is_set():
                self.solve_once()
                if not self.opts["loop"]:
                    break
                end = time.time() + self.opts["delay"]
                while time.time() < end and self.running.is_set():
                    time.sleep(0.1)
        except Exception as e:
            self.log(f"Error: {e}")
        finally:
            self.running.clear()
            self.q.put(("done", None))

    def show_stats(self):
        win = tk.Toplevel(self.root)
        win.title("Model stats")
        win.configure(bg=BG)
        win.attributes("-topmost", True)
        box = tk.Text(
            win, width=72, height=16, bg=CARD2, fg=TEXT, relief="flat",
            font=(FONTS["mono"], 10),
        )
        box.pack(padx=12, pady=12)
        box.insert("end", stats_text())
        box.config(state="disabled")

    def _solve_text(self, prov, model, key, tx_future, img):
        text = None
        if tx_future is not None:
            try:
                text = tx_future.result(timeout=20)
            except Exception:
                text = None
        if not text:
            text = ocr_fallback(img)
        if not text:
            raise RuntimeError(f"{prov}/{model}: no question text (needs vision/OCR)")
        return call_llm(
            prov, key, model, [{"role": "user", "content": f"{text_prompt(text)}\n\n{text}"}]
        )

    def _hide_and_grab(self, region=None):
        ev = threading.Event()

        def _hide():
            try:
                self.root.attributes("-alpha", 0.0)
                self.root.update_idletasks()
            finally:
                ev.set()

        self.root.after(0, _hide)
        ev.wait(0.5)
        time.sleep(0.06)
        try:
            return grab(region)
        finally:
            self.root.after(0, lambda: self.root.attributes("-alpha", 1.0))

    def solve_once(self):
        o = self.opts
        keys = o["keys"]
        sel = MODELS[o["model"]]
        img = self._hide_and_grab(o["region"])
        self._img_hash = hashlib.md5(img.tobytes()).hexdigest()
        hit = self._cache.get(self._img_hash)
        if hit and o["mode"] != MODES[2] and time.time() - hit["t"] < 600:
            self.q.put(("answer", hit["winner"]))
            self.q.put(("status", "Done." + hit["note"] + " · from cache (same screen)"))
            self.last = {"final": hit["winner"], "answers": hit["answers"], "latency": {}, "mode": o["mode"],
                         "t": time.strftime("%Y-%m-%d %H:%M:%S"), "secs": 0}
            if o["sound"]:
                sfx("ok")
            return
        ol = self.ollama_target()
        if sel is not None and sel[0] == "ollama":
            sel = ol
            if sel is None:
                self.log("Ollama is not running or has no model (open Ollama, run: ollama pull llava).")
            targets = [sel] if sel else []
        elif sel is None:
            targets = ALL_TARGETS + ([ol] if ol else [])
        else:
            targets = [sel]

        now = time.time()
        usable = []
        for prov, model, kind in targets:
            name = f"{prov}/{model}"
            if not keys.get(prov):
                continue
            if self.cooldown.get(name, 0) > now:
                if sel is not None:
                    self.log(f"{name}: rate limited, skipping (~{int(self.cooldown[name] - now)}s left)")
                continue
            if kind == "text" and not HAS_OCR:
                continue
            usable.append((prov, model, kind))

        if sel is None:
            main = [t for t in usable if f"{t[0]}/{t[1]}" not in BACKUP]
            if len(main) >= 2:
                usable = main
            elif usable != main:
                self.log("Main models unavailable, using backup models/Ollama...")

        if not usable:
            self.q.put(("answer", "—"))
            self.q.put(("status", "No model is available right now."))
            self.log("All models are missing keys, offline or rate limited.")
            if o["sound"]:
                sfx("fail")
            self.running.clear()
            return

        pool = ThreadPoolExecutor(max_workers=8)
        jobs = []
        fut_name = {}
        t_run = time.time()

        def submit(prov, model, content):
            f = pool.submit(
                call_llm, prov, keys[prov], model, [{"role": "user", "content": content}]
            )
            fut_name[f] = f"{prov}/{model}"
            jobs.append(f)

        vision = [t for t in usable if t[2] == "vision"]
        texts = [t for t in usable if t[2] == "text"]
        cloud_vision = [t for t in vision if t[0] != "ollama"]
        b64 = None
        if vision:
            b64 = to_b64(img)
            b64_small = to_b64(img, 1024, 0)
            for prov, model, _ in vision:
                data = b64_small if prov == "ollama" else b64
                submit(prov, model, [
                    {"type": "text", "text": VISION_PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}},
                ])

        tx_future = None
        if texts or (vision and o["mode"] != MODES[0]):
            if vision:
                def _rank(t):
                    if t[0] == "gemini" and "3.5" not in t[1]:
                        return 0
                    return 1 if t[0] == "groq" else (2 if t[0] == "gemini" else 3)

                tx_list = sorted(cloud_vision, key=_rank) or vision
                tx_b64 = b64 if cloud_vision else b64_small
                tx_future = pool.submit(transcribe, keys, tx_list, tx_b64)

        if texts:
            for prov, model, _ in texts:
                f = pool.submit(self._solve_text, prov, model, keys[prov], tx_future, img)
                fut_name[f] = f"{prov}/{model}"
                jobs.append(f)

        race = o["mode"] == MODES[0]
        strict = o["mode"] == MODES[2]
        agree_n = 0
        answers, winner, note = [], None, ""
        counts = Counter()
        early_top = None
        launched = {f"{p}/{m}" for p, m, _ in usable}
        pending = set(launched)
        score_now = Counter()
        providers_for = {}
        raw, lat = {}, {}

        self.q.put(("answer", "…"))
        self.q.put(("status", "Asking AI..."))

        has_local = any(t[0] == "ollama" for t in usable)
        for fut in iter_done(
            jobs,
            STRICT_DEADLINE if strict else (60 if has_local else HARD_DEADLINE),
            stop_when=lambda: bool(answers) and time.time() - t_run > (STRICT_DEADLINE if strict else HARD_DEADLINE),
        ):
            pending.discard(fut_name.get(fut))
            try:
                name, ans, dt = fut.result()
            except RateLimited as e:
                self.cooldown[e.name] = time.time() + e.wait
                self.log(f"[paused] {e}")
                continue
            except Exception as e:
                self.log(f"[error] {e}")
                continue

            raw[name] = ans
            lat[name] = round(dt, 2)

            if not valid_answer(ans):
                self.log(f"[skipped] {name} -> {ans[:55]}...")
                continue

            self.log(f"{name:<34} -> {ans}  ({dt:.2f}s)")
            answers.append((name, ans))
            if race:
                winner = ans
                break

            opts_now = (
                parse_options(tx_future.result())
                if tx_future is not None
                and tx_future.done()
                and not tx_future.exception()
                and tx_future.result()
                else {}
            )
            k = vote_key(ans, opts_now)
            weak = name.split("/")[0] in WEAK_PROVIDERS
            if not weak:
                counts[k] += 1
                providers_for.setdefault(k, set()).add(name.split("/")[0])
            else:
                providers_for.setdefault(k, set())
            score_now[k] += wt(name)

            slow = time.time() - t_run > 6.0
            strong_ok = STRONG not in pending or slow
            indep_ok = len(providers_for[k]) >= 2 or (slow and counts[k] >= EARLY_STOP_AGREE)
            if not strict and counts[k] >= EARLY_STOP_AGREE and indep_ok and strong_ok:
                early_top = k
                self.log(f"-> {EARLY_STOP_AGREE} models chose '{k}', stopping early!")
                break

            ranked = score_now.most_common(2)
            lead = ranked[0][1]
            second = ranked[1][1] if len(ranked) > 1 else 0.0
            remaining = sum(wt(n) for n in pending if not n.startswith("ollama/") and n.split("/")[0] not in WEAK_PROVIDERS)
            if (
                not strict
                and len(answers) >= 2
                and lead > second + remaining
                and (len(providers_for.get(ranked[0][0], ())) >= 2 or slow)
                and (STRONG not in pending or slow)
            ):
                early_top = ranked[0][0]
                self.log(
                    f"-> Outcome decided ('{early_top}' leads {lead:g} to {second:g}, "
                    f"{remaining:g} points still pending), stopping early!"
                )
                break

        pool.shutdown(wait=False, cancel_futures=True)

        if not race and answers:
            opt_ans = [(n, a) for n, a in answers if OPTION_RE.match(a)]
            free_ans = [(n, a) for n, a in answers if not OPTION_RE.match(a)]
            if opt_ans and sum(wt(n) for n, _ in opt_ans) >= sum(wt(n) for n, _ in free_ans):
                answers = opt_ans
            opts = {}
            if tx_future is not None:
                try:
                    opts = parse_options(tx_future.result(timeout=3))
                except Exception:
                    opts = {}
            fixed = False
            score = Counter()
            keyed = []
            for n, a in answers:
                idx, content, changed = resolve_answer(a, opts)
                if changed:
                    fixed = True
                k = vote_key(a, opts)
                keyed.append((n, a, k))
                score[k] += wt(n)

            two = score.most_common(2)
            if (
                opts and len(two) == 2 and two[0][1] - two[1][1] < 1.2
                and keys.get("groq") and self.cooldown.get(STRONG, 0) <= time.time()
            ):
                try:
                    tx_text = tx_future.result(timeout=0.1) if tx_future is not None else None
                except Exception:
                    tx_text = None
                if tx_text:
                    self.q.put(("status", "Close vote, verifying each choice..."))
                    try:
                        _n, vans, _dt = call_llm(
                            "groq", keys["groq"], STRONG.split("/", 1)[1],
                            [{"role": "user", "content": text_prompt(tx_text) + "\nCheck EVERY choice one by one "
                              "(rule out wrong ones), then pick the single correct answer.\n\n" + tx_text}],
                        )
                        if valid_answer(vans) and OPTION_RE.match(vans):
                            self.log(f"[verify] {STRONG} -> {vans}")
                            kv = vote_key(vans, opts)
                            score[kv] += WEIGHTS["groq/openai/gpt-oss-120b#verify"]
                            keyed.append(("groq/openai/gpt-oss-120b#verify", vans, kv))
                            raw["groq/openai/gpt-oss-120b#verify"] = vans
                    except Exception as e:
                        self.log(f"[verify error] {e}")
            top = early_top if (early_top and early_top in score and not (two and len(two) == 2 and two[0][1] - two[1][1] < 1.2)) else score.most_common(1)[0][0]
            by_weight = sorted(keyed, key=lambda x: (-wt(x[0]), -len(x[1])))
            winner = next(a for n, a, k in by_weight if k == top)
            agree = sum(1 for n, a, k in keyed if k == top)

            if opts and top.isdigit() and int(top) in opts:
                winner = f"{top}) {opts[int(top)]}"

            agree_n = agree
            note = f" ({agree}/{len(keyed)} models agree)"
            if opts and top.isdigit():
                note += f" · choice #{top} from the top" + (", number corrected" if fixed else "")
            elif not opts:
                note += " · no transcript, choice number counted by the models"
            self.log("Votes: " + ", ".join(f"{k}={v:g}" for k, v in score.most_common()))

        if not winner:
            self.q.put(("answer", "—"))
            self.q.put(("status", "No answer (see the log below)."))
            if o["sound"]:
                sfx("fail")
            return

        rec = {
            "t": time.strftime("%Y-%m-%d %H:%M:%S"),
            "secs": round(time.time() - t_run, 2),
            "mode": o["mode"],
            "final": winner,
            "answers": raw,
            "latency": lat,
        }
        log_history(rec)
        self.last = rec
        if not race and agree_n >= 2:
            self._cache[self._img_hash] = {"t": time.time(), "winner": winner, "note": note, "answers": raw}
        self.q.put(("answer", winner))
        self.q.put(("status", "Done." + note))
        if o["sound"]:
            sfx("ok")


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
