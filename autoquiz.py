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
import unicodedata
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from difflib import SequenceMatcher
from tkinter import font as tkfont
from tkinter import ttk
from typing import NamedTuple, Optional

import keyboard
import mss
import requests
from PIL import Image, ImageChops, ImageTk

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
ACCURATE_DEADLINE = 20  # the question is read twice before text models start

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


# local models that read screen text well (best first), and models that often misread it
OLLAMA_GOOD_READERS = ("qwen3-vl", "qwen2.5vl", "qwen2-vl", "gemma3", "llama4", "mistral-small3", "minicpm-v")
OLLAMA_WEAK_READERS = ("llava", "bakllava", "moondream")


OLLAMA_TEXT_ONLY = ("gemma3:1b", "gemma3:270m", "gemma3n")  # match a vision hint but cannot see images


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


def is_weak(name):
    """Models whose agreement alone should not settle a question."""
    provider, _, model = name.partition("/")
    return provider in WEAK_PROVIDERS or (
        provider == "ollama" and any(h in model.lower() for h in OLLAMA_WEAK_READERS)
    )


def wt(name):
    if name in WEIGHTS_LOCAL:
        return WEIGHTS_LOCAL[name]
    default = (0.3 if is_weak(name) else 0.6) if name.startswith("ollama/") else 1.0
    return WEIGHTS.get(name, default) * DYN_MULT.get(name, 1.0)


BACKUP = {
    "openrouter/openrouter/free",
    "openrouter/google/gemma-3-27b-it:free",
}

# ============================
# UNIVERSAL PROMPTS - ANY SUBJECT
# ============================

NOTATION_RULES = (
    "Math notation: never flatten or simplify a formula. Keep exponents and subscripts (x^2, a_1 or x², a₁), "
    "fractions with their grouping (\\frac{a+b}{c} or (a+b)/c), roots, bars, hats, vectors, primes, negations, "
    "and the case of every letter (Σ is not σ, O is not o). "
    "Write each formula or matrix on ONE line. "
)

READING_RULES = (
    "Read slowly and exactly before you answer. Use only the question, its tables, code, figures and choices; "
    "ignore browser bars, menus, the taskbar, ads, timers and other windows. "
    "If several questions are visible, take only the first one that is fully visible with all its choices. "
    "Choices are numbered row by row (left to right, then top to bottom). "
    "A choice that is already selected, ticked or highlighted is NOT a hint. "
    "Look twice at negations (NOT, EXCEPT, FALSE, KHÔNG, SAI, NGOẠI TRỪ) and at look-alike characters "
    "(0/O, 1/l/I, ≤/<, ∧/∨, ∪/∩, ⊂/⊆, σ/π, minus signs, decimal commas, exponents, subscripts, Vietnamese accents). "
)

VISION_PROMPT = (
    "There is a question on the screen. "
    + READING_RULES + NOTATION_RULES +
    "If there is a data table: check every row carefully before choosing. "
    "Reply with EXACTLY ONE LINE and nothing else.\n"
    "Multiple choice (numbers 1, 2, 3, 4... match A, B, C, D...): 'ANSWER: Number) Exact_text_of_the_choice', "
    "for example 'ANSWER: 3) Tokyo' or 'ANSWER: 2) H₂O'.\n"
    "Open or fill-in-the-blank question: 'ANSWER: your short answer'.\n"
    "KEEP all math symbols, LaTeX, formulas and codes unchanged, in the question's original language."
)

TEXT_PROMPT_HEAD = (
    "Solve the multiple-choice or open question below:\n"
    "- Look twice at negations (NOT, EXCEPT, FALSE, KHÔNG, SAI, NGOẠI TRỪ).\n"
    "- If there are choices 1, 2, 3, 4 (or A, B, C, D): pick the correct one by its position (1, 2, 3, 4) "
    "and reply with EXACTLY ONE LINE in the format: 'ANSWER: Number) Exact_text_of_the_answer'.\n"
    "- Keep symbols, formulas and codes exactly as written in the choices, in the question's original language, "
    "each formula on one line.\n"
    "- If it is a short-answer question: reply 'ANSWER: your short answer'.\n"
    "- For calculations: work carefully step by step before choosing.\n"
    "- For questions with data tables: check every row before choosing.\n"
    "- The text was copied from a screen: [?] marks an unreadable character, [FIGURE] a picture only described.\n"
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
    "numbered 1), 2), 3), 4) row by row (left to right, then top to bottom), "
    "even if the screen shows only radio buttons without numbers or letters. "
    "Copy character by character: never correct, translate, shorten or complete anything. "
    "If a character cannot be read, write [?] instead of guessing. "
    "Ignore browser bars, menus, the taskbar, ads, timers and other windows. "
    "If several questions are visible, transcribe only the first one that is fully visible with all its choices. "
    "Do not mark which choice is selected or highlighted. "
    "Keep every math symbol (σ, Π, ⋈, ∧, ≥, ∫, Σ, √, ∞, ≤, ≠, ∈, ⊂, ∀, ∃, α, β, γ, δ, ε, θ, λ, μ, π, ρ, φ, ω...), "
    "keep all LaTeX formulas (\\frac, \\sqrt, ^, _, \\cdot...), "
    "keep codes, source code and subscripts. "
    + NOTATION_RULES +
    "If the question depends on a picture, diagram or chart: put [FIGURE] on its own line and describe it. "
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
    # write to a temp file first so a crash never leaves a half-written config (lost API keys)
    tmp = CONFIG_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    os.replace(tmp, CONFIG_FILE)


def crop_quiz_region(img, pad=28, tol=12):
    """Trim only the plain margins around the content. Brightness never decides what is content,
    so grey or coloured text (typical in dark themes) cannot be cut off."""
    try:
        rgb = img.convert("RGB")
        w, h = rgb.size
        corners = [rgb.getpixel(p) for p in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1))]
        background, count = Counter(corners).most_common(1)[0]
        if count < 2:
            return img
        r, g, b = ImageChops.difference(rgb, Image.new("RGB", rgb.size, background)).split()
        differs = ImageChops.lighter(ImageChops.lighter(r, g), b).point(lambda p: 255 if p > tol else 0)
        bbox = differs.getbbox()
        if bbox:
            area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
            if 0.01 * w * h < area < 0.92 * w * h:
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


MAX_IMAGE_CHARS = 3_800_000  # base64 length of one image, small enough for every provider


def to_data_url(img, maxw=2000, minw=1400, limit=MAX_IMAGE_CHARS):
    """Image -> data: URL. PNG keeps every pixel (JPEG smears small and coloured text);
    only an image too big for the APIs falls back to JPEG."""
    if minw and img.width < minw:
        k = min(minw / img.width, 3)
        img = img.resize((int(img.width * k), int(img.height * k)), Image.LANCZOS)
    if img.width > maxw:
        img = img.resize((maxw, int(img.height * maxw / img.width)), Image.LANCZOS)
    img = img.convert("RGB")

    def encode(fmt, **options):
        buf = io.BytesIO()
        img.save(buf, format=fmt, **options)
        return f"data:image/{fmt.lower()};base64,{base64.b64encode(buf.getvalue()).decode()}"

    url = encode("PNG")
    while len(url) > limit and img.width > 200:
        url = encode("JPEG", quality=92, subsampling=0)  # subsampling=0: coloured edges stay sharp
        if len(url) > limit:
            img = img.resize((int(img.width * 0.85), int(img.height * 0.85)), Image.LANCZOS)
    return url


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


# ============================
# MATH TEXT (Unicode + LaTeX)
# math_key() and friends are used ONLY to compare texts. Displayed and copied answers are never rewritten.
# ============================
_LATEX_WORDS = (
    "alpha α beta β gamma γ delta δ epsilon ε varepsilon ε zeta ζ eta η theta θ vartheta θ iota ι kappa κ "
    "lambda λ mu μ nu ν xi ξ pi π rho ρ varrho ρ sigma σ tau τ upsilon υ phi φ varphi φ chi χ psi ψ omega ω "
    "Gamma Γ Delta Δ Theta Θ Lambda Λ Xi Ξ Pi Π Sigma Σ Upsilon Υ Phi Φ Psi Ψ Omega Ω "
    "le ≤ leq ≤ leqslant ≤ ge ≥ geq ≥ geqslant ≥ ne ≠ neq ≠ approx ≈ equiv ≡ sim ∼ "
    "times × cdot · div ÷ pm ± mp ∓ ast * star ⋆ circ ∘ bullet · oplus ⊕ otimes ⊗ "
    "infty ∞ sum Σ prod Π int ∫ oint ∮ partial ∂ nabla ∇ "
    "in ∈ notin ∉ ni ∋ subset ⊂ subseteq ⊆ supset ⊃ supseteq ⊇ cup ∪ cap ∩ setminus ∖ emptyset ∅ varnothing ∅ "
    "forall ∀ exists ∃ nexists ∄ neg ¬ lnot ¬ land ∧ wedge ∧ lor ∨ vee ∨ "
    "to → rightarrow → longrightarrow → leftarrow ← gets ← leftrightarrow ↔ mapsto ↦ "
    "Rightarrow ⇒ implies ⇒ Longrightarrow ⇒ Leftarrow ⇐ Leftrightarrow ⇔ iff ⇔ "
    "bowtie ⋈ Join ⋈ ltimes ⋉ rtimes ⋊ perp ⊥ bot ⊥ top ⊤ parallel ∥ mid | vert | Vert ‖ "
    "angle ∠ triangle △ ldots … cdots … dots … prime ' ell ℓ hbar ℏ degree °"
).split()
LATEX_SYMBOLS = dict(zip(_LATEX_WORDS[::2], _LATEX_WORDS[1::2]))
_LATEX_IGNORED = set("left right big Big bigg Bigg displaystyle textstyle limits nolimits quad qquad".split())
_LATEX_WRAPPERS = set(
    "text textrm textbf textit texttt mathrm mathbf mathit mathsf mathtt mathcal boldsymbol operatorname mbox boxed"
    .split()
)
_LATEX_FUNCS = set(
    "sin cos tan cot sec csc arcsin arccos arctan sinh cosh tanh log ln lg exp lim max min sup inf det dim ker "
    "gcd deg arg Pr mod".split()
)
_LATEX_ACCENTS = {
    "bar": "\u0304", "overline": "\u0304", "hat": "\u0302", "widehat": "\u0302", "tilde": "\u0303",
    "widetilde": "\u0303", "vec": "\u20d7", "overrightarrow": "\u20d7", "dot": "\u0307", "ddot": "\u0308",
}
_BLACKBOARD = {"R": "ℝ", "N": "ℕ", "Z": "ℤ", "Q": "ℚ", "C": "ℂ"}
_CHAR_MAP = str.maketrans({
    "−": "-", "‒": "-", "–": "-", "∗": "*", "⋅": "·", "∙": "·", "∑": "Σ", "∏": "Π", "ϵ": "ε", "ϕ": "φ",
    "ϑ": "θ", "µ": "μ", "⩽": "≤", "⩾": "≥", "′": "'", "’": "'", "‘": "'", "“": '"', "”": '"', "\u0305": "\u0304",
})
_SUP = "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ"
_SUB = "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₙᵢⱼₓₖₘ"
_SUP_MAP = str.maketrans(_SUP, "0123456789+-=()ni")
_SUB_MAP = str.maketrans(_SUB, "0123456789+-=()nijxkm")
_LATEX_CMD = re.compile(r"\\([A-Za-z]+)")
_LATEXY = re.compile(r"\\[A-Za-z]{2,}|\^|_\{|^[\^_]\w{1,3}$")
# what must match exactly before two texts can be "the same": numbers, operators, Greek, lone letters, accents
_SIGNIFICANT = re.compile(
    r"\d+(?:[.,]\d+)?|[Α-ω]|[\[\]{}⟨⟩]|(?<![^\W\d_])[IVX]{2,}(?![^\W\d_])|(?<![^\W\d_])[A-Za-z](?![^\W\d_])|[\u0300-\u036f\u20d7]|"
    r"[=<>≤≥≠≈≡∼+\-*/×÷·±∓^!~&|%°'√∛∜∫∮∂∇∞∈∉∋⊂⊆⊃⊇∪∩∖∅∀∃∄¬∧∨→←↔↦⇒⇐⇔⋈⋉⋊⊥⊤∥‖∘⊕⊗⋆ℝℕℤℚℂ]"
)
_TITLE_WORD = re.compile(r"(?<![\\\w])[A-Za-zÀ-ÖØ-öø-ɏḀ-ỿ]{2,}(?!\w)")


def strip_markdown(line):
    """Remove bold/italic/code wrappers without eating real symbols (A*, *p, x**2)."""
    line = (line or "").strip()
    line = re.sub(r"^\*\*([^*]{1,20}?)\*\*(?=\s|$)", r"\1", line)  # "**3)** x", "**Answer:** x"
    while True:
        m = re.fullmatch(
            r"\*\*(?=\S)((?:(?!\*\*).)+)(?<=\S)\*\*|`([^`]+)`|\*(?=[^\s*])([^*]+)(?<=[^\s*])\*", line
        )
        if not m:
            return line
        line = next(g for g in m.groups() if g is not None).strip()


def join_math_lines(text, max_lines=12):
    """Put each multi-line formula ($$, \\[ \\], \\begin..\\end), and a bare 'n)' with its formula, on ONE line."""
    def count(pattern, part):
        return len(re.findall(pattern, part))

    def still_open(part):
        return (
            count(r"(?<!\\)\$\$", part) % 2 == 1
            or count(r"(?<!\\)\\\[", part) > count(r"(?<!\\)\\\]", part)
            or count(r"\\begin\{", part) > count(r"\\end\{", part)
        )

    lines = (text or "").splitlines()
    out, i = [], 0
    while i < len(lines):
        cur = lines[i]
        i += 1
        if re.fullmatch(r"\s*(?:\*\*)?\(?[1-6A-F][\)\.:](?:\*\*)?\s*", cur):
            j = i
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and not re.match(r"\s*(?:\*\*)?\(?[1-6A-F][\)\.:](?:\s|\*|$)", lines[j]):
                cur, i = f"{cur.rstrip()} {lines[j].strip()}", j + 1
        if still_open(cur):
            joined, j = cur, i
            while j < len(lines) and j - i < max_lines and still_open(joined):
                joined = f"{joined} {lines[j].strip()}"
                j += 1
            if not still_open(joined):  # a stray "$$" that never closes is left alone
                cur, i = joined, j
        out.append(cur)
    return "\n".join(out)


def _read_arg(s, i):
    """LaTeX argument at s[i]: a {balanced group}, a \\command or one character -> (argument, next index)."""
    while i < len(s) and s[i] == " ":
        i += 1
    if i >= len(s):
        return "", i
    if s[i] == "{":
        depth = 0
        for j in range(i, len(s)):
            if s[j] in "{}" and s[j - 1:j] != "\\":
                depth += 1 if s[j] == "{" else -1
                if depth == 0:
                    return s[i + 1:j], j + 1
        return s[i + 1:], len(s)
    m = _LATEX_CMD.match(s, i)
    return (m.group(), m.end()) if m else (s[i], i + 1)


def _latex(s):
    """Rewrite LaTeX commands to one Unicode / plain spelling."""
    out, i = [], 0
    while i < len(s):
        c = s[i]
        if c in "^_" and s[i + 1:i + 2] == "{":
            arg, i = _read_arg(s, i + 1)
            a = _latex(arg).strip()
            out.append(c + (a if len(a) == 1 else f"({a})"))  # x^{2y} stays different from x^{2}y
            continue
        if c != "\\":
            out.append(c)
            i += 1
            continue
        m = _LATEX_CMD.match(s, i)
        if not m:
            nxt = s[i + 1:i + 2]
            if nxt and nxt in "{}%$#&_":
                out.append(nxt)
            elif nxt and nxt in ",;:! ":
                out.append(" ")
            else:
                out.append("\\" + nxt)
            i += 2
            continue
        name, i = m.group(1), m.end()
        if name in LATEX_SYMBOLS:
            out.append(LATEX_SYMBOLS[name])
        elif name in _LATEX_IGNORED:
            out.append(" ")
        elif name in _LATEX_FUNCS:
            out.append(name)
        elif name in _LATEX_WRAPPERS:
            arg, i = _read_arg(s, i)
            out.append(_latex(arg))
        elif name == "mathbb":
            arg, i = _read_arg(s, i)
            out.append(_BLACKBOARD.get(arg, arg))
        elif name in _LATEX_ACCENTS:
            arg, i = _read_arg(s, i)
            a = _latex(arg).strip()
            out.append(a + _LATEX_ACCENTS[name] if len(a) == 1 else f"{_LATEX_ACCENTS[name]}({a})")
        elif name in ("frac", "dfrac", "tfrac", "cfrac"):
            num, i = _read_arg(s, i)
            den, i = _read_arg(s, i)
            n, d = _latex(num).strip(), _latex(den).strip()
            n = n if re.fullmatch(r"-?[\w.^]+", n) else f"({n})"
            d = d if re.fullmatch(r"(?:\d+(?:\.\d+)?|[^\W\d_])(?:\^\w+)?", d) else f"({d})"
            frac = f"{n}/{d}"
            before = "".join(out)[-1:]
            if before.isalnum() or before == "/" or s[i:].lstrip().startswith("^"):
                frac = f"({frac})"  # mixed number 2\frac13 is not 21/3
            out.append(frac)
        elif name == "binom":
            top, i = _read_arg(s, i)
            low, i = _read_arg(s, i)
            out.append(f"binom({_latex(top)},{_latex(low)})")
        elif name == "sqrt":
            degree = None
            opt = re.match(r"\s*\[([^\]]*)\]", s[i:])
            if opt:
                degree, i = opt.group(1).strip(), i + opt.end()
            arg, i = _read_arg(s, i)
            a = _latex(arg).strip()
            a = a if re.fullmatch(r"\d+|\S", a) else f"({a})"
            out.append(({None: "√", "2": "√", "3": "∛", "4": "∜"}.get(degree) or f"root[{degree}]") + a)
        else:
            out.append("\\" + name)  # unknown (also "\n" in code): keep as written
    return "".join(out)


def _strip_math_delims(s):
    """Drop $..$, $$..$$, \\(..\\), \\[..\\] around formulas, but keep PHP/shell '$x' and regex '\\['."""
    s = re.sub(r"\$\$(.+?)\$\$", r"\1", s.strip(), flags=re.S)

    def bracketed(m):
        whole = m.start() == 0 and m.end() == len(m.string)
        return m.group(1) if whole or _LATEXY.search(m.group(1)) else m.group(0)

    s = re.sub(r"\\\((.+?)\\\)", bracketed, s, flags=re.S)
    s = re.sub(r"\\\[(.+?)\\\]", bracketed, s, flags=re.S)

    def inline(m):
        body = m.group(1)
        before = m.string[max(0, m.start() - 1):m.start()]
        after = m.string[m.end():m.end() + 1]
        tight = body == body.strip() and not (before.isalnum() or after.isalnum())
        return body if tight or _LATEXY.search(body) else m.group(0)

    return re.sub(r"(?<![\\$])\$(?!\$)([^$]+?)(?<![\\$])\$(?!\$)", inline, s)


def _compat_char(m):
    out = unicodedata.normalize("NFKC", m.group()).replace("⁄", "/")
    if "/" in out and m.string[max(0, m.start() - 1):m.start()].isdigit():
        return f"({out})"
    return out


@functools.lru_cache(maxsize=2048)
def math_key(s):
    """One canonical spelling, so "$\\frac{1}{2}$", "½" and "1/2" compare equal. Case is preserved."""
    s = unicodedata.normalize("NFC", s or "")  # composed vs decomposed Vietnamese
    s = _strip_math_delims(s)
    s = re.sub("[\U0001D400-\U0001D7FF¼-¾⅐-⅞]", _compat_char, s)  # 𝑥 -> x, ½ -> 1/2 (never touch ² here)
    s = s.translate(_CHAR_MAP)
    s = re.sub(f"[{_SUP}]+", lambda m: "^{" + m.group().translate(_SUP_MAP) + "}", s)
    s = re.sub(f"[{_SUB}]+", lambda m: "_{" + m.group().translate(_SUB_MAP) + "}", s)
    s = re.sub(r"\^\s*(?:\{\s*\\circ\s*\}|\\circ(?![A-Za-z]))", "°", s)
    s = s.replace("\\not\\in", "∉").replace("\\not=", "≠")
    s = _latex(s)
    for ascii_op, symbol in (("<=>", "⇔"), ("<->", "↔"), ("<=", "≤"), (">=", "≥"),
                             ("!=", "≠"), ("->", "→"), ("=>", "⇒")):
        s = s.replace(ascii_op, symbol)
    s = re.sub(r"([\^_])(-\d+|\d{2,})", r"\1(\2)", s)           # x^10 == x^{10}
    s = re.sub(r"([\^_])\((\w)\)", r"\1\2", s)                  # x^(2) == x^2
    s = re.sub(r"_\((\w+)\)", r"_\1", s)                         # σ_{age} == σ_age
    s = re.sub(r"([√∛∜])\((\d+|[^\W\d_])\)", r"\1\2", s)        # √(2) == √2
    s = re.sub(r"(?<![\w)\]}])\(([\w.^]+)\)/", r"\1/", s)       # (2x)/3 == 2x/3
    s = re.sub(r"/\((\d+|[^\W\d_](?:\^\w+)?)\)(?![\^!])", r"/\1", s)  # 1/(2) == 1/2
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s)).strip()


def _squash(s):
    return re.sub(r"\s+", "", s).rstrip(".;")


def norm_text(s):
    """Case-sensitive comparison form (Σ≠σ, O(n)≠o(n))."""
    return _squash(math_key(strip_markdown(clean_display_text(s))))


def signature(s):
    k = math_key(strip_markdown(s or "")).rstrip(".;")
    k = re.sub(r"(?<![\w\\])[Aa] (?=[a-zà-ỹ]{3,})", " ", k)  # the article in "a table" is not a variable
    k = re.sub(r"(?<=[^\W\d_]{2})[-'](?=[^\W\d_])", " ", k)  # hyphen / apostrophe inside a word
    return tuple(_SIGNIFICANT.findall(k))


def loose_key(s):
    """norm_text that also ignores letter case where case cannot change the meaning."""
    spaced = math_key(strip_markdown(clean_display_text(s)))
    if signature(s):
        spaced = _TITLE_WORD.sub(lambda m: m.group().lower() if m.group().istitle() else m.group(), spaced)
    else:
        spaced = spaced.casefold()
    return _squash(spaced)


# Anchored at the START of a reply: a question or choice that merely contains "cannot" / "không thể" is not a refusal.
REFUSAL = re.compile(
    r"""^[\W_]*(?:
        cannot[\W_]*$ |
        (?:i['’]?m|i\s+am)\s+(?:sorry|unable|not\s+able) | sorry\b | unfortunately,?\s+i\b | as\s+an\s+ai\b |
        i\s+(?:cannot|can['’]t|can\s+not|don['’]t\s+see|do\s+not\s+see) |
        (?:unable|cannot|can['’]t)\s+(?:to\s+)?(?:determine|answer|see|read|view|solve|process|identify)\b |
        please\s+(?:provide|type|share|send|upload) |
        there\s+is\s+no\s+(?:question|image) | no\s+question\b |
        xin\s+lỗi | (?:tôi|mình)\s+không\s+(?:thể|thấy|xem|đọc) |
        không\s+thể\s+(?:xác\s+định|trả\s+lời|xem|đọc|giải) |
        vui\s+lòng\s+(?:cung\s+cấp|gửi|nhập) |
        không\s+(?:xem\s+được|có\s+nội\s+dung|có\s+câu\s+hỏi|thấy\s+câu\s+hỏi)
    )""",
    re.I | re.X,
)
# "3) x", "B. x", "(2) x" - but not "3.14", "-5", "D-latch" or "1 : 2"   (see match_head)
HEAD_RE = re.compile(
    r"^(?:[-•]\s+)?([\*\(\[#>\s]{0,3})([1-6A-Fa-f])(?:(\s*[\)\]]|\.(?=\s|$)|:(?=\s|$)|\s*-(?=\s))\s*(.*))?$"
)
# "Answer: B", "Đáp án đúng là 3" - uppercase only, and not the start of a formula such as 2^10 or C(5,2)
MARKED_RE = re.compile(
    r"(?i:đáp án|answer|option|choice|lựa chọn|position|number|vị trí)"
    r"(?i:\s+(?:đúng|chính xác|correct))?(?i:\s+(?:là|is))?(?i:\s+số)?"
    r"(?:\\\(|[\s:=\*\(\[\$\-]){0,4}([1-6A-F])"
    r"(?!\w|[.,]\d|[\(\[\^_!%°²³¹⁰⁴-⁹]|\s*[+*/=×·÷^<>≤≥]|\s*[-−]\s*[\d(])"
)
# a line that states the final answer: "ANSWER: 3) Tokyo", "Final answer: B", "Đáp án đúng là: C"
FINAL_RE = re.compile(
    r"^[>#\s\-•*]{0,4}(?:final\s+answer|answer|đáp\s+án(?:\s+(?:đúng|cuối\s+cùng))?)"
    r"(?:\s+(?:is|là))?\s*(?:\*\*)?\s*[:：]\s*(.*)$",
    re.I,
)
OPTION_RE = re.compile(r"^(?:Option\s*)?[1-6](?:\)|$)")
ANS_SPLIT = re.compile(r"^(?:Option\s*)?([1-6])(?:\)\s*(.*))?$", re.S)
OPT_LINE = re.compile(r"^\s*([1-6])\s*(\)|[\.\:](?=\s))\s*(.+?)\s*$")


def is_refusal(text):
    return bool(REFUSAL.match((text or "").strip()))


def valid_answer(ans):
    return bool(ans) and not is_refusal(clean_display_text(ans))


def match_head(line):
    """HEAD_RE match, unless the line is really a formula ("a - b", "e - 1", "(a)^2")."""
    m = HEAD_RE.match(line)
    if not m or not m.group(3):
        return m
    sep, rest = m.group(3).strip(), m.group(4)
    if sep == "-" and not (rest[:1].isupper() and rest[1:2].isalpha()):
        return None
    after = line[m.end(3):m.end(3) + 1]
    if "(" in m.group(1) and sep == ")" and after and after in "^_+-*/=<>·×÷(":
        return None
    return m


def boxed_answer(text):
    """The content of the last \\boxed{...} that reasoning models like to end with."""
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    content = _read_arg(text, i + len("\\boxed"))[0].strip()
    content = re.sub(r"^\\(?:text|textbf|mathrm|mathbf)\{([^{}]*)\}$", r"\1", content)
    if re.fullmatch(r"\(?[A-F]\)?", content):
        return f"Option {LETTER_TO_NUM[content.strip('()')]}"
    m = match_head(content)
    if m and m.group(4):
        idx = m.group(2).upper()
        return f"{LETTER_TO_NUM.get(idx, idx)}) {m.group(4).strip()}"
    return content or None


def strip_thinking(text):
    """Drop reasoning blocks, also unclosed ones: reasoning is not the answer."""
    return re.sub(r"<think>.*?(?:</think>|\Z)", "", text or "", flags=re.S).split("</think>")[-1].strip()


def parse_answer(text):
    t = join_math_lines(strip_thinking(text))
    lines = [strip_markdown(ln) for ln in t.splitlines() if not ln.strip().startswith("```")]
    lines = [ln for ln in lines if ln and ln not in ("**", "***", "---")]
    if not lines:
        return None
    # an explicit final-answer line wins over anything written before it
    finals = [(i, m.group(1)) for i, ln in enumerate(lines) if (m := FINAL_RE.match(ln))]
    if finals:
        i, stated = finals[-1]
        stated = strip_markdown(stated) or (lines[i + 1] if i + 1 < len(lines) else "")
        return parse_answer(stated) if stated else None
    first = clean_display_text(lines[0])
    if len(lines) > 1 and re.search(r"(?i:answer|result|đáp án|kết quả|\bis|\blà)\s*:$", first):
        first = lines[1]  # "The result is:" followed by the formula
    if is_refusal(first):
        return first[:120]

    def numbered(m):
        idx = m.group(2).upper()
        idx = LETTER_TO_NUM.get(idx, idx)
        rest = (m.group(4) or "").strip()
        return f"{idx}) {rest}" if rest else f"Option {idx}"

    # A reply that walks through the choices ("1) ... 2) ...") must not be read as "choice 1".
    heads = [(i, h) for i, ln in enumerate(lines) if (h := match_head(ln)) and h.group(4)]
    nums = [LETTER_TO_NUM.get(h.group(2).upper(), h.group(2)) for _i, h in heads]
    if nums[:2] == ["1", "2"]:  # the list starts the numbered lines, it does not follow an answer
        listed = [str(k) for k in range(1, len(nums))]
        if nums[:-1] == listed and nums[-1] in listed:  # one full list, then the chosen line again
            return numbered(heads[-1][1])
        for ln in reversed(lines[heads[0][0] + 1:]):
            said = None if match_head(ln) else MARKED_RE.search(ln)
            if said:
                return f"Option {LETTER_TO_NUM.get(said.group(1), said.group(1))}"
        return None  # it never says which one: no vote is better than a wrong vote

    m = match_head(first)
    if m:
        return numbered(m)
    lone = re.fullmatch(r"(?:\$|\\\()\s*([A-F])\s*(?:\$|\\\))\.?", first)  # "$B$"
    if lone:
        return f"Option {LETTER_TO_NUM[lone.group(1)]}"
    boxed = boxed_answer(t)
    if boxed:
        return boxed

    for ln in reversed(lines):
        m_line = match_head(ln)
        if m_line and m_line.group(4):
            return numbered(m_line)
        m2 = MARKED_RE.search(ln)
        if m2:
            idx = LETTER_TO_NUM.get(m2.group(1), m2.group(1))
            return f"Option {idx}"
    free = re.sub(r"^(?:answer|đáp án)\s*[:\-]\s*", "", first, flags=re.I)
    return free if len(free) <= 600 else free[:600] + "…"  # a cut formula is useless


def answer_key(ans):
    m = re.match(r"^(?:Option\s*)?([1-6])(?:\)|$)", ans or "")
    if m:
        return m.group(1)
    return loose_key(ans)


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


def call_llm(provider, key, model, messages, raw=False, min_timeout=0):
    body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": 1024}
    if "gpt-oss" in model:
        body["reasoning_effort"] = "high" if "120b" in model else "medium"
        body["max_tokens"] = 4000 if "120b" in model else 2048
    if provider == "gemini":
        del body["temperature"]  # Gemini 3.x: Google says to keep the default sampling settings
        body["reasoning_effort"] = "medium"
        body["max_tokens"] = 4096
    if raw:
        body["max_tokens"] = 4096 if provider == "gemini" else 3000
        if "reasoning_effort" in body:
            body["reasoning_effort"] = "low"

    if raw and provider == "gemini":
        body["reasoning_effort"] = "low" if "gemini-minimal" in EFFORT_BAD else "minimal"

    is_qwen = provider == "groq" and model.startswith("qwen/")
    if is_qwen:
        body["reasoning_format"] = "hidden"
        body["reasoning_effort"] = "none" if raw else QWEN_EFFORT
        body["temperature"] = 0 if raw else 0.6  # copying text must not be creative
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

    timeout_sec = max(timeout_sec, min_timeout)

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
    if r.status_code == 401:
        raise RateLimited(name, 600, "API key rejected (401), check Settings")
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
        if r.json().get("finish_reason") == "MAX_TOKENS":
            choice = {"finish_reason": "length"}
    else:
        choice = (r.json().get("choices") or [{}])[0]
        text = (choice.get("message") or {}).get("content") or ""

    if choice.get("finish_reason") == "length":  # half a transcript or half an answer misleads the vote
        raise RuntimeError(f"{name}: ran out of tokens, cut-off reply ignored")
    if raw:
        return name, strip_thinking(text), time.time() - t0
    if not (text or "").strip():
        raise RuntimeError(f"{name}: empty or blocked response")
    ans = parse_answer(text)
    if not ans:
        raise RuntimeError(f"{name}: no clear final answer in the reply")
    return name, ans, time.time() - t0


def parse_options(transcript):
    """Return the choices: the LAST consecutive 1, 2, 3... run, preferring the 'n)' style.
    A numbered question ("3. ...") or numbered statements above the choices are not choices."""
    runs, cur, sep = [], {}, ""

    def close():
        if len(cur) >= 2:
            runs.append((sep, cur))

    for line in join_math_lines(transcript).splitlines():
        m = OPT_LINE.match(strip_markdown(line))
        if not m:
            continue
        n, text = int(m.group(1)), clean_display_text(m.group(3))
        if n == 1:
            close()
            cur, sep = {1: text}, m.group(2)
        elif cur and n == len(cur) + 1 and m.group(2) == sep:
            cur[n] = text
    close()
    if not runs:
        return {}
    paren = [r for r in runs if r[0] == ")"]
    return (paren or runs)[-1][1]


def _list_ids(s):
    """'{SV01, SV02}' -> [1, 2]. Only for real lists of IDs, never for single values like 2.5 or x^2+1."""
    s = (s or "").strip()
    if s[:1] in ("(", "[") or s[-1:] in (")", "]"):  # (0,1) and [0,1] are intervals, not ID lists
        return None
    items = [x.strip() for x in re.split(r"[,;]", s.strip("{} ")) if x.strip()]
    if len(items) < 2:
        return None
    ms = [re.fullmatch(r"(?:[^\W\d_]+[_\-]?)?(\d+)", x) for x in items]
    return [int(m.group(1)) for m in ms] if all(ms) else None


def similarity_score(content, opt_text):
    t1, t2 = norm_text(content), norm_text(opt_text)
    if not t1 or not t2:
        return 0.0
    if t1 == t2:
        return 1.0
    f1, f2 = t1.casefold(), t2.casefold()
    ratio = 0.97 if f1 == f2 else SequenceMatcher(None, f1, f2).ratio()
    ids = _list_ids(math_key(content))
    if ids and ids == _list_ids(math_key(opt_text)):
        return max(ratio, 0.92)
    if signature(content) != signature(opt_text):
        return min(ratio, 0.89)  # looks alike but a number, operator or symbol differs
    return ratio


def resolve_answer(ans, opts):
    """-> (choice number or None, choice text, number_was_corrected)"""
    def matching(text):
        for key in (norm_text, loose_key):  # case-sensitive first
            want = key(text)
            hits = [i for i, t in (opts or {}).items() if want and key(t) == want]
            if hits:
                return hits
        return []

    m = ANS_SPLIT.match(ans or "")
    if not m:
        # free text ("Tokyo", "$\frac12$") that is literally one of the choices votes for that choice
        hits = matching(ans)
        if len(hits) == 1:
            return hits[0], opts[hits[0]], False
        return None, ans, False
    idx = int(m.group(1))
    content = (m.group(2) or "").strip()
    if not opts:
        return idx, content, False
    if not content:
        return idx, opts.get(idx, ""), False
    exact = matching(content)
    if exact:
        pick = idx if idx in exact else exact[0]
        return pick, opts[pick], pick != idx
    # Fuzzy: never move a vote to a choice whose numbers/operators/symbols differ.
    sig, ids = signature(content), _list_ids(math_key(content))
    scores = {
        i: similarity_score(content, t) for i, t in opts.items()
        if signature(t) == sig or (ids and ids == _list_ids(math_key(t)))
    }
    best = max(scores.values(), default=0.0)
    if best < 0.72:
        return idx, content, False
    near = [i for i, v in scores.items() if v >= best - 0.02]
    pick = idx if idx in near else max(near, key=lambda i: scores[i])
    return pick, opts[pick], pick != idx


def vote_key(ans, opts):
    idx = resolve_answer(ans, opts)[0]
    return str(idx) if idx is not None else answer_key(ans)


def tally(answers, opts, scale=None):
    """answers = [(model, answer)] -> ([(model, answer, key)], weighted score per key).
    Always recomputed from scratch so every vote is keyed against the same transcript."""
    keyed = [(n, a, vote_key(a, opts)) for n, a in answers]
    score = Counter()
    for n, _a, k in keyed:
        score[k] += wt(n) * (scale or {}).get(n, 1.0)
    return keyed, score


def early_stop(answers, opts, pending, slow, scale=None, readers=None):
    """Return (key, reason) when waiting longer is unlikely to change the result, else None."""
    if len(answers) < 2 or (STRONG in pending and not slow):
        return None
    scale = scale or {}
    keyed, score = tally(answers, opts, scale)
    ranked = score.most_common(2)
    top, lead = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    agreeing = [n for n, _a, k in keyed if k == top and not is_weak(n)]
    if readers and not any(n in readers for n in agreeing):
        return None  # at least one model that saw the picture itself must agree
    strong = [n.split("/")[0] for n in agreeing]
    independent = len(set(strong)) >= 2
    if len(strong) >= EARLY_STOP_AGREE and (independent or slow):
        return top, f"{len(strong)} models chose '{top}'"
    remaining = sum(
        wt(n) * scale.get(n, 1.0) for n in pending
        if not n.startswith("ollama/") and not is_weak(n)
    )
    if lead > second + remaining and (independent or slow):
        return top, f"'{top}' leads {lead:g} to {second:g}, {remaining:g} points still pending"
    return None


def iter_done(jobs, timeout):
    """Yield finished futures, plus None about every 0.2s so the caller can check stop conditions."""
    end = time.time() + timeout
    waiting = set(jobs)
    while waiting and time.time() < end:
        done, waiting = wait(waiting, timeout=0.2, return_when=FIRST_COMPLETED)
        yield from done
        yield None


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
        if loose_key(ca) == loose_key(cb):
            return True
        ids = _list_ids(math_key(ca))
        if ids and ids == _list_ids(math_key(cb)):
            return True
        return signature(ca) == signature(cb) and similarity_score(ca, cb) >= 0.9
    return answer_key(a) == answer_key(b)


def agrees(row, name):
    """Did this model vote for the final answer? Uses the stored vote keys when available."""
    keys = row.get("keys") or {}
    if name in keys and row.get("final_key") is not None:
        return keys[name] == row["final_key"]
    return same_answer((row.get("answers") or {}).get(name), row.get("final") or "")


def read_history():
    """Skip damaged lines instead of losing the whole history."""
    rows = []
    try:
        with open(HISTORY_FILE, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict):
                    rows.append(row)
    except OSError:
        pass
    return rows


def load_dynamic_weights(min_samples=8):
    DYN_MULT.clear()
    per = {}
    for r in read_history():
        if "correct" not in r:
            continue
        for name in r.get("answers", {}):
            if "#" in name or name in WEIGHTS_LOCAL:
                continue
            same = agrees(r, name)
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
    rows = read_history()
    if not rows:
        return "No data yet. Solve a few questions first."
    solved = [r for r in rows if "correct" not in r]
    labeled = [r for r in rows if "correct" in r]
    per = {}
    for r in solved:
        for name, ans in r.get("answers", {}).items():
            s = per.setdefault(name, {"n": 0, "agree": 0, "odd": 0, "lat": []})
            s["n"] += 1
            s["lat"].append(r.get("latency", {}).get(name, 0))
            if agrees(r, name):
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
        final_right += 1 if r["correct"] else 0
        for name in r.get("answers", {}):
            same = agrees(r, name)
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


class Reading(NamedTuple):
    text: str
    sure: Optional[bool]  # True: two models read the same; False: they differ; None: only one reading


# "Câu 5 (1 điểm):" / "Question 5." - one model may copy the label and another leave it out
_Q_LABEL = re.compile(
    r"(?im)^[\W_]*(?:câu(?:\s+hỏi)?|question|bài)\s*(?:số\s*)?\d+\s*(?:\([^)\n]*\))?\s*[:.)\-]*"
)
_NEGATIONS = re.compile(r"(?<!\w)(?:không|chưa|sai|ngoại trừ|trừ|not|except|false|incorrect|never|cannot)(?!\w)", re.I)
_FACTS = re.compile(
    r"\d+(?:[.,]\d+)?|[Α-ω]|[=<>≤≥≠≈≡+×÷^%°√∛∜∫∮∂∇∞∈∉∋⊂⊆⊃⊇∪∩∖∅∀∃∄¬∧∨→←↔↦⇒⇐⇔⋈⋉⋊⊥∘⊕⊗ℝℕℤℚℂ]|(?<![^\W\d_])-(?=\s?\d)"
)
_LAYOUT_WORDS = frozenset("table bảng figure hình diagram chart options choices".split())
_KEPT_LETTER = re.compile(r"(?m)^(\s*([1-6])\)\s+)\(?([A-F])[.)]\s+")  # "1) A. text": screen letter copied too


def _reading_facts(transcript):
    """What must not differ between two readings of one screen. Layout and math spelling are ignored."""
    t = _Q_LABEL.sub(" ", unicodedata.normalize("NFC", transcript).replace("[FIGURE]", " "))
    t = _KEPT_LETTER.sub(lambda m: m[1] if "ABCDEF".index(m[3]) == int(m[2]) - 1 else m[0], t)
    k = math_key(t)
    words = Counter(w for w in re.findall(r"[^\W_]+", k.casefold()) if w not in _LAYOUT_WORDS)
    return Counter(_FACTS.findall(k)), len(_NEGATIONS.findall(k)), words, parse_options(t)


def readings_agree(a, b):
    """Same numbers, symbols, negations and choices, and no word read two different ways."""
    facts_a, not_a, words_a, opts_a = _reading_facts(a)
    facts_b, not_b, words_b, opts_b = _reading_facts(b)
    if facts_a != facts_b or not_a != not_b or opts_a.keys() != opts_b.keys():
        return False
    if any(loose_key(opts_a[i]) != loose_key(opts_b[i]) for i in opts_a):
        return False
    only_a, only_b = words_a - words_b, words_b - words_a
    if only_a and only_b:
        return False
    # words present in just one copy: a heading is fine, a missing sentence is not
    longest = max(sum(words_a.values()), sum(words_b.values()))
    return sum((only_a + only_b).values()) <= min(5, max(2, 0.1 * longest))


def _more_complete(a, b):
    """a, b = (preference rank, text) of two agreeing copies -> the fuller text, else the preferred model's."""
    return max(a, b, key=lambda c: (sum(_reading_facts(c[1])[2].values()), -c[0]))[1]


def is_doubtful(reading):
    """The copied question may be wrong."""
    return reading is not None and (reading.sure is False or "[?]" in reading.text)


def _tx_one(keys, cand, image_url, cooldown):
    content = [
        {"type": "text", "text": TRANSCRIBE_PROMPT},
        {"type": "image_url", "image_url": {"url": image_url}},
    ]
    prov, model, _ = cand
    try:
        _n, text, _dt = call_llm(prov, keys[prov], model, [{"role": "user", "content": content}], raw=True)
    except RateLimited as e:
        cooldown[e.name] = time.time() + e.wait
        return None
    except Exception:
        return None
    if text and len(text.strip()) > 20 and not is_refusal(text):
        return text.strip()
    return None


def transcribe(keys, vision, image_url, cooldown, check=False, hedge=2.5, limit=20, patience=6):
    """Copy the question on the screen as text -> Reading, or None. `vision` is in order of preference.
    check=False: the first usable copy wins (a slow model is hedged with the next one).
    check=True: two models must read the same thing; one more is asked when they differ."""
    if not vision:
        return None
    check = check and len(vision) > 1
    ex = ThreadPoolExecutor(max_workers=len(vision))
    hard_end = time.time() + limit
    end = hard_end
    running, got = {}, []  # future -> preference rank; [(rank, text)]
    nxt, hedge_at = 0, 0.0

    def start():
        nonlocal nxt, hedge_at
        if nxt < len(vision):
            running[ex.submit(_tx_one, keys, vision[nxt], image_url, cooldown)] = nxt
            nxt += 1
            hedge_at = time.time() + hedge * (2 if check else 1)

    try:
        start()
        if check:
            start()
        while running and time.time() < end:
            done, _ = wait(running, timeout=0.1, return_when=FIRST_COMPLETED)
            for f in done:
                rank, text = running.pop(f), f.result()
                if not text:
                    start()  # this model failed: bring in the next one
                    continue
                if not check:
                    return Reading(text, None)
                for other_rank, other in got:
                    if readings_agree(text, other):
                        return Reading(_more_complete((rank, text), (other_rank, other)), True)
                got.append((rank, text))
                if len(got) > 1:
                    start()  # they differ: ask one more
                end = min(hard_end, time.time() + patience)  # do not hold everything for a slow model
            if not done and not got and time.time() >= hedge_at:
                start()
        if not got:
            return None
        return Reading(min(got)[1], False if len(got) > 1 else None)
    finally:
        ex.shutdown(wait=False, cancel_futures=True)


class Once:
    """Run an expensive function once, even when several threads ask at the same time."""

    def __init__(self, fn):
        self._fn, self._lock, self._done, self._value = fn, threading.Lock(), False, None

    def __call__(self):
        with self._lock:
            if not self._done:
                self._value, self._done = self._fn(), True
            return self._value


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
        self._worker = None
        self._cache_key = None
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
        self._cache = {}
        load_dynamic_weights()
        threading.Thread(target=self._ollama_init, daemon=True).start()
        threading.Thread(target=self._bg_refresh, daemon=True).start()

    def mark(self, ok):
        if not self.last:
            self.log("No result to grade yet.")
            return
        log_history({**self.last, "correct": bool(ok), "labeled_at": time.strftime("%Y-%m-%d %H:%M:%S")})
        if not ok and self._cache_key:
            self._cache.pop(self._cache_key, None)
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
        vision = [n for n in names if ollama_kind(n) == "vision"]
        pick = pref if pref in names else (min(vision, key=ollama_rank) if vision else names[0])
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
            self.log("Ollama is not running or has no model. Open Ollama, then run: ollama pull qwen2.5vl")
        else:
            self.ollama_name = t[1]
            self.log(f"Ollama: using {t[1]} ({t[2]}), loading into RAM...")
            try:
                requests.post(OLLAMA_BASE + "/api/generate",
                              json={"model": t[1], "keep_alive": "30m"}, timeout=180)
                self.log("Ollama: ready.")
            except Exception as e:
                self.log(f"Ollama failed to load model: {e}")
        self.q.put(("keys", None))

    def _btn_label(self, running=False):
        hk = self.hotkey.upper()
        return f"■ Stop ({hk})" if running else f"⚡ Solve now ({hk})"

    def _bind_hotkey(self, new_key):
        new_key = (new_key or "`").strip().lower()

        def add(key):
            return keyboard.add_hotkey(key, lambda: self.root.after(0, self.toggle), suppress=True)

        had_old = self._hotkey_ref is not None
        if had_old:
            try:
                keyboard.remove_hotkey(self._hotkey_ref)
            except Exception:
                pass
            self._hotkey_ref = None
        try:
            self._hotkey_ref = add(new_key)
        except Exception as e:
            self.log(f"Could not bind key '{new_key}': {e}")
            if had_old:
                try:
                    self._hotkey_ref = add(self.hotkey)
                    self.log(f"Kept previous hotkey: {self.hotkey.upper()}")
                except Exception:
                    pass
            return
        self.hotkey = new_key
        self.cfg["hotkey"] = new_key
        save_cfg(self.cfg)
        self.btn.config(text=self._btn_label(self.running.is_set()))
        self.log(f"Active hotkey: {self.hotkey.upper()}")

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
            head, text="AI QuizSolver", font=F(9, italic=True), fg=MUTED, bg=BG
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
                elif kind == "keys":
                    self._refresh_key_label()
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
        if self._worker is not None and self._worker.is_alive():
            self.log("Still stopping, try again in a moment.")
            return
        use_region = self.capture_var.get() == CAPTURE_MODES[1]
        if use_region and not self.region:
            self.select_region(then=self.toggle)
            return
        keys = {p: self.get_key(p) for p in PROVIDERS}
        if not any(v for k, v in keys.items() if k != "ollama"):
            self.log("No API key set. Only local Ollama will be used, if available.")

        try:
            delay = min(30.0, max(0.5, float(self.delay_var.get())))
        except (tk.TclError, ValueError):
            delay = 1.5
        self.opts = {
            "keys": keys,
            "region": self.region if use_region else None,
            "model": self.model_var.get(),
            "mode": self.mode_var.get(),
            "loop": self.loop_var.get(),
            "delay": delay,
            "sound": self.sound_var.get(),
        }
        if self.opts["sound"]:
            sfx("start")
        self.running.set()
        self.btn.config(text=self._btn_label(True), bg=BRICK_RUN)
        self._worker = threading.Thread(target=self.worker, daemon=True)
        self._worker.start()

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

    def _solve_text(self, prov, model, key, tx_future, ocr, min_timeout):
        text = None
        if tx_future is not None:
            try:
                reading = tx_future.result(timeout=22)
                text = reading.text if reading else None
            except Exception:
                text = None
        if not text:
            text = ocr()
        if not text:
            raise RuntimeError(f"{prov}/{model}: no question text (needs vision/OCR)")
        if not self.running.is_set():
            raise RuntimeError(f"{prov}/{model}: stopped")
        return call_llm(
            prov, key, model, [{"role": "user", "content": f"{text_prompt(text)}\n\n{text}"}],
            min_timeout=min_timeout,
        )

    def _note_limit(self, future):
        """Record cooldowns even for requests that finish after we stopped waiting for them."""
        if not future.cancelled() and isinstance(future.exception(), RateLimited):
            e = future.exception()
            self.cooldown[e.name] = time.time() + e.wait

    def _set_alpha(self, value):
        for win in [self.root, *self.root.winfo_children()]:
            if isinstance(win, (tk.Tk, tk.Toplevel)):  # also the stats window
                win.attributes("-alpha", value)

    def _hide_and_grab(self, region=None):
        ev = threading.Event()

        def _hide():
            try:
                self._set_alpha(0.0)  # the AI must not read our own windows
                self.root.update_idletasks()
            finally:
                ev.set()

        self.root.after(0, _hide)
        ev.wait(0.5)
        time.sleep(0.15)  # let the screen repaint without this app
        try:
            return grab(region)
        finally:
            self.root.after(0, lambda: self._set_alpha(1.0))

    def _pick_models(self, sel, keys):
        ol = self.ollama_target()
        if sel is not None and sel[0] == "ollama":
            if ol is None:
                self.log("Ollama is not running or has no model (open Ollama, run: ollama pull qwen2.5vl).")
            targets = [ol] if ol else []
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
            usable.append((prov, model, kind))

        # Text models need the question as text: from local OCR, or transcribed by a vision model.
        def readable(models):
            if HAS_OCR or any(t[2] == "vision" for t in models):
                return models
            return [t for t in models if t[2] != "text"]

        if sel is None:
            main = readable([t for t in usable if f"{t[0]}/{t[1]}" not in BACKUP])
            if len(main) >= 2:
                return main
            if any(f"{t[0]}/{t[1]}" in BACKUP or t[0] == "ollama" for t in usable):
                self.log("Main models unavailable, using backup models/Ollama...")
        return readable(usable)

    def _verify(self, keys, tx_text, image_url=None, judge=None):
        """Tie-breaker: check every choice again, with the strongest text model, or - when the copied
        question is doubtful - with a vision model (`judge`) that looks at the picture itself."""
        ask = "\nCheck EVERY choice one by one (rule out wrong ones), then pick the single correct answer."
        if judge:
            prov, model = judge
            content = [
                {"type": "text", "text": VISION_PROMPT + ask},
                {"type": "image_url", "image_url": {"url": image_url}},
            ]
        else:
            prov, model = "groq", STRONG.split("/", 1)[1]
            content = text_prompt(tx_text) + ask + "\n\n" + tx_text
        try:
            _n, ans, _dt = call_llm(prov, keys[prov], model, [{"role": "user", "content": content}])
        except RateLimited as e:
            self.cooldown[e.name] = time.time() + e.wait
            self.log(f"[verify paused] {e}")
            return None
        except Exception as e:
            self.log(f"[verify error] {e}")
            return None
        return ans if valid_answer(ans) and OPTION_RE.match(ans) else None

    def solve_once(self):
        o = self.opts
        keys = o["keys"]
        race = o["mode"] == MODES[0]
        strict = o["mode"] == MODES[2]
        img = self._hide_and_grab(o["region"])

        cache_key = (hashlib.md5(img.tobytes()).hexdigest(), o["model"])
        self._cache_key = cache_key
        now = time.time()
        self._cache = {k: v for k, v in self._cache.items() if now - v["t"] < 600}
        hit = self._cache.get(cache_key)
        if hit and not strict:
            self.q.put(("answer", hit["rec"]["final"]))
            self.q.put(("status", "Done." + hit["note"] + " · from cache (same screen)"))
            self.last = {**hit["rec"], "latency": {}, "mode": o["mode"],
                         "t": time.strftime("%Y-%m-%d %H:%M:%S"), "secs": 0}
            if o["sound"]:
                sfx("ok")
            return

        usable = self._pick_models(MODELS[o["model"]], keys)
        if not usable:
            self.q.put(("answer", "—"))
            self.q.put(("status", "No model is available right now."))
            self.log("All models are missing keys, offline, rate limited, or text-only with no vision model/OCR.")
            if o["sound"]:
                sfx("fail")
            self.running.clear()
            return

        vision = [t for t in usable if t[2] == "vision"]
        texts = [t for t in usable if t[2] == "text"]
        cloud_vision = [t for t in vision if t[0] != "ollama"]
        deadline = STRICT_DEADLINE if strict else (HARD_DEADLINE if race else ACCURATE_DEADLINE)
        min_timeout = STRICT_DEADLINE if strict else 0

        # one worker per model + one for transcription, so nothing waits in a queue
        pool = ThreadPoolExecutor(max_workers=len(usable) + 1)
        fut_name = {}
        t_run = time.time()

        def submit(name, fn, *args, **kwargs):
            f = pool.submit(fn, *args, **kwargs)
            f.add_done_callback(self._note_limit)
            fut_name[f] = name

        image_url = to_data_url(img) if cloud_vision else None
        small_url = to_data_url(img, 1536, 0) if len(vision) > len(cloud_vision) else None
        for prov, model, _ in vision:
            data = small_url if prov == "ollama" else image_url
            submit(f"{prov}/{model}", call_llm, prov, keys[prov], model, [{"role": "user", "content": [
                {"type": "text", "text": VISION_PROMPT},
                {"type": "image_url", "image_url": {"url": data}},
            ]}], min_timeout=min_timeout)

        tx_future = None
        if vision and (texts or not race):
            def _rank(t):  # both Gemini first: Groq's free tier has few tokens per minute for images
                if t[0] == "gemini":
                    return 1 if "3.5" in t[1] else 0
                return 2 if t[0] == "groq" else 3

            tx_list = sorted(cloud_vision, key=_rank) or vision
            tx_future = pool.submit(
                transcribe, keys, tx_list, image_url or small_url, self.cooldown, check=not race
            )

        ocr = Once(lambda: ocr_fallback(img))
        for prov, model, _ in texts:
            submit(f"{prov}/{model}", self._solve_text, prov, model, keys[prov], tx_future, ocr, min_timeout)

        def transcript(timeout=0):
            if tx_future is None:
                return None
            try:
                return tx_future.result(timeout=timeout)
            except Exception:
                return None

        answers, winner, note = [], None, ""
        early_top, doubtful = None, False
        readers = {f"{p}/{m}" for p, m, _k in vision}

        def text_scale(reading):
            """Text-only models cannot see the screen: trust them less when the copy may be wrong."""
            if not any(n in readers for n, _a in answers):
                return {}
            if reading is None or is_doubtful(reading) or "[FIGURE]" in reading.text:
                return {f"{p}/{m}": 0.5 for p, m, _k in texts}
            return {}
        pending = set(fut_name.values())
        raw, lat = {}, {}

        self.q.put(("answer", "…"))
        self.q.put(("status", "Asking AI..."))

        has_local = any(t[0] == "ollama" for t in usable)
        limit = deadline if strict or not has_local else 60
        for fut in iter_done(list(fut_name), limit):
            if not self.running.is_set():
                break
            if fut is None:  # periodic tick
                elapsed = time.time() - t_run
                if answers and elapsed > deadline:
                    break
                if race or strict or not pending:
                    continue
                slow = elapsed > 6.0
                if tx_future is not None and not tx_future.done() and elapsed < 12.0:
                    continue  # wait for the checked question text before trusting choice numbers
                reading = transcript()
                if is_doubtful(reading):
                    continue  # shaky copy: hear every model that sees the picture
                stop = early_stop(answers, parse_options(reading.text if reading else None), pending, slow,
                                  text_scale(reading), readers)
                if stop:
                    early_top = stop[0]
                    self.log(f"-> {stop[1]}, stopping early!")
                    break
                continue

            pending.discard(fut_name[fut])
            try:
                name, ans, dt = fut.result()
            except RateLimited as e:
                self.log(f"[paused] {e}")
                continue
            except Exception as e:
                self.log(f"[error] {e}")
                continue

            raw[name] = ans
            lat[name] = round(dt, 2)
            if not valid_answer(ans):
                self.log(f"[skipped] {name} -> {str(ans)[:55]}...")
                continue

            self.log(f"{name:<34} -> {ans}  ({dt:.2f}s)")
            answers.append((name, ans))
            if race:
                winner = ans
                break

        pool.shutdown(wait=False, cancel_futures=True)
        if not self.running.is_set():
            self.q.put(("answer", "—"))
            self.q.put(("status", "Stopped."))
            return

        keys_by_model, top = {}, None
        if not race and answers:
            # reading twice can take longer than answering: wait for it, still reacting to Stop
            wait_until = max(time.time() + 3, t_run + deadline)
            while tx_future and not tx_future.done() and time.time() < wait_until and self.running.is_set():
                time.sleep(0.1)
            reading = transcript()
            tx_text = reading.text if reading else None
            doubtful = is_doubtful(reading)
            scale = text_scale(reading)

            def weight(n):
                return wt(n) * scale.get(n, 1.0)

            if tx_text:
                self.log("What the AI read:\n" + tx_text[:1500])
            opts = parse_options(tx_text)
            # prefer choice-style votes over free text when they carry at least as much weight
            keyed, score = tally(answers, opts, scale)
            choice = [(n, a) for n, a, k in keyed if OPTION_RE.match(a) or (opts and k.isdigit())]
            chosen = {n for n, _ in choice}
            other_weight = sum(weight(n) for n, _ in answers if n not in chosen)
            if choice and sum(weight(n) for n, _ in choice) >= other_weight:
                keyed, score = tally(choice, opts, scale)
            fixed = any(resolve_answer(a, opts)[2] for _n, a, _k in keyed)

            def close_vote():
                two = score.most_common(2)
                return len(two) == 2 and two[0][1] - two[1][1] < 1.2

            judge = None  # a doubtful copy is not checked by a text model but by looking again
            if doubtful:
                free = [t for t in cloud_vision if self.cooldown.get(f"{t[0]}/{t[1]}", 0) <= time.time()]
                if free:
                    judge = max(free, key=lambda t: wt(f"{t[0]}/{t[1]}"))[:2]
                can_verify = judge is not None
            else:
                can_verify = bool(keys.get("groq")) and self.cooldown.get(STRONG, 0) <= time.time()

            if opts and tx_text and can_verify and close_vote():
                self.q.put(("status", "Close vote, verifying each choice..."))
                vans = self._verify(keys, tx_text, image_url, judge)
                if vans:
                    base = "/".join(judge) if judge else STRONG
                    vname = base + "#verify"
                    self.log(f"[verify] {base} -> {vans}")
                    kv = vote_key(vans, opts)
                    score[kv] += WEIGHTS.get(vname, wt(base))
                    keyed.append((vname, vans, kv))
                    raw[vname] = vans

            top = early_top if early_top in score and not close_vote() else score.most_common(1)[0][0]
            # shaky copy: show the wording of a model that saw the picture
            by_weight = sorted(
                keyed, key=lambda x: (doubtful and x[0].split("#")[0] not in readers, -weight(x[0]), -len(x[1]))
            )
            winner = next(a for n, a, k in by_weight if k == top)
            agree = sum(1 for _n, _a, k in keyed if k == top)
            keys_by_model = {n: k for n, _a, k in tally([(n, a) for n, a in raw.items() if valid_answer(a)], opts)[0]}

            if opts and top.isdigit() and int(top) in opts and not doubtful:
                winner = f"{top}) {opts[int(top)]}"

            note = f" ({agree}/{len(keyed)} models agree)"
            if opts and top.isdigit():
                note += f" · choice #{top} from the top" + (", number corrected" if fixed else "")
            elif not opts:
                note += " · no transcript, choice number counted by the models"
            if doubtful:
                note += " · ⚠ question hard to read, check it yourself"
            elif reading and reading.sure:
                note += " · question read twice"
            self.log("Votes: " + ", ".join(f"{k}={v:g}" for k, v in score.most_common()))
        else:
            agree = 0

        if not self.running.is_set():  # Stop pressed during verification
            self.q.put(("answer", "—"))
            self.q.put(("status", "Stopped."))
            return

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
        if top is not None:
            rec["final_key"], rec["keys"] = top, keys_by_model
        log_history(rec)
        self.last = rec
        if not race and agree >= 2 and not doubtful:
            self._cache[cache_key] = {"t": time.time(), "note": note, "rec": rec}
        self.q.put(("answer", winner))
        self.q.put(("status", "Done." + note))
        if o["sound"]:
            sfx("ok")


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
