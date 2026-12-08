"""Fast local OCR triage: is this plain multiple-choice text a text-only LLM can answer without the picture?"""

import asyncio
import re
import time
from collections.abc import Callable
from dataclasses import dataclass

from PIL import Image, ImageOps, ImageStat

from autoquiz.capture import ocr
from autoquiz.core.config import ocr_budget

OPTION_RE = re.compile(r"(?i)(?:^|\s|\n)(?:[A-D1-4][\.\)]\s+)")
# Tesseract often drops the space after the label ("A.4"): also accept labels that start a line.
LINE_OPTION_RE = re.compile(r"(?im)^\s*[A-D1-4][\.\)]\s*\S")
# A text-only model cannot see these: send them to the vision race even when the options are readable.
FIGURE_RE = re.compile(
    r"(?i)\b(?:flow\s?chart|diagram|figure|fig\.|chart|graph|picture|image|illustrat\w*|shown (?:above|below)"
    r"|sơ đồ|lưu đồ|biểu đồ|hình)\b"
)
# Flowchart vocabulary OCR picks up next to the choices ("No B.10", a lone "Yes"): the diagram itself was not read.
DIAGRAM_LABEL_RE = re.compile(r"(?im)^\s*(?:yes|no|start|end)\s*$|^\s*(?:yes|no|start|end)\s+[A-D1-4][\.\)]")

_lang = "eng+vie"  # same pair the legacy OCR uses; drops to "eng" once if Vietnamese data is not installed


@dataclass(frozen=True)
class TriageResult:
    is_fast_path: bool
    text: str = ""
    elapsed_ms: float = 0.0
    reason: str = ""  # why the fast path was refused (empty when accepted)


def mentions_visual(text: str) -> bool:
    """True when the text points at a picture/diagram the OCR text cannot stand in for."""
    return bool(FIGURE_RE.search(text) or DIAGRAM_LABEL_RE.search(text))


def classify_text(text: str) -> str:
    """-> "" when the text qualifies for the fast path, else the reason it does not."""
    text = text.strip()
    if "?" not in text and len(text) < 15:
        return "too short"
    if FIGURE_RE.search(text):
        return "mentions a figure"
    if DIAGRAM_LABEL_RE.search(text):
        return "diagram labels"
    labels = {m.group().strip()[0].upper() for rx in (OPTION_RE, LINE_OPTION_RE) for m in rx.finditer(text)}
    return "" if len(labels) >= 2 else "no choices"


def _tesseract_read(img: Image.Image, timeout: float) -> str:
    """Tesseract wants dark text on a light page: invert dark themes (anti-aliasing is kept, no thresholding)."""
    global _lang
    gray = img.convert("L")
    if ImageStat.Stat(gray).mean[0] < 110:
        gray = ImageOps.invert(gray)
    try:
        return ocr.pytesseract.image_to_string(gray, lang=_lang, config="--psm 6", timeout=timeout)
    except ocr.pytesseract.TesseractError:
        if _lang == "eng":
            raise
        _lang = "eng"
        return ocr.pytesseract.image_to_string(gray, lang=_lang, config="--psm 6", timeout=timeout)


async def run_fast_ocr_triage(
    img: Image.Image,
    *,
    reader: Callable[[Image.Image], str] | None = None,
    budget: float | None = None,
) -> TriageResult:
    """Never raises and never takes longer than `budget` seconds (default 0.08).
    A missing Tesseract, a memory error or a timeout all mean is_fast_path=False.
    shortcut: asyncio cannot stop a thread, so a custom `reader` keeps running after a timeout;
    the built-in one is killed by pytesseract's own timeout."""
    started = time.perf_counter()
    budget = ocr_budget() if budget is None else budget

    def elapsed() -> float:
        return (time.perf_counter() - started) * 1000

    if reader is None:
        if not ocr.HAS_OCR:
            return TriageResult(False, "", elapsed(), "ocr unavailable")
        reader = lambda im: _tesseract_read(im, budget)  # noqa: E731
    try:
        text = await asyncio.wait_for(asyncio.to_thread(reader, img), budget)
    except asyncio.TimeoutError:  # a distinct class before Python 3.11
        return TriageResult(False, "", elapsed(), "ocr timeout")
    except Exception as e:  # TesseractNotFoundError, MemoryError, a killed process...: all mean "use vision"
        return TriageResult(False, "", elapsed(), f"ocr error: {type(e).__name__}")
    reason = classify_text(text or "")
    return TriageResult(not reason, (text or "").strip(), elapsed(), reason)
