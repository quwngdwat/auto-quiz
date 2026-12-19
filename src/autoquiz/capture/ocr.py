import os
import shutil

from PIL import Image, ImageOps, ImageStat

HAS_OCR = False
HAS_PYTESS = False
_lang = "eng+vie"  # drops to "eng" once if Vietnamese data is not installed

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


def preprocess_for_ocr(img: Image.Image) -> Image.Image:
    """Tesseract wants dark text on a light page: invert dark themes (anti-aliasing is kept, no thresholding)."""
    gray = img if img.mode == "L" else img.convert("L")
    if ImageStat.Stat(gray).mean[0] < 110:
        gray = ImageOps.invert(gray)
    return gray


def tesseract_read(img: Image.Image, timeout: float | None = None) -> str:
    """Unified Tesseract read shared by triage and Solver._screen_text."""
    global _lang
    gray = preprocess_for_ocr(img)
    kw: dict[str, object] = {"lang": _lang, "config": "--psm 6"}
    if timeout is not None:
        kw["timeout"] = timeout
    try:
        return pytesseract.image_to_string(gray, **kw)
    except pytesseract.TesseractError:
        if _lang == "eng":
            raise
        _lang = "eng"
        kw["lang"] = _lang
        return pytesseract.image_to_string(gray, **kw)


def ocr_fallback(img: Image.Image) -> str:
    if not HAS_OCR:
        return ""
    try:
        return tesseract_read(img).strip()
    except Exception:
        return ""
