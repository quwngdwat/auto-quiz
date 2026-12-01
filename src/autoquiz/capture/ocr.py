import os
import shutil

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
