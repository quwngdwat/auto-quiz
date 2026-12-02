"""In-memory image encoding for Fast mode. Nothing here ever touches the disk."""
import base64
import io

from PIL import Image

from autoquiz.capture.image_processor import downscale_image
from autoquiz.core.config import FAST_JPEG_QUALITY, FAST_MAX_DIM, JPEG_BUDGET_BYTES

MIN_QUALITY = 60  # below this JPEG smears small text
MIN_SIDE = 480


def encode_jpeg(
    img: Image.Image,
    max_dim: int = FAST_MAX_DIM,
    quality: int = FAST_JPEG_QUALITY,
    budget: int = JPEG_BUDGET_BYTES,
) -> bytes:
    """Longest side <= max_dim, aspect ratio kept, JPEG kept near `budget` bytes.

    No thresholding or grey-scaling: anti-aliasing and the colour contrast of dark themes survive.
    shortcut: a very detailed screen can stay above `budget` once quality and size hit their floors,
    upgrade to a smaller crop upstream if payload size must be a hard limit.
    """
    cur = downscale_image(img, max_dim)
    if cur.mode != "RGB":
        cur = cur.convert("RGB")
    q = max(1, min(95, int(quality)))
    while True:
        buf = io.BytesIO()
        cur.save(buf, format="JPEG", quality=q, optimize=True)
        raw = buf.getvalue()
        if not budget or len(raw) <= budget:
            return raw
        if q > MIN_QUALITY:
            q = max(MIN_QUALITY, q - 8)
        elif min(cur.size) * 0.9 >= MIN_SIDE:
            cur = cur.resize((round(cur.width * 0.9), round(cur.height * 0.9)), Image.Resampling.LANCZOS)
        else:
            return raw


def jpeg_data_url(raw: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")
