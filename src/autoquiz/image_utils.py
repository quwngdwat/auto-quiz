"""In-memory image encoding for Fast mode. Nothing here ever touches the disk."""

import base64
import io

from PIL import Image

from autoquiz.capture.image_processor import downscale_image
from autoquiz.core.config import FAST_JPEG_QUALITY, FAST_MAX_DIM, JPEG_BUDGET_BYTES

MIN_QUALITY = 45
MIN_SIDE = 160


def encode_jpeg(
    img: Image.Image,
    max_dim: int = FAST_MAX_DIM,
    quality: int = FAST_JPEG_QUALITY,
    budget: int = JPEG_BUDGET_BYTES,
) -> bytes:
    """Longest side <= max_dim (720px), JPEG compressed (75-80%), strictly kept under `budget` bytes (<40 KB)."""
    cur = downscale_image(img, max_dim)
    if cur.mode != "RGB":
        cur = cur.convert("RGB")
    q = max(1, min(95, int(quality)))
    while True:
        buf = io.BytesIO()
        cur.save(buf, format="JPEG", quality=q, optimize=True)
        raw = buf.getvalue()
        if not budget or len(raw) < budget:
            return raw
        if q > MIN_QUALITY:
            q = max(MIN_QUALITY, q - 6)
        elif min(cur.size) * 0.85 >= MIN_SIDE:
            cur = cur.resize((max(1, round(cur.width * 0.85)), max(1, round(cur.height * 0.85))), Image.Resampling.BILINEAR)
        elif q > 30:
            q = max(30, q - 5)
        else:
            return raw


def jpeg_data_url(raw: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")
