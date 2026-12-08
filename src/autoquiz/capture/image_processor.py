import base64
import io
from collections import Counter

from PIL import Image, ImageChops

from autoquiz.core.config import FAST_JPEG_QUALITY, FAST_MAX_DIM, JPEG_BUDGET_BYTES, MAX_IMAGE_CHARS


def crop_quiz_region(img, pad=28, tol=12):
    """Trim only the plain margins around the content. Brightness never decides what is content,
    so grey or coloured text (typical in dark themes) cannot be cut off."""
    try:
        rgb = img if img.mode == "RGB" else img.convert("RGB")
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
                return img.crop(
                    (
                        max(0, bbox[0] - pad),
                        max(0, bbox[1] - pad),
                        min(w, bbox[2] + pad),
                        min(h, bbox[3] + pad),
                    )
                )
    except Exception:
        pass
    return img


def downscale_image(img, max_dim=FAST_MAX_DIM):
    """Downscale only when largest dimension exceeds max_dim, keeping aspect ratio intact."""
    if not max_dim or max_dim <= 0:
        return img
    longest = max(img.width, img.height)
    if longest <= max_dim:
        return img
    scale = max_dim / longest
    nw = max(1, round(img.width * scale))
    nh = max(1, round(img.height * scale))
    return img.resize((nw, nh), Image.Resampling.BILINEAR, reducing_gap=2.0)


def to_fast_bytes(img, max_dim=FAST_MAX_DIM, quality=FAST_JPEG_QUALITY, limit=MAX_IMAGE_CHARS, budget=JPEG_BUDGET_BYTES):
    """Encode image strictly in memory as a downscaled JPEG byte payload (<40 KB when budget is set)."""
    cur = downscale_image(img, max_dim)
    if cur.mode != "RGB":
        cur = cur.convert("RGB")
    q = max(1, min(95, int(quality)))
    while True:
        buf = io.BytesIO()
        cur.save(buf, format="JPEG", quality=q, optimize=True)
        raw = buf.getvalue()
        b64_len = ((len(raw) + 2) // 3) * 4 + len("data:image/jpeg;base64,")
        fits_budget = not budget or len(raw) < budget
        fits_limit = not limit or b64_len <= limit
        if fits_budget and fits_limit:
            return raw
        if q > 45:
            q = max(45, q - 6)
        elif min(cur.size) * 0.85 >= 160:
            cur = cur.resize((max(1, round(cur.width * 0.85)), max(1, round(cur.height * 0.85))), Image.Resampling.BILINEAR)
        else:
            return raw


def to_fast_data_url(img, max_dim=FAST_MAX_DIM, quality=FAST_JPEG_QUALITY, limit=MAX_IMAGE_CHARS, budget=JPEG_BUDGET_BYTES):
    """Fast JPEG data URL (<=720px, quality 75-80%, <40 KB) cutting Vision payload size & latency."""
    raw = to_fast_bytes(img, max_dim=max_dim, quality=quality, limit=limit, budget=budget)
    return f"data:image/jpeg;base64,{base64.b64encode(raw).decode('ascii')}"


def to_data_url(img, maxw=2000, minw=1400, limit=MAX_IMAGE_CHARS):
    """Image -> data: URL. PNG keeps every pixel (JPEG smears small and coloured text);
    only an image too big for the APIs falls back to JPEG."""
    if minw and img.width < minw:
        k = min(minw / img.width, 3)
        img = img.resize((int(img.width * k), int(img.height * k)), Image.LANCZOS)
    if img.width > maxw:
        img = img.resize((maxw, int(img.height * maxw / img.width)), Image.LANCZOS)
    if img.mode != "RGB":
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
