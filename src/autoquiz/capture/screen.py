import ctypes
import sys
import threading

from PIL import Image

from autoquiz.capture.image_processor import crop_quiz_region
from autoquiz.image_utils import encode_jpeg

_MSS_LOCAL = threading.local()
_DPI_READY = False
WDA_NONE = 0x0
WDA_EXCLUDEFROMCAPTURE = 0x11  # Windows 10 2004+ (build >= 19041)
WIN10_2004_BUILD = 19041


def supports_exclude_from_capture(platform: str | None = None, build: int | None = None) -> bool:
    """True when this OS supports SetWindowDisplayAffinity(..., WDA_EXCLUDEFROMCAPTURE)."""
    plat = sys.platform if platform is None else platform
    if plat != "win32":
        return False
    if build is None:
        winver = getattr(sys, "getwindowsversion", None)
        if not callable(winver):
            return False
        try:
            build = int(winver().build)
        except Exception:
            return False
    return build >= WIN10_2004_BUILD


def set_window_exclude_from_capture(
    hwnd: int,
    enabled: bool = True,
    *,
    user32: object | None = None,
    platform: str | None = None,
    build: int | None = None,
) -> bool:
    """Apply or clear WDA_EXCLUDEFROMCAPTURE on a window handle. Never raises; False triggers caller fallback."""
    if not hwnd or not supports_exclude_from_capture(platform=platform, build=build):
        return False
    try:
        api = user32
        if api is None:
            windll = getattr(ctypes, "windll", None)
            api = getattr(windll, "user32", None) if windll is not None else None
        fn = getattr(api, "SetWindowDisplayAffinity", None)
        if not callable(fn):
            return False
        affinity = WDA_EXCLUDEFROMCAPTURE if enabled else WDA_NONE
        return bool(fn(int(hwnd), affinity))
    except Exception:
        return False


def enable_dpi_awareness() -> bool:
    """Enable per-monitor DPI awareness on Windows so logical Tk and physical mss pixels match."""
    global _DPI_READY
    if _DPI_READY or sys.platform != "win32":
        return False
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return False
    try:
        windll.shcore.SetProcessDpiAwareness(2)
        _DPI_READY = True
        return True
    except Exception:
        pass
    try:
        windll.user32.SetProcessDPIAware()
        _DPI_READY = True
        return True
    except Exception:
        return False


def get_dpi_scale(
    logical_size: tuple[int, int] | None = None,
    physical_size: tuple[int, int] | None = None,
) -> tuple[float, float]:
    """Compute (scale_x, scale_y) between physical capture pixels and logical UI pixels."""
    if logical_size and physical_size:
        lw, lh = logical_size
        pw, ph = physical_size
        if lw > 0 and lh > 0 and pw > 0 and ph > 0:
            return pw / lw, ph / lh
    if sys.platform == "win32":
        windll = getattr(ctypes, "windll", None)
        if windll is not None:
            try:
                dpi = float(windll.user32.GetDpiForSystem())
                if dpi > 0:
                    s = dpi / 96.0
                    return s, s
            except Exception:
                pass
    return 1.0, 1.0


def normalize_region_rect(region, monitor: dict[str, int], dpi_scale: tuple[float, float] = (1.0, 1.0)) -> dict[str, int]:
    """Convert normalized fractions [x1,y1,x2,y2], pixel tuples, or {left,top,width,height} into an mss grab rect."""
    ml = int(monitor.get("left", 0))
    mt = int(monitor.get("top", 0))
    mw = max(1, int(monitor["width"]))
    mh = max(1, int(monitor["height"]))
    if isinstance(region, dict):
        if {"left", "top", "width", "height"} <= region.keys():
            x1 = round(float(region["left"]) * dpi_scale[0])
            y1 = round(float(region["top"]) * dpi_scale[1])
            w = max(1, round(float(region["width"]) * dpi_scale[0]))
            h = max(1, round(float(region["height"]) * dpi_scale[1]))
            left = max(ml, min(ml + mw - 1, ml + x1 if x1 >= 0 else ml))
            top = max(mt, min(mt + mh - 1, mt + y1 if y1 >= 0 else mt))
            return {"left": left, "top": top, "width": min(w, ml + mw - left), "height": min(h, mt + mh - top)}
        if {"x1", "y1", "x2", "y2"} <= region.keys():
            region = (region["x1"], region["y1"], region["x2"], region["y2"])

    x1f, y1f, x2f, y2f = (float(v) for v in region)
    if max(abs(x1f), abs(y1f), abs(x2f), abs(y2f)) <= 1.0:
        px1, py1, px2, py2 = round(x1f * mw), round(y1f * mh), round(x2f * mw), round(y2f * mh)
    else:
        sx, sy = dpi_scale
        px1, py1, px2, py2 = round(x1f * sx), round(y1f * sy), round(x2f * sx), round(y2f * sy)

    x_lo, x_hi = sorted((max(0, min(mw, px1)), max(0, min(mw, px2))))
    y_lo, y_hi = sorted((max(0, min(mh, py1)), max(0, min(mh, py2))))
    return {
        "left": ml + min(x_lo, mw - 1),
        "top": mt + min(y_lo, mh - 1),
        "width": max(1, x_hi - x_lo),
        "height": max(1, y_hi - y_lo),
    }


def _get_sct():
    import mss

    factory = mss.mss
    factory_id = id(factory)
    sct = getattr(_MSS_LOCAL, "sct", None)
    if sct is None or getattr(_MSS_LOCAL, "factory_id", None) != factory_id:
        if sct is not None:
            try:
                sct.close()
            except Exception:
                pass
        sct = factory()
        _MSS_LOCAL.sct = sct
        _MSS_LOCAL.factory_id = factory_id
    return sct, factory


def _reset_sct(factory):
    old = getattr(_MSS_LOCAL, "sct", None)
    if old is not None:
        try:
            old.close()
        except Exception:
            pass
    sct = factory()
    _MSS_LOCAL.sct = sct
    _MSS_LOCAL.factory_id = id(factory)
    return sct


def split_region(region) -> tuple[object, int]:
    """A saved region is a legacy box/dict (primary monitor) or {"box": ..., "monitor": N}."""
    if isinstance(region, dict) and "box" in region:
        return region["box"], int(region.get("monitor") or 1)
    return region, 1


def pick_monitor(monitors: list[dict[str, int]], index: int) -> dict[str, int]:
    """monitors[0] is the virtual desktop; an unplugged monitor falls back to the primary one."""
    return monitors[index] if 1 <= index < len(monitors) else monitors[1]


def monitor_index_at(monitors: list[dict[str, int]], x: int, y: int) -> int:
    for i, m in enumerate(monitors[1:], start=1):
        if m["left"] <= x < m["left"] + m["width"] and m["top"] <= y < m["top"] + m["height"]:
            return i
    return 1


def monitor_info(index: int = 1) -> dict[str, int]:
    sct, _ = _get_sct()
    return dict(pick_monitor(sct.monitors, index))


def monitor_at(x: int, y: int) -> int:
    sct, _ = _get_sct()
    return monitor_index_at(sct.monitors, x, y)


def _grab_with_target(region=None, monitor: int = 1):
    box, idx = split_region(region) if region else (None, monitor)
    sct, factory = _get_sct()
    try:
        mon = pick_monitor(sct.monitors, idx)
        target = normalize_region_rect(box, mon) if box else mon
        shot = sct.grab(target)
    except Exception:
        sct = _reset_sct(factory)
        mon = pick_monitor(sct.monitors, idx)
        target = normalize_region_rect(box, mon) if box else mon
        shot = sct.grab(target)
    return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")


def grab_screen(monitor: int = 1):
    return _grab_with_target(None, monitor)


def grab(region=None):
    """region = (x1, y1, x2, y2) as 0..1 fractions (or pixel box/dict); None = full screen."""
    if region:
        return _grab_with_target(region)
    return crop_quiz_region(grab_screen())


def grab_jpeg(region=None) -> bytes:
    """Capture and encode a Fast-mode JPEG (<=720px) entirely in memory."""
    return encode_jpeg(grab(region))
