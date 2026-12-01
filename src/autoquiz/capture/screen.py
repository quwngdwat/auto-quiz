from PIL import Image

from autoquiz.capture.image_processor import crop_quiz_region


def grab_screen():
    import mss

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
