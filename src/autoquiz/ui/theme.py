from tkinter import font as tkfont

UI_SCALE = 0.85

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

def mix_color(c1, c2, t):
    """Blend two #rrggbb colors: t=0 -> c1, t=1 -> c2."""
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b, strict=True))
