import tkinter as tk

from PIL import ImageTk

from autoquiz.capture.screen import grab_screen, monitor_at, monitor_info
from autoquiz.ui.theme import BG, BORDER, TEXT


def open_selector(app, then):
    win = None
    try:
        # select on the monitor the app window is on (Tk and mss share physical pixels when DPI-aware)
        idx = monitor_at(app.root.winfo_rootx(), app.root.winfo_rooty())
        mon = monitor_info(idx)
        shot = grab_screen(idx)
        sw, sh = mon["width"], mon["height"]
        win = tk.Toplevel(app.root)
        win.overrideredirect(True)
        win.geometry(f"{sw}x{sh}+{mon['left']}+{mon['top']}")
        win.attributes("-topmost", True)
        cv = tk.Canvas(win, width=sw, height=sh, highlightthickness=0, cursor="crosshair")
        cv.pack()
        display_shot = shot if shot.size == (sw, sh) else shot.resize((sw, sh))
        win.bg_img = ImageTk.PhotoImage(display_shot, master=win)
        cv.create_image(0, 0, image=win.bg_img, anchor="nw")
        cv.create_rectangle(sw // 2 - 260, 12, sw // 2 + 260, 48, fill=BG, outline=BORDER)
        cv.create_text(sw // 2, 30, text="Drag to select a region  ·  Esc / right-click: cancel", fill=TEXT, font=app._font(13, bold=True))
    except Exception as e:
        app.log(f"Could not open the region selector: {e}")
        app._close_selector(win, None, None)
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
        app._close_selector(win, {"box": [x1 / sw, y1 / sh, x2 / sw, y2 / sh], "monitor": idx}, then)

    def cancel(_e=None):
        app._close_selector(win, None, None)

    cv.bind("<ButtonPress-1>", press)
    cv.bind("<B1-Motion>", drag)
    cv.bind("<ButtonRelease-1>", release)
    cv.bind("<Button-3>", cancel)
    win.bind("<Escape>", cancel)
    win.focus_force()
