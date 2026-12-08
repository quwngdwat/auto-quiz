"""Read-only windows: model statistics and local request metrics."""

import tkinter as tk

from autoquiz.engine.stats import stats_text
from autoquiz.ui.theme import BG, CARD2, FONTS, TEXT


def show_text(root, title, text, width=82, height=18):
    win = tk.Toplevel(root)
    win.title(title)
    win.configure(bg=BG)
    win.attributes("-topmost", True)
    box = tk.Text(win, width=width, height=height, bg=CARD2, fg=TEXT, relief="flat", font=(FONTS["mono"], 10))
    box.pack(padx=12, pady=12)
    box.insert("end", text)
    box.config(state="disabled")


def show_dashboard(root, history, metrics):
    show_text(root, "Model stats", stats_text(history.read()) + "\n\nREQUESTS (this computer only)\n" + metrics.report())
