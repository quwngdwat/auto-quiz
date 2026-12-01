"""Privacy panel: which clouds may receive data, history retention, deleting local data."""
import tkinter as tk
from tkinter import messagebox

from autoquiz.core.config import CLOUD_PROVIDERS, PROVIDERS
from autoquiz.ui.theme import CARD, CARD2, MUTED, ORANGE, TEXT


def build_privacy(app, parent):
    F = app._font
    box = tk.Frame(parent, bg=CARD)
    box.pack(fill="x", padx=10, pady=(0, 8))
    tk.Label(box, text="PRIVACY - send screen content to:", bg=CARD, fg=MUTED, font=F(9, bold=True)).pack(anchor="w")
    check = {"bg": CARD, "fg": TEXT, "selectcolor": CARD2, "activebackground": CARD,
             "activeforeground": ORANGE, "font": F(9)}
    app.allow_vars = {}
    row = tk.Frame(box, bg=CARD)
    row.pack(anchor="w")
    for i, provider in enumerate(CLOUD_PROVIDERS):
        var = tk.BooleanVar(value=provider in app.allowed())
        app.allow_vars[provider] = var
        tk.Checkbutton(row, text=PROVIDERS[provider]["label"], variable=var,
                       command=app.save_consent, **check).grid(row=i // 2, column=i % 2, sticky="w")
    app.history_var = tk.BooleanVar(value=app.history.enabled)
    tk.Checkbutton(box, text="Save history on this computer", variable=app.history_var,
                   command=app.save_privacy, **check).pack(anchor="w")
    keep = tk.Frame(box, bg=CARD)
    keep.pack(anchor="w")
    tk.Label(keep, text="Keep (days, 0 = forever)", bg=CARD, fg=MUTED, font=F(9)).pack(side="left")
    app.retention_var = tk.StringVar(value=str(app.history.retention_days))
    tk.Spinbox(keep, from_=0, to=3650, width=5, textvariable=app.retention_var, bg=CARD2, fg=TEXT,
               relief="flat", font=F(9)).pack(side="left", padx=4)
    app._flat_btn(keep, "Apply", app.save_privacy, padx=8).pack(side="left")
    app._flat_btn(box, "Delete all history and statistics", lambda: delete_all(app), padx=8).pack(anchor="w", pady=4)


def delete_all(app):
    if messagebox.askyesno("Delete data", "Delete all saved history and statistics?", parent=app.root):
        app.solver.running.clear()
        app.history.clear()
        app.solver.metrics.clear()
        app.solver.cache.clear()
        app.solver.last = None
        app.log("History and statistics deleted.")


def ask_consent(root, providers):
    names = ", ".join(PROVIDERS[p]["label"] for p in providers)
    return messagebox.askyesno(
        "Send screen content to the cloud?",
        f"The captured screen area, and text read from it, will be sent to: {names}.\n\n"
        "Their own privacy terms apply. You can change this under Settings > Privacy.\n\nAllow?",
        parent=root,
    )
