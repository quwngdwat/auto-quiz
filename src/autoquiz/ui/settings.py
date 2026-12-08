"""Settings window and privacy controls: which clouds may receive data, history retention, deleting local data."""

import os
import tkinter as tk
from tkinter import messagebox, ttk

from autoquiz.core.config import CLOUD_PROVIDERS, HOTKEYS, MODELS, PROVIDERS, data_path
from autoquiz.engine.stats import load_dynamic_weights
from autoquiz.storage.question_bank import BANK_FILE, QuestionBank
from autoquiz.ui.theme import BG, BORDER, CARD, CARD2, MUTED, ORANGE, TEXT


def build_privacy(app, parent):
    F = app._font
    box = tk.Frame(parent, bg=CARD)
    box.pack(fill="x", padx=10, pady=(4, 8))
    tk.Label(box, text="PRIVACY - send screen content to:", bg=CARD, fg=MUTED, font=F(9, bold=True)).pack(anchor="w")
    check = {"bg": CARD, "fg": TEXT, "selectcolor": CARD2, "activebackground": CARD, "activeforeground": ORANGE, "font": F(9)}
    row = tk.Frame(box, bg=CARD)
    row.pack(anchor="w")
    for i, provider in enumerate(CLOUD_PROVIDERS):
        tk.Checkbutton(row, text=PROVIDERS[provider]["label"], variable=app.allow_vars[provider], command=app.save_consent, **check).grid(
            row=i // 2, column=i % 2, sticky="w"
        )
    tk.Checkbutton(box, text="Save history on this computer", variable=app.history_var, command=app.save_privacy, **check).pack(anchor="w")
    tk.Checkbutton(
        box,
        text="Offline question bank: remember answers I mark correct (text stored on this computer)",
        variable=app.bank_var,
        command=app.save_privacy,
        **check,
    ).pack(anchor="w")
    keep = tk.Frame(box, bg=CARD)
    keep.pack(anchor="w")
    tk.Label(keep, text="Keep (days, 0 = forever)", bg=CARD, fg=MUTED, font=F(9)).pack(side="left")
    tk.Spinbox(keep, from_=0, to=3650, width=5, textvariable=app.retention_var, bg=CARD2, fg=TEXT, relief="flat", font=F(9)).pack(side="left", padx=4)
    app._flat_btn(keep, "Apply", app.save_privacy, padx=8).pack(side="left")
    build_ollama_consent(app, box)
    app._flat_btn(box, "Delete all history and statistics", lambda: delete_all(app), padx=8).pack(anchor="w", pady=(6, 0))


def build_ollama_consent(app, parent):
    """Lists the non-local Ollama addresses the user allowed, each with a Revoke button."""
    F = app._font
    box = tk.Frame(parent, bg=CARD)
    box.pack(fill="x", pady=(6, 0))
    content: list = []  # the current list frame; replaced as a whole after every revoke

    def render():
        while content:
            content.pop().destroy()
        frame = tk.Frame(box, bg=CARD)
        frame.pack(fill="x")
        content.append(frame)
        tk.Label(frame, text="Other computers allowed to receive the screen (Ollama):", bg=CARD, fg=MUTED, font=F(9)).pack(anchor="w")
        origins = app.ollama_consents()
        if not origins:
            tk.Label(frame, text="none", bg=CARD, fg=TEXT, font=F(9, italic=True)).pack(anchor="w")
        for origin in origins:
            line = tk.Frame(frame, bg=CARD)
            line.pack(anchor="w")
            tk.Label(line, text=origin, bg=CARD, fg=TEXT, font=F(9, mono=True)).pack(side="left")
            app._flat_btn(line, "Revoke", lambda o=origin: (app.revoke_ollama_consent(o), render()), padx=8).pack(side="left", padx=6)

    render()


def open_settings(app):
    """Open Settings in its own compact two-column window so the main window never overflows."""
    existing = getattr(app, "_settings_win", None)
    if existing is not None:
        try:
            if existing.winfo_exists():
                existing.deiconify()
                existing.lift()
                existing.focus_force()
                return existing
        except Exception:
            pass

    F = app._font
    win = tk.Toplevel(app.root)
    win.title("Auto Solve — Settings")
    win.configure(bg=BG)
    win.attributes("-topmost", True)
    win.resizable(False, False)
    app._settings_win = win

    def on_close():
        app._settings_win = None
        win.destroy()

    win.protocol("WM_DELETE_WINDOW", on_close)

    body = tk.Frame(win, bg=BG)
    body.pack(fill="both", expand=True, padx=12, pady=12)

    left = tk.Frame(body, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
    left.pack(side="left", fill="both", expand=True, padx=(0, 6))

    tk.Label(left, text="GENERAL", bg=CARD, fg=MUTED, font=F(9, bold=True)).pack(anchor="w", padx=10, pady=(8, 4))
    tk.Label(left, text="Model AI", bg=CARD, fg=MUTED, font=F(9, italic=True)).pack(anchor="w", padx=10)
    ttk.Combobox(
        left,
        textvariable=app.model_var,
        values=list(MODELS),
        state="readonly",
        style="D.TCombobox",
    ).pack(fill="x", padx=10, pady=(2, 8))

    hk_row = tk.Frame(left, bg=CARD)
    hk_row.pack(fill="x", padx=10, pady=(0, 6))
    tk.Label(hk_row, text="Hotkey", bg=CARD, fg=MUTED, font=F(9, italic=True)).pack(side="left")
    hk_box = ttk.Combobox(hk_row, textvariable=app.hk_var, values=HOTKEYS, width=11, style="D.TCombobox")
    hk_box.pack(side="left", padx=8)
    hk_box.bind("<<ComboboxSelected>>", lambda _e: app._bind_hotkey(app.hk_var.get()))
    app._flat_btn(hk_row, "Set", lambda: app._bind_hotkey(app.hk_var.get()), padx=10, pady=3).pack(side="left")

    row = tk.Frame(left, bg=CARD)
    row.pack(fill="x", padx=10, pady=(0, 6))
    for txt, var in (("Auto loop", app.loop_var), ("Sound", app.sound_var)):
        tk.Checkbutton(
            row,
            text=txt,
            variable=var,
            bg=CARD,
            fg=TEXT,
            selectcolor=CARD2,
            activebackground=CARD,
            activeforeground=ORANGE,
            font=F(10),
        ).pack(side="left", padx=(0, 8))
    tk.Label(row, text="delay (s)", bg=CARD, fg=MUTED, font=F(9, italic=True)).pack(side="left")
    tk.Spinbox(
        row,
        from_=0.5,
        to=30,
        increment=0.5,
        width=4,
        textvariable=app.delay_var,
        bg=CARD2,
        fg=TEXT,
        buttonbackground=CARD,
        relief="flat",
        font=F(9),
    ).pack(side="left", padx=4)

    tk.Frame(left, height=1, bg=BORDER).pack(fill="x", padx=10, pady=4)
    build_privacy(app, left)

    right = tk.Frame(body, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
    right.pack(side="left", fill="both", expand=True, padx=(6, 0))

    tk.Label(right, text="API KEYS", bg=CARD, fg=MUTED, font=F(9, bold=True)).pack(anchor="w", padx=10, pady=(8, 4))
    for pr, info in PROVIDERS.items():
        if pr == "ollama":
            continue
        tk.Label(
            right,
            text=f"{info['label']}  ({info['hint']})",
            bg=CARD,
            fg=MUTED,
            font=F(8, italic=True),
            anchor="w",
        ).pack(fill="x", padx=10)
        tk.Entry(
            right,
            textvariable=app.key_vars[pr],
            show="•",
            bg=CARD2,
            fg=TEXT,
            width=30,
            insertbackground=TEXT,
            relief="flat",
            font=F(10, mono=True),
        ).pack(fill="x", padx=10, pady=(0, 6), ipady=3)
    app._flat_btn(right, "Save keys", app.save_keys, padx=10, pady=4).pack(anchor="e", padx=10, pady=(4, 10))

    try:
        app.root.update_idletasks()
        win.update_idletasks()
        rx, ry = app.root.winfo_rootx(), app.root.winfo_rooty()
        rw = app.root.winfo_width()
        ww, sw = win.winfo_reqwidth(), win.winfo_screenwidth()
        x = rx + rw + 12 if rx + rw + ww + 24 <= sw else max(12, rx - ww - 12)
        y = max(12, ry)
        win.geometry(f"+{x}+{y}")
    except Exception:
        pass
    return win


def delete_all(app):
    if messagebox.askyesno("Delete data", "Delete all saved history, statistics and the question bank?", parent=app.root):
        app.solver.running.clear()
        failed = [n for n, ok in (("history", app.history.clear()), ("statistics", app.solver.metrics.clear())) if not ok]
        if failed:  # a file that is locked or read-only is still there: say so instead of reporting a delete that did not happen
            messagebox.showwarning(
                "Delete data", f"Could not delete: {', '.join(failed)}. Close other programs using the files and try again.", parent=app.root
            )
        app.solver.cache.clear()
        if hasattr(app.solver, "phash_cache"):
            app.solver.phash_cache.clear()
        app.solver.last = None
        if app.solver.bank is not None:
            app.solver.bank.clear()
        elif os.path.exists(data_path(BANK_FILE)):  # bank switched off but its file is still on disk
            QuestionBank().clear()
        load_dynamic_weights([])
        app.log("History, statistics and the question bank were deleted.")


def ask_consent(root, providers):
    names = ", ".join(PROVIDERS[p]["label"] for p in providers)
    return messagebox.askyesno(
        "Send screen content to the cloud?",
        f"The captured screen area, and text read from it, will be sent to: {names}.\n\n"
        "Their own privacy terms apply. You can change this under Settings > Privacy.\n\nAllow?",
        parent=root,
    )
