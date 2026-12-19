"""Tkinter front end. It never calls an AI API for answers: that is the Solver's job."""

import os
import queue
import re
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

import keyboard

from autoquiz.capture.ocr import HAS_OCR, HAS_PYTESS
from autoquiz.capture.screen import grab, set_window_exclude_from_capture
from autoquiz.core.config import (
    CAPTURE_MODES,
    CAPTURE_SETTLE_DELAY,
    CLOUD_PROVIDERS,
    DEFAULT_HOTKEY,
    MODELS,
    MODES,
    PROVIDERS,
    capture_exclude_self,
    classify_endpoint,
    endpoint_origin,
    ollama_base,
    poll_interval_ms,
)
from autoquiz.core.logger import redact
from autoquiz.core.sound import sfx
from autoquiz.engine.pipeline import Solver
from autoquiz.engine.stats import load_dynamic_weights
from autoquiz.providers import registry
from autoquiz.storage.config_store import load_cfg, save_cfg
from autoquiz.storage.history_store import HistoryStore
from autoquiz.storage.question_bank import QuestionBank
from autoquiz.storage.secrets import SecretStore, system_backend
from autoquiz.ui.dashboard import show_dashboard
from autoquiz.ui.region import open_selector
from autoquiz.ui.settings import ask_consent, open_settings
from autoquiz.ui.theme import (
    BG,
    BORDER,
    BRICK,
    BRICK_HI,
    BRICK_RUN,
    CARD,
    CARD2,
    CREDIT,
    FONTS,
    GREEN,
    MUTED,
    ORANGE,
    SPIN,
    TEXT,
    UI_SCALE,
    pick_fonts,
)


class App:
    def __init__(self, root):
        self.root = root
        root.title("Auto Solve  ⚡")
        root.configure(bg=BG)
        root.attributes("-topmost", True)
        root.resizable(False, False)

        pick_fonts(root)
        self.cfg = load_cfg()
        ollama_host = (self.cfg.get("ollama_host") or "").strip()
        if ollama_host:
            os.environ.setdefault("OLLAMA_HOST", ollama_host)
        self.secrets = SecretStore(self.cfg, system_backend())
        if self.secrets.migrate([PROVIDERS[p]["cfg"] for p in CLOUD_PROVIDERS]):
            save_cfg(self.cfg)
        try:
            days = int(self.cfg.get("history_days", 0))
        except (TypeError, ValueError):
            days = 0
        self.history = HistoryStore(enabled=bool(self.cfg.get("history_enabled", True)), retention_days=days)
        self.history.purge_expired()
        self._tick = 0
        self.q = queue.Queue()
        self._worker = None
        self.selecting = False
        self.region = self.cfg.get("region")
        self.presets: dict[str, object] = dict(self.cfg.get("region_presets") or {})
        self.ollama_name = None
        self.hotkey = self.cfg.get("hotkey", DEFAULT_HOTKEY)
        self._hotkey_ref = None
        self.solver = Solver(
            capture=self._hide_and_grab,
            history=self.history,
            events=self.q,
            sound=sfx,
            preferred_local=(self.cfg.get("ollama_model") or "").strip(),
            hybrid=True,
            bank=QuestionBank() if self.cfg.get("question_bank") else None,
            ollama_consent=lambda origin: origin in self.cfg.get("ollama_remote_consent", []),
        )

        self._style()
        self._build()
        if HAS_PYTESS and not HAS_OCR:
            self.log("pytesseract found, but Tesseract-OCR was not.")
        elif not HAS_PYTESS:
            self.log("OCR off: run 'py -m pip install pytesseract' and install Tesseract-OCR to enable it.")
        if not self.secrets.secure:
            self.log("WARNING: no system credential store; API keys would be saved as plain text.")
        self._bind_hotkey(self.hotkey)
        self.root.after(poll_interval_ms(self.solver.running.is_set()), self._poll)
        root.protocol("WM_DELETE_WINDOW", self._on_close)
        load_dynamic_weights(self.history.read())
        threading.Thread(target=self._ollama_init, daemon=True).start()
        threading.Thread(target=self._bg_refresh, daemon=True).start()

    def _on_close(self):
        close = getattr(self.solver, "close", None)
        if callable(close):
            close()
        else:
            self.solver.running.clear()
        if self._hotkey_ref is not None:
            try:
                keyboard.remove_hotkey(self._hotkey_ref)
            except Exception:
                pass
            self._hotkey_ref = None
        self.solver.metrics.save()
        self.root.destroy()

    def allowed(self):
        return [p for p in self.cfg.get("consent", []) if p in CLOUD_PROVIDERS]

    def _ensure_consent(self, keys):
        """Nothing goes to a provider the user has not agreed to. Asked once per new provider."""
        asked = self.cfg.get("consent_asked", [])
        new = [p for p in CLOUD_PROVIDERS if keys.get(p) and p not in asked]
        if not new:
            return True
        agreed = ask_consent(self.root, new)
        self.cfg["consent_asked"] = asked + new
        if agreed:
            self.cfg["consent"] = self.allowed() + new
        save_cfg(self.cfg)
        for provider in new:
            self.allow_vars[provider].set(agreed)
        return True

    def _ensure_ollama_consent(self):
        """A non-local Ollama (LAN included) gets the screen only after an explicit yes, asked once per address."""
        origin = endpoint_origin(ollama_base())
        asked = self.cfg.get("ollama_remote_asked", [])
        if classify_endpoint(origin) == "loopback" or origin in asked:
            return
        plain = " It is not encrypted (http)." if origin.startswith("http://") else ""
        agreed = messagebox.askyesno(
            "Send screen content to another computer?",
            f"Ollama is set to {origin}, which is not this computer.{plain}\n\n"
            "The captured screen area, and text read from it, would be sent there. Allow?",
            parent=self.root,
        )
        self.cfg["ollama_remote_asked"] = asked + [origin]
        if agreed:
            self.cfg["ollama_remote_consent"] = self.cfg.get("ollama_remote_consent", []) + [origin]
            threading.Thread(target=self._ollama_init, daemon=True).start()
        save_cfg(self.cfg)

    def save_consent(self):
        self.cfg["consent"] = [p for p, v in self.allow_vars.items() if v.get()]
        asked = self.cfg.get("consent_asked", [])
        self.cfg["consent_asked"] = [p for p in CLOUD_PROVIDERS if p in asked or p in self.cfg["consent"] or self.get_key(p)]
        save_cfg(self.cfg)
        self._privacy_changed()

    def _privacy_changed(self):
        self.solver.cache.clear()
        if hasattr(self.solver, "phash_cache"):
            self.solver.phash_cache.clear()
        if self.solver.running.is_set():
            self.solver.running.clear()
            self.log("Privacy settings changed: stopped the running request.")

    def ollama_consents(self):
        return list(self.cfg.get("ollama_remote_consent", []))

    def revoke_ollama_consent(self, origin):
        """Effective on the next request (the Solver asks cfg every time). A request already on the wire cannot be recalled.
        The origin is also forgotten as 'asked', so the next Start asks again instead of silently refusing."""
        for key in ("ollama_remote_consent", "ollama_remote_asked"):
            self.cfg[key] = [o for o in self.cfg.get(key, []) if o != origin]
        save_cfg(self.cfg)
        self.log(f"Revoked: nothing more is sent to Ollama at {origin}.")
        self._privacy_changed()

    def save_privacy(self):
        try:
            days = max(0, min(3650, int(self.retention_var.get())))
        except ValueError:
            days = 0
        self.history.enabled, self.history.retention_days = bool(self.history_var.get()), days
        self.cfg["history_enabled"], self.cfg["history_days"] = self.history.enabled, days
        want_bank = bool(self.bank_var.get())
        if want_bank and self.solver.bank is None:
            self.solver.bank = QuestionBank()
        elif not want_bank and self.solver.bank is not None:
            self.solver.bank.close()
            self.solver.bank = None
        self.cfg["question_bank"] = want_bank
        save_cfg(self.cfg)
        removed = self.history.purge_expired()
        if removed:
            load_dynamic_weights(self.history.read())
        self.log(f"Privacy saved. Expired history rows removed: {removed}")

    def mark(self, ok):
        final = (self.solver.last or {}).get("final", "")
        if not final:
            self.log("No result to grade yet.")
            return
        if not self.solver.mark(ok):
            return
        self.log(f"Recorded: {'CORRECT' if ok else 'WRONG'} for '{final[:40]}'")

    def copy_answer(self, _event=None):
        txt = self.ans_lbl.cget("text")
        if txt and txt not in ("—", "…", "(pick by position)"):
            self.root.clipboard_clear()
            self.root.clipboard_append(txt)
            self.log("Copied: " + (txt[:40] + "..." if len(txt) > 40 else txt))

    def _ollama_init(self):
        t = self.solver.ollama_target(fresh=True)
        if not t:
            self.log("Ollama is not running or has no model. Open Ollama, then run: ollama pull qwen2.5vl")
        else:
            self.ollama_name = t[1]
            self.log(f"Ollama: using {t[1]} ({t[2]}), loading into RAM...")
            try:
                registry.get("ollama").warm_up(t[1])
                self.log("Ollama: ready.")
            except Exception as e:
                self.log(f"Ollama failed to load model: {e}")
        self.q.put(("keys", None))

    def _warm_cloud(self, keys=None):
        """Warm up TLS/HTTP connections to allowed cloud providers; sends no content."""
        closed = getattr(self.solver, "_closed", None)
        if closed is not None and closed.is_set():
            return
        allowed = self.allowed()
        key_map = keys if keys is not None else {p: self.get_key(p) for p in CLOUD_PROVIDERS}
        registry.warm_allowed_providers(allowed, key_map, providers=CLOUD_PROVIDERS, stop=closed)

    def _bg_refresh(self):
        """Warm up connections to allowed providers (no content is sent) every ~25 s and watch local models."""
        self._warm_cloud()
        while not self.solver._closed.wait(25.0):
            self._warm_cloud()
            t = self.solver.ollama_target(fresh=True)
            new_name = t[1] if t else None
            if new_name != self.ollama_name:
                self.ollama_name = new_name
                self.q.put(("keys", None))

    def _btn_label(self, running=False):
        hk = self.hotkey.upper()
        return f"■ Stop ({hk})" if running else f"⚡ Solve now ({hk})"

    def _bind_hotkey(self, new_key):
        new_key = (new_key or DEFAULT_HOTKEY).strip().lower()

        def add(key):
            return keyboard.add_hotkey(key, lambda: self.root.after(0, self.toggle), suppress=False)

        had_old = self._hotkey_ref is not None
        if had_old:
            try:
                keyboard.remove_hotkey(self._hotkey_ref)
            except Exception:
                pass
            self._hotkey_ref = None
        try:
            self._hotkey_ref = add(new_key)
        except Exception as e:
            self.log(f"Could not bind key '{new_key}': {e}")
            if had_old:
                try:
                    self._hotkey_ref = add(self.hotkey)
                    self.log(f"Kept previous hotkey: {self.hotkey.upper()}")
                except Exception:
                    pass
            return
        self.hotkey = new_key
        self.cfg["hotkey"] = new_key
        save_cfg(self.cfg)
        self.btn.config(text=self._btn_label(self.solver.running.is_set()))
        self.log(f"Active hotkey: {self.hotkey.upper()}")

    def _style(self):
        st = ttk.Style()
        st.theme_use("clam")
        st.configure(
            "D.TCombobox",
            fieldbackground=CARD2,
            background=CARD2,
            foreground=TEXT,
            arrowcolor=ORANGE,
            bordercolor=BORDER,
            lightcolor=BORDER,
            darkcolor=BORDER,
            padding=5,
        )
        st.map(
            "D.TCombobox",
            fieldbackground=[("readonly", CARD2)],
            foreground=[("readonly", TEXT)],
            selectbackground=[("readonly", CARD2)],
            selectforeground=[("readonly", TEXT)],
        )
        ro = self.root.option_add
        ro("*TCombobox*Listbox.background", CARD2)
        ro("*TCombobox*Listbox.foreground", TEXT)
        ro("*TCombobox*Listbox.selectBackground", BRICK)
        ro("*TCombobox*Listbox.selectForeground", TEXT)
        ro("*TCombobox*Listbox.font", (FONTS["serif"], 10))
        ro("*TCombobox*font", (FONTS["serif"], 10))

    def _font(self, size=10, bold=False, italic=False, mono=False):
        f = [FONTS["mono"] if mono else FONTS["serif"], max(7, round(size * UI_SCALE))]
        if bold:
            f.append("bold")
        if italic:
            f.append("italic")
        return tuple(f)

    def _flat_btn(self, parent, text, cmd, bg=BORDER, hi=None, fg=TEXT, size=9, **kw):
        hi = hi or "#3d4a70"
        b = tk.Button(
            parent,
            text=text,
            command=cmd,
            bg=bg,
            fg=fg,
            activebackground=hi,
            activeforeground=fg,
            relief="flat",
            bd=0,
            cursor="hand2",
            font=self._font(size, bold=True),
            **kw,
        )
        b.bind("<Enter>", lambda _e: b.config(bg=hi))
        b.bind("<Leave>", lambda _e: b.config(bg=bg))
        return b

    def _panel(self, parent, **pack):
        f = tk.Frame(parent, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        f.pack(fill="x", padx=12, **pack)
        return f

    def _build(self):
        r = self.root
        F = self._font

        # --- title ---
        head = tk.Frame(r, bg=BG)
        head.pack(fill="x", pady=(10, 0))
        tk.Label(head, text="⚡ Auto Solve", font=F(22, bold=True), fg=ORANGE, bg=BG).pack()
        tk.Label(head, text="AI QuizSolver", font=F(9, italic=True), fg=MUTED, bg=BG).pack()
        tk.Label(r, text="─────  ◆  ─────", font=F(9), fg=BORDER, bg=BG).pack(pady=(2, 8))

        # --- status bar: key / OCR ---
        ban = self._panel(r, pady=(0, 8))
        self.key_lbl = tk.Label(ban, bg=CARD, fg=GREEN, font=F(9, bold=True))
        self.key_lbl.pack(side="left", padx=10, pady=6)
        tk.Label(
            ban,
            bg=CARD,
            fg=GREEN if HAS_OCR else MUTED,
            font=F(9, italic=True),
            text="OCR: ON" if HAS_OCR else "OCR: OFF",
        ).pack(side="right", padx=10)

        # --- main button ---
        self.btn = tk.Button(
            r,
            text=self._btn_label(False),
            command=self.toggle,
            bg=BRICK,
            fg=TEXT,
            activebackground=BRICK_HI,
            activeforeground=TEXT,
            relief="flat",
            font=F(14, bold=True),
            pady=7,
            cursor="hand2",
            bd=0,
        )
        self.btn.pack(fill="x", padx=12, pady=(0, 7))
        self.btn.bind("<Enter>", lambda _e: self.solver.running.is_set() or self.btn.config(bg=BRICK_HI))
        self.btn.bind("<Leave>", lambda _e: self.solver.running.is_set() or self.btn.config(bg=BRICK))

        # --- answer box ---
        ans = self._panel(r, pady=(0, 6))
        inner = tk.Frame(ans, bg=CARD)
        inner.pack(fill="x", padx=10, pady=(10, 4))
        self.ans_num = tk.Label(
            inner,
            text="·",
            font=F(28, bold=True),
            fg=TEXT,
            bg=BRICK,
            width=2,
        )
        self.ans_num.pack(side="left", padx=(0, 10), fill="y")

        self.ans_lbl = tk.Label(
            inner, text="—", font=F(13, bold=True), fg=ORANGE, bg=CARD, wraplength=215, justify="left", anchor="w", cursor="hand2"
        )
        self.ans_lbl.pack(side="left", fill="both", expand=True)
        self.ans_lbl.bind("<Button-1>", self.copy_answer)
        self.conf_lbl = tk.Label(
            ans,
            text="Confidence: —",
            font=F(8, bold=True),
            fg=MUTED,
            bg=CARD,
            anchor="w",
        )
        self.conf_lbl.pack(fill="x", padx=12, pady=(0, 8))

        fb = tk.Frame(r, bg=BG)
        fb.pack(pady=(0, 8))
        self._flat_btn(fb, "✓ Correct", lambda: self.mark(True), bg="#1a5c2a", hi="#22773a", padx=14, pady=3).pack(side="left", padx=4)
        self._flat_btn(fb, "✗ Wrong", lambda: self.mark(False), bg="#7a2234", hi="#922b3f", padx=14, pady=3).pack(side="left", padx=4)

        # --- mode ---
        mrow = self._panel(r, pady=(0, 8))
        tk.Label(mrow, text="Mode", bg=CARD, fg=MUTED, font=F(9, italic=True)).pack(anchor="w", padx=10, pady=(6, 0))
        self.mode_var = tk.StringVar(value=MODES[1])
        ttk.Combobox(
            mrow,
            textvariable=self.mode_var,
            values=MODES,
            state="readonly",
            style="D.TCombobox",
        ).pack(fill="x", padx=10, pady=(2, 8))

        # --- capture area ---
        crow = self._panel(r, pady=(0, 8))
        tk.Label(crow, text="Capture area", bg=CARD, fg=MUTED, font=F(9, italic=True)).pack(anchor="w", padx=10, pady=(6, 0))
        cline = tk.Frame(crow, bg=CARD)
        cline.pack(fill="x", padx=10, pady=(2, 8))
        saved = self.cfg.get("capture_mode")
        self.capture_var = tk.StringVar(value=saved if saved in CAPTURE_MODES else CAPTURE_MODES[0])
        cap_box = ttk.Combobox(
            cline,
            textvariable=self.capture_var,
            values=CAPTURE_MODES,
            state="readonly",
            width=16,
            style="D.TCombobox",
        )
        cap_box.pack(side="left", fill="x", expand=True)
        cap_box.bind("<<ComboboxSelected>>", lambda _e: self._on_capture_mode())
        self._flat_btn(cline, "Select", self.select_region, padx=8, pady=3).pack(side="left", padx=(8, 0))
        pline = tk.Frame(crow, bg=CARD)
        pline.pack(fill="x", padx=10, pady=(0, 8))
        self.preset_var = tk.StringVar()
        self.preset_box = ttk.Combobox(
            pline,
            textvariable=self.preset_var,
            values=list(self.presets),
            state="readonly",
            width=16,
            style="D.TCombobox",
        )
        self.preset_box.pack(side="left", fill="x", expand=True)
        self.preset_box.bind("<<ComboboxSelected>>", lambda _e: self._on_preset())
        self._flat_btn(pline, "Delete", self._delete_preset, padx=8, pady=3).pack(side="left", padx=(8, 0))

        # --- settings & privacy state (edited in a separate window) ---
        self._settings_win = None
        self.model_var = tk.StringVar(value=list(MODELS)[0])
        self.hk_var = tk.StringVar(value=self.hotkey)
        self.loop_var = tk.BooleanVar(value=False)
        self.sound_var = tk.BooleanVar(value=True)
        self.delay_var = tk.DoubleVar(value=1.5)
        self.key_vars = {pr: tk.StringVar(value=self.secrets.get_saved(info["cfg"])) for pr, info in PROVIDERS.items() if pr != "ollama"}
        self.allow_vars = {p: tk.BooleanVar(value=p in self.allowed()) for p in CLOUD_PROVIDERS}
        self.history_var = tk.BooleanVar(value=self.history.enabled)
        self.retention_var = tk.StringVar(value=str(self.history.retention_days))
        self.bank_var = tk.BooleanVar(value=self.solver.bank is not None)
        self._refresh_key_label()

        # --- settings & statistics buttons ---
        nav = tk.Frame(r, bg=BG)
        nav.pack(fill="x", padx=16, pady=(2, 6))
        self.settings_btn = self._flat_btn(
            nav,
            "⚙ Settings",
            lambda: open_settings(self),
            bg=CARD,
            hi="#1e2440",
            fg=MUTED,
            pady=5,
        )
        self.settings_btn.pack(side="left", fill="x", expand=True, padx=(0, 4))
        self.stats_btn = self._flat_btn(
            nav,
            "☰ Model stats",
            lambda: show_dashboard(self.root, self.history, self.solver.metrics),
            bg=CARD,
            hi="#1e2440",
            fg=MUTED,
            pady=5,
        )
        self.stats_btn.pack(side="left", fill="x", expand=True, padx=(4, 0))

        # --- status + log ---
        self.status = tk.Label(
            r,
            text="Ready",
            bg=BG,
            fg=MUTED,
            font=F(9, italic=True),
            wraplength=285,
            justify="left",
            anchor="w",
        )
        self.status.pack(fill="x", padx=18)
        self.log_open = bool(self.cfg.get("ui_log_open", True))
        self.log_btn = tk.Button(
            r,
            command=self._toggle_log,
            bg=BG,
            fg=MUTED,
            activebackground=BG,
            activeforeground=ORANGE,
            relief="flat",
            bd=0,
            anchor="w",
            cursor="hand2",
            font=F(9, bold=True),
        )
        self.log_btn.pack(fill="x", padx=18, pady=(4, 0))
        self.log_box = tk.Text(
            r,
            height=5,
            width=38,
            bg=CARD2,
            fg=MUTED,
            relief="flat",
            font=F(8, mono=True),
            state="disabled",
            highlightbackground=BORDER,
            highlightthickness=1,
        )

        # --- footer ---
        foot = tk.Frame(r, bg=BG)
        foot.pack(fill="x", side="bottom")
        tk.Label(foot, text="◆", font=F(9), fg=BORDER, bg=BG).pack(side="left", padx=(16, 0), pady=(2, 8))
        tk.Label(
            foot,
            text=CREDIT,
            font=F(8, italic=True),
            fg=MUTED,
            bg=BG,
        ).pack(side="right", padx=(0, 14), pady=(2, 8))

        self._apply_log()

    def _on_capture_mode(self):
        self.cfg["capture_mode"] = self.capture_var.get()
        save_cfg(self.cfg)
        if self.capture_var.get() == CAPTURE_MODES[1] and not self.region:
            self.select_region()

    def _store_presets(self):
        self.cfg["region_presets"] = self.presets
        self.preset_box["values"] = list(self.presets)
        save_cfg(self.cfg)

    def _on_preset(self):
        region = self.presets.get(self.preset_var.get())
        if region:
            self.region = region
            self.cfg["region"] = region
            self.capture_var.set(CAPTURE_MODES[1])
            self.cfg["capture_mode"] = CAPTURE_MODES[1]
            save_cfg(self.cfg)

    def _delete_preset(self):
        if self.presets.pop(self.preset_var.get(), None) is not None:
            self.preset_var.set("")
            self._store_presets()

    def select_region(self, then=None):
        """Cover the screen with a screenshot so the user can drag to select a region."""
        if self.selecting:
            return
        if self.solver.running.is_set():
            self.log("Solving in progress. Press Stop before selecting a region.")
            return
        self.selecting = True
        self.root.withdraw()
        self.root.after(200, lambda: open_selector(self, then))

    def _close_selector(self, win, region, then):
        if win is not None:
            win.destroy()
        self.root.deiconify()
        self.root.attributes("-topmost", True)
        self.selecting = False
        if region:
            self.region = region
            self.cfg["region"] = region
            self.capture_var.set(CAPTURE_MODES[1])
            self.cfg["capture_mode"] = CAPTURE_MODES[1]
            n = len(self.presets) + 1
            while f"Region {n}" in self.presets:  # shortcut: auto-named, no rename; add a rename box if users want it
                n += 1
            self.presets[f"Region {n}"] = region
            self.preset_var.set(f"Region {n}")
            self._store_presets()
            self.log(f"Capture region saved as preset 'Region {n}'.")
            if then:
                self.root.after(200, then)
        elif not self.region:
            self.capture_var.set(CAPTURE_MODES[0])
            self.cfg["capture_mode"] = CAPTURE_MODES[0]
            save_cfg(self.cfg)

    def _toggle_log(self):
        self.log_open = not self.log_open
        self.cfg["ui_log_open"] = self.log_open
        save_cfg(self.cfg)
        self._apply_log()

    def _apply_log(self):
        if self.log_open:
            self.log_box.pack(fill="x", padx=16, pady=(2, 4), after=self.log_btn)
            self.log_btn.config(text="▾ Log")
        else:
            self.log_box.pack_forget()
            self.log_btn.config(text="▸ Log")

    def _flash(self, step):
        try:
            if step == 0:
                self.ans_num.config(bg=BRICK_HI)
                self.root.after(80, lambda: self._flash(1))
            else:
                self.ans_num.config(bg=BRICK)
        except Exception:
            pass

    def set_confidence(self, conf):
        if conf is None:
            self.conf_lbl.config(text="Confidence: —", fg=MUTED)
            return
        color = GREEN if conf >= 80 else (ORANGE if conf >= 60 else "#ff6b6b")
        self.conf_lbl.config(text=f"Confidence: {conf}%", fg=color)

    def set_answer(self, val):
        m = re.match(r"^\s*(?:Option\s*([1-6])|([1-6])\)\s*(.*))$", val or "", re.S)
        if m:
            num = m.group(1) or m.group(2)
            body = (m.group(3) or "").strip() if m.group(2) else ""
            self.ans_num.config(text=num, bg=BRICK)
            self.ans_lbl.config(text=body or "(pick by position)", fg=ORANGE)
            self._flash(0)
        else:
            self.ans_num.config(text="·", bg=BORDER)
            self.ans_lbl.config(text=val, fg=ORANGE if val not in ("…", "—") else MUTED)
            if val in ("…", "—"):
                self.set_confidence(None)

    def get_key(self, p):
        if p == "ollama":
            return "local"
        info = PROVIDERS[p]
        return self.secrets.get(info["cfg"], info["env"])

    def _refresh_key_label(self):
        parts, any_key = [], False
        for p, info in PROVIDERS.items():
            ok = bool(self.get_key(p))
            if p == "ollama":
                ok = bool(self.ollama_name)
            else:
                any_key = any_key or ok
            parts.append(f"{info['label'].split(' ')[0]} {'✓' if ok else '✗'}")
        self.key_lbl.config(text="Key: " + "  ".join(parts), fg=GREEN if any_key else "#ff6b6b")

    def save_keys(self):
        secure = True
        for p, info in PROVIDERS.items():
            if p in self.key_vars:
                secure = self.secrets.set(info["cfg"], self.key_vars[p].get()) and secure
        save_cfg(self.cfg)
        self._refresh_key_label()
        self.solver.cooldown.clear()
        threading.Thread(
            target=self._warm_cloud,
            args=({p: self.get_key(p) for p in CLOUD_PROVIDERS},),
            daemon=True,
        ).start()
        if secure:
            self.log("Keys saved in the system credential store.")
        elif self.secrets.secure:
            self.log("WARNING: could not save or remove key(s) in the credential store; using config fallback.")
        else:
            self.log("WARNING: no credential store, keys saved as PLAIN TEXT. Install 'keyring'.")

    def log(self, text):
        self.q.put(("log", redact(text, [self.get_key(p) for p in CLOUD_PROVIDERS])))

    def _poll(self):
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == "log":
                    self.log_box.config(state="normal")
                    self.log_box.insert("end", val + "\n")
                    self.log_box.see("end")
                    self.log_box.config(state="disabled")
                elif kind == "status":
                    self.status.config(text=val)
                elif kind == "answer":
                    self.set_answer(val)
                elif kind == "prelim":
                    self.set_answer(f"{val} (preliminary)")
                elif kind == "prelim_changed":
                    self._flash(0)
                    self.root.after(180, lambda: self._flash(0))
                elif kind == "confidence":
                    self.set_confidence(val)
                elif kind == "keys":
                    self._refresh_key_label()
                elif kind == "done":
                    self.btn.config(text=self._btn_label(False), bg=BRICK)
        except queue.Empty:
            pass
        if self.solver.running.is_set():
            self._tick += 1
            if self._tick % 3 == 0:
                self.btn.config(text=f"{self._btn_label(True)}  {SPIN[(self._tick // 3) % 4]}")

        self.root.after(poll_interval_ms(self.solver.running.is_set()), self._poll)

    def toggle(self):
        if self.selecting:
            return
        if self.solver.running.is_set():
            self.solver.running.clear()
            self.log("Stopping...")
            if self.sound_var.get():
                sfx("stop")
            return
        if self._worker is not None and self._worker.is_alive():
            self.log("Still stopping, try again in a moment.")
            return
        use_region = self.capture_var.get() == CAPTURE_MODES[1]
        if use_region and not self.region:
            self.select_region(then=self.toggle)
            return
        keys = {p: self.get_key(p) for p in PROVIDERS}
        if not self._ensure_consent(keys):
            return
        self._ensure_ollama_consent()
        if not any(keys[p] for p in CLOUD_PROVIDERS if p in self.allowed()):
            self.log("No allowed cloud provider with a key. Only local Ollama will be used, if available.")

        try:
            delay = min(30.0, max(0.5, float(self.delay_var.get())))
        except (tk.TclError, ValueError):
            delay = 1.5
        self.solver.preferred_local = (self.cfg.get("ollama_model") or "").strip()
        self.solver.opts = {
            "keys": keys,
            "allowed": self.allowed(),
            "region": self.region if use_region else None,
            "model": self.model_var.get(),
            "mode": self.mode_var.get(),
            "loop": self.loop_var.get(),
            "delay": delay,
            "sound": self.sound_var.get(),
        }
        if self.solver.opts["sound"]:
            sfx("start")
        # Overlap TLS keep-warm with hiding the window and screen capture (sends no content).
        threading.Thread(
            target=self._warm_cloud,
            args=({p: keys[p] for p in CLOUD_PROVIDERS},),
            daemon=True,
        ).start()
        self.solver.running.set()
        self.btn.config(text=self._btn_label(True), bg=BRICK_RUN)
        self._worker = threading.Thread(target=self.solver.run, args=(self.loop_var.get(), delay), daemon=True)
        self._worker.start()

    def _set_alpha(self, value):
        for win in [self.root, *self.root.winfo_children()]:
            if isinstance(win, (tk.Tk, tk.Toplevel)):  # also the stats window
                win.attributes("-alpha", value)

    def _exclude_windows_from_capture(self) -> bool:
        """Opt-in Win32 WDA_EXCLUDEFROMCAPTURE across main and Toplevel windows; False falls back to hide+settle."""
        ok = True
        found = False
        for win in [self.root, *self.root.winfo_children()]:
            if isinstance(win, (tk.Tk, tk.Toplevel)):
                found = True
                try:
                    hwnd = int(win.winfo_id())
                except Exception:
                    return False
                if not set_window_exclude_from_capture(hwnd, True):
                    ok = False
        return found and ok

    def _hide_and_grab(self, region=None):
        want_wda = bool(self.cfg.get("capture_exclude_self", False)) or capture_exclude_self()
        if want_wda:
            ev_wda = threading.Event()
            excluded = [False]

            def _apply_wda():
                try:
                    excluded[0] = self._exclude_windows_from_capture()
                finally:
                    ev_wda.set()

            self.root.after(0, _apply_wda)
            ev_wda.wait(0.2)
            if excluded[0]:
                return grab(region)

        ev = threading.Event()

        def _hide():
            try:
                self._set_alpha(0.0)  # keep this app's own text out of the capture
                self.root.update_idletasks()
            finally:
                ev.set()

        self.root.after(0, _hide)
        ev.wait(0.5)
        time.sleep(CAPTURE_SETTLE_DELAY)  # let the screen repaint without this app
        try:
            return grab(region)
        finally:
            self.root.after(0, lambda: self._set_alpha(1.0))
