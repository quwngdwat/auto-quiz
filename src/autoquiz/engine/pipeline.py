"""The solving flow. Knows nothing about tkinter or any particular provider's protocol."""

import asyncio
import hashlib
import inspect
import logging
import queue
import re
import threading
import time
import weakref
from collections import Counter
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import Any

from autoquiz.capture.image_processor import to_data_url, to_fast_data_url
from autoquiz.capture.ocr import HAS_OCR, ocr_fallback
from autoquiz.core.config import (
    ACCURATE_DEADLINE,
    ALL_TARGETS,
    BACKUP,
    FAST_DEADLINE,
    FAST_TEXT_TARGETS,
    HARD_DEADLINE,
    MODELS,
    MODES,
    STRICT_DEADLINE,
    STRONG,
    WEIGHTS,
    async_publish,
    domain_effort,
    endpoint_origin,
    fast_effort,
    fast_timeout,
    is_local_endpoint,
    ollama_base,
    phash_ttl,
    prelim_enabled,
)
from autoquiz.core.exceptions import Cancelled, RateLimited
from autoquiz.core.logger import redact
from autoquiz.engine.judge import pick_judge
from autoquiz.engine.normalization import OPTION_RE, parse_options, resolve_answer, valid_answer, vote_key
from autoquiz.engine.prompts import FAST_TEXT_PROMPT, TEXT_PROMPT_HEAD, TRANSCRIBE_PROMPT, VISION_PROMPT
from autoquiz.engine.routing import effort_for_question, rank_targets_by_latency
from autoquiz.engine.stats import load_dynamic_weights
from autoquiz.engine.timing import Timeline
from autoquiz.engine.transcription import is_doubtful, transcribe
from autoquiz.engine.voting import confidence_score, early_stop, tally, wt
from autoquiz.pipeline import execute_hybrid_pipeline, parse_json_answer, run_sync
from autoquiz.providers.ollama_models import ollama_kind, ollama_models, ollama_rank
from autoquiz.providers.registry import call_llm
from autoquiz.storage.cache import PerceptualCache, Proof, TTLCache, compute_phash, semantic_fingerprint, thumbnail
from autoquiz.storage.history_store import HistoryStore
from autoquiz.storage.metrics import Metrics
from autoquiz.triage import TriageResult, classify_text, mentions_visual, run_fast_ocr_triage

PROMPT_VERSION = hashlib.sha256((VISION_PROMPT + TEXT_PROMPT_HEAD + TRANSCRIBE_PROMPT + FAST_TEXT_PROMPT).encode()).hexdigest()[:12]
_TIMING_LOG = logging.getLogger("autoquiz.timing")


def iter_done(jobs, timeout, tick: float | None = 0.2, next_wakeup: Callable[[float], float] | None = None):
    """Yield finished futures, plus None whenever the wakeup interval expires so the caller can check stop conditions.
    When `next_wakeup(remaining)` is given, it computes the exact wait instead of polling at a fixed tick."""
    end = time.time() + timeout
    waiting = set(jobs)
    while waiting and time.time() < end:
        remaining = max(0.0, end - time.time())
        wait_s = max(0.0, min(remaining, next_wakeup(remaining))) if next_wakeup is not None else min(remaining, tick or remaining)
        done, waiting = wait(waiting, timeout=wait_s, return_when=FIRST_COMPLETED)
        yield from done
        yield None


class Once:
    """Run an expensive function once, even when several threads ask at the same time."""

    def __init__(self, fn):
        self._fn, self._lock, self._done, self._value = fn, threading.Lock(), False, None

    def __call__(self):
        with self._lock:
            if not self._done:
                self._value, self._done = self._fn(), True
            return self._value


class Solver:
    """Events go to `self.q` as (kind, value): answer, status, log, done."""

    def __init__(
        self,
        capture: Callable,
        history=None,
        metrics=None,
        cache=None,
        llm=call_llm,
        events=None,
        sound=lambda kind: None,
        list_local_models=ollama_models,
        ocr_reader=ocr_fallback,
        has_ocr=HAS_OCR,
        preferred_local="",
        hybrid=False,
        phash_cache=None,
        bank=None,
        ollama_consent: Callable[[str], bool] | None = None,
    ):
        self.capture = capture
        self.history = history if history is not None else HistoryStore()
        self.metrics = metrics if metrics is not None else Metrics()
        me = weakref.ref(self)  # weak: a strong reference would make Solver <-> store a cycle that only the cyclic GC frees

        def storage_failed(msg: str) -> None:
            if (solver := me()) is not None:
                solver.log(f"Not saved to disk - {msg}. Answers still work, but this is lost.")

        for store in (self.history, self.metrics):  # a full or read-only disk shows up in the log panel, once per distinct error
            if store.failures.on_error is None:
                store.failures.on_error = storage_failed
        self.cache = cache if cache is not None else TTLCache()
        self.phash_cache = phash_cache if phash_cache is not None else PerceptualCache(ttl=phash_ttl())
        self.bank = bank  # offline question bank (opt-in), None = off
        self.ollama_consent = ollama_consent  # origin -> may the screen be sent to this non-local Ollama? None = never
        self._ollama_denied: set[str] = set()
        self.llm = llm
        self.q = events if events is not None else queue.Queue()
        self.sound = sound
        self.list_local_models = list_local_models
        self.ocr_reader, self.has_ocr = ocr_reader, has_ocr
        self.preferred_local = preferred_local
        self.hybrid = hybrid  # Fastest mode: OCR triage + async race first, the classic race as fallback
        self.running = threading.Event()
        self._closed = threading.Event()
        self.cooldown: dict[str, float] = {}
        self.opts: dict = {}
        self.last: dict[str, Any] | None = None
        self._cache_key = None
        self._phash_entry_id: int | None = None
        self._bank_id = None
        self._last_img = None
        self._ocr_read: tuple[Any, str] | None = None  # (screenshot, its OCR text): each screenshot is read at most once
        self._ocr_lock = threading.Lock()
        self.remember_thread: threading.Thread | None = None
        self._loop_key = None
        self._ol_names: list[str] = []
        self._secrets: tuple[str, ...] = ()
        self._pool: ThreadPoolExecutor | None = None
        self._pool_lock = threading.Lock()
        self._post_pool: ThreadPoolExecutor | None = None
        self._post_lock = threading.Lock()
        self._post_futures: list[Any] = []
        self._timeline: Timeline | None = None
        self._llm_first_byte = self._supports_kwarg(self.llm, "on_first_byte")
        self._llm_effort = self._supports_kwarg(self.llm, "effort")

    @staticmethod
    def _supports_kwarg(fn: Any, name: str) -> bool:
        try:
            params = inspect.signature(fn).parameters.values()
        except (TypeError, ValueError):
            return False
        return any(p.kind is inspect.Parameter.VAR_KEYWORD or p.name == name for p in params)

    def _get_pool(self, min_workers: int = 12) -> ThreadPoolExecutor:
        with self._pool_lock:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=max(12, min_workers), thread_name_prefix="autoquiz")
            return self._pool

    def _get_post_pool(self) -> ThreadPoolExecutor:
        with self._post_lock:
            if self._post_pool is None:
                self._post_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="autoquiz-post")
            return self._post_pool

    def flush_post(self, timeout: float = 5.0) -> None:
        """Wait for queued post-answer persistence / pHash proof jobs to finish."""
        with self._post_lock:
            futs = [f for f in self._post_futures if not f.done()]
            self._post_futures.clear()
        if futs:
            wait(futs, timeout=timeout)

    def close(self) -> None:
        self._closed.set()
        self.running.clear()
        self.flush_post(timeout=5.0)
        with self._post_lock:
            post_pool, self._post_pool = self._post_pool, None
        if post_pool is not None:
            post_pool.shutdown(wait=False)
        with self._pool_lock:
            pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)

    def log(self, text):
        self.q.put(("log", redact(text, self._secrets)))

    def _observe(self, name, event):
        self.metrics.add(name, event)

    def _call(
        self,
        provider,
        key,
        model,
        messages,
        raw=False,
        min_timeout=0,
        max_timeout=None,
        max_retries=None,
        json_reply=False,
        stop=None,
        on_delta=None,
        effort=None,
    ):
        name = f"{provider}/{model}"
        self._secrets = tuple(dict.fromkeys((*self._secrets, key))) if len(key) >= 8 else self._secrets
        if not self.running.is_set():
            raise Cancelled(f"{name}: stopped")
        kw = {
            "raw": raw,
            "min_timeout": min_timeout,
            "cancelled": lambda: not self.running.is_set() or bool(stop and stop()),
            "observer": self._observe,
        }
        if json_reply:
            kw["json_reply"] = True
        tl = self._timeline
        if on_delta is not None:
            if tl is not None:

                def _timed_delta(text, _cb=on_delta, _tl=tl, _name=name):
                    _tl.mark_first_delta(_name)
                    _cb(text)

                kw["on_delta"] = _timed_delta
            else:
                kw["on_delta"] = on_delta
        if tl is not None and self._llm_first_byte:
            kw["on_first_byte"] = lambda header_ms, _tl=tl, _name=name: _tl.mark_first_byte(_name, header_ms)
        if max_timeout is not None:
            kw["max_timeout"] = max_timeout
        if max_retries is not None:
            kw["max_retries"] = max_retries
        if effort is not None and self._llm_effort:
            kw["effort"] = effort
        if tl is not None:
            tl.mark_sent(name)
        try:
            result = self.llm(provider, key, model, messages, **kw)
        except Cancelled:
            raise
        except Exception:
            self.metrics.add(name, "fail")
            raise
        self.metrics.add(name, "ok")
        self.metrics.add(name, "seconds", result[2])
        self.metrics.record_latency(name, result[2] * 1000.0)
        if tl is not None:
            tl.mark_model_done(name, result[2] * 1000.0)
        return result

    def run(self, loop=False, delay=1.5):
        """Worker thread body."""
        self._loop_key = None
        try:
            while self.running.is_set():
                self.solve_once(skip_if_unchanged=loop)
                if not loop:
                    break
                end = time.time() + delay
                while time.time() < end and self.running.is_set():
                    time.sleep(0.1)
        except Exception as e:
            self.log(f"Error: {e}")
        finally:
            self.running.clear()
            self.metrics.save()
            self.q.put(("done", None))

    def mark(self, ok):
        """The user graded the last result. -> False when nothing to grade or history is disabled."""
        if not self.last:
            return False
        if not ok:
            if self._cache_key:
                self.cache.invalidate(self._cache_key)
            if self._phash_entry_id is not None:
                self.phash_cache.invalidate(self._phash_entry_id)
                self._phash_entry_id = None
            self._loop_key = None
        if self.bank is not None:
            if not ok and self._bank_id is not None:
                self._cache_op("Question bank update", self.bank.remove, self._bank_id)
                self._bank_id = None
            elif ok and self._bank_id is None and self._last_img is not None and self.has_ocr:
                # OCR takes 100+ ms: keep the click responsive
                self.remember_thread = threading.Thread(target=self._remember, args=(self._last_img, self.last["final"]), daemon=True)
                self.remember_thread.start()
        if not self.history.enabled:
            self.log("History is disabled; grade was not saved.")
            return False
        if not self.history.append({**self.last, "correct": bool(ok), "labeled_at": time.strftime("%Y-%m-%d %H:%M:%S")}):
            return False  # the reason is in the log panel; keep self.last so the user can grade again
        load_dynamic_weights(self.history.read())
        self.last = None
        return True

    def _cache_op(self, what, fn, *args):
        """A broken cache or question bank costs speed, never the answer: the failure is logged and treated as a miss."""
        try:
            return fn(*args)
        except Exception as e:
            self.log(f"{what} skipped ({type(e).__name__}: {e})")
            return None

    def _remember(self, img, answer):
        """Store a confirmed answer. Questions that need the picture (flowcharts, figures) are never stored."""
        try:
            text = self.ocr_reader(img)
            if self.bank is not None and classify_text(text) == "":
                self.bank.add(text, answer)
        except Exception as e:
            self.log(f"Question bank: could not save ({e})")

    def _screen_text(self, img) -> str:
        """OCR of the current screenshot, read once; "" when OCR is missing or fails (callers then fail closed)."""
        with self._ocr_lock:  # text-model workers, the caches and the question bank may ask at the same time
            if self._ocr_read is not None and self._ocr_read[0] is img:  # keyed by image: a late worker of an older solve cannot leak its text
                return self._ocr_read[1]
            try:
                text = self.ocr_reader(img) if self.has_ocr else ""
            except (OSError, RuntimeError, ValueError) as e:  # pytesseract errors are RuntimeError/OSError
                self.log(f"OCR failed ({type(e).__name__}); answering without local OCR text.")
                text = ""
            self._ocr_read = (img, text)
            if self._timeline is not None:
                self._timeline.mark("ocr_done")
            return text

    async def _triage(self, img) -> TriageResult:
        """Fast OCR triage, unless this Solver has OCR turned off (then the race simply uses vision)."""
        if not self.has_ocr:
            return TriageResult(False, "", 0.0, "ocr disabled")
        res = await run_fast_ocr_triage(img)
        if res.text:
            with self._ocr_lock:
                self._ocr_read = (img, res.text)
        if self._timeline is not None:
            self._timeline.mark("ocr_done")
        return res

    def _verify_screen(self, img) -> Proof | None:
        """Proof that this screenshot is the question the OCR read, or None (= cache miss).
        None for: no/failed OCR, unreadable or too short text, text that points at a figure or diagram."""
        text = self._screen_text(img)
        sem = None if mentions_visual(text) else semantic_fingerprint(text)
        return None if sem is None else (sem, thumbnail(img))

    def _answer_from_bank(self, img, o) -> bool:
        if self.bank is None or not self.has_ocr or not len(self.bank):
            return False
        text = self._screen_text(img)
        found = self._cache_op("Question bank lookup", self.bank.lookup, text) if classify_text(text) == "" else None
        if found is None:
            return False
        self._bank_id, answer, sim = found
        tl = self._timeline
        self.last = {
            "t": time.strftime("%Y-%m-%d %H:%M:%S"),
            "secs": 0,
            "mode": o["mode"],
            "final": answer,
            "answers": {"question bank": answer},
            "latency": {},
        }
        if tl is not None:
            tl.note = "bank"
            tl.mark("first_answer_shown")
            tl.mark("final_shown")
        self.q.put(("answer", answer))
        self.q.put(("confidence", None))
        self.q.put(("status", f"Done. From your question bank ({sim * 100:.1f}% similar)"))
        if o["sound"]:
            self.sound("ok")
        if tl is not None:
            tl.mark("publish_done")
            self.last["timing"] = tl.to_dict()
            _TIMING_LOG.info(tl.summary_line())
        return True

    def ollama_permitted(self) -> bool:
        """A loopback Ollama is always fine; any other host (LAN included) only after the user said yes."""
        base = ollama_base()
        if is_local_endpoint(base):
            return True
        origin = endpoint_origin(base)
        if self.ollama_consent is not None and self.ollama_consent(origin):
            return True
        if origin not in self._ollama_denied:  # say it once, not on every poll
            self._ollama_denied.add(origin)
            self.log(f"Ollama at {origin} is not on this computer: nothing is sent to it until you allow it.")
        return False

    def ollama_target(self, fresh=False):
        if not self.ollama_permitted():
            return None
        if fresh:
            self._ol_names = self.list_local_models()
        names = self._ol_names
        if not names:
            return None
        pref = self.preferred_local.strip()
        vision = [n for n in names if ollama_kind(n) == "vision"]
        pick = pref if pref in names else (min(vision, key=ollama_rank) if vision else names[0])
        return ("ollama", pick, ollama_kind(pick))

    def _solve_text(self, prov, model, key, tx_future, ocr, min_timeout, max_timeout=None, max_retries=None):
        text = None
        if tx_future is not None:
            try:
                reading = tx_future.result(timeout=min(22.0, max_timeout) if max_timeout is not None else 22)
                text = reading.text if reading else None
            except Exception:
                text = None
        if not text:
            text = ocr()
        if not text:
            raise RuntimeError(f"{prov}/{model}: no question text (needs vision/OCR)")
        if not self.running.is_set():
            raise RuntimeError(f"{prov}/{model}: stopped")
        return self._call(
            prov,
            key,
            model,
            [{"role": "user", "content": f"{TEXT_PROMPT_HEAD}\n\n{text}"}],
            min_timeout=min_timeout,
            max_timeout=max_timeout,
            max_retries=max_retries,
        )

    def _note_limit(self, future):
        """Record cooldowns even for requests that finish after we stopped waiting for them."""
        if not future.cancelled() and isinstance(future.exception(), RateLimited):
            e = future.exception()
            self.cooldown[e.name] = time.time() + e.wait

    def _pick_models(self, sel, keys):
        ol = self.ollama_target()
        if sel is not None and sel[0] == "ollama":
            if ol is None:
                self.log("Ollama is not running or has no model (open Ollama, run: ollama pull qwen2.5vl).")
            targets = [ol] if ol else []
        elif sel is None:
            targets = ALL_TARGETS + ([ol] if ol else [])
        else:
            targets = [sel]

        now = time.time()
        usable = []
        for prov, model, kind in targets:
            name = f"{prov}/{model}"
            if not keys.get(prov):
                continue
            if self.cooldown.get(name, 0) > now:
                if sel is not None:
                    self.log(f"{name}: rate limited, skipping (~{int(self.cooldown[name] - now)}s left)")
                continue
            usable.append((prov, model, kind))

        # Text models need the question as text: from local OCR, or transcribed by a vision model.
        def readable(models):
            if self.has_ocr or any(t[2] == "vision" for t in models):
                return models
            return [t for t in models if t[2] != "text"]

        if sel is None:
            main = readable([t for t in usable if f"{t[0]}/{t[1]}" not in BACKUP])
            if len(main) >= 2:
                return main
            if any(f"{t[0]}/{t[1]}" in BACKUP or t[0] == "ollama" for t in usable):
                self.log("Main models unavailable, using backup models/Ollama...")
        return readable(usable)

    def _verify(self, keys, tx_text, image_url=None, judge=None):
        """Tie-breaker: check every choice again using an independent model that has not voted yet."""
        ask = "\nCheck EVERY choice one by one (rule out wrong ones), then pick the single correct answer."
        if judge and len(judge) >= 2:
            prov, model = judge[0], judge[1]
            is_vision = len(judge) >= 3 and judge[2] == "vision" and image_url is not None
        else:
            prov, model = "groq", STRONG.split("/", 1)[1]
            is_vision = False
        if is_vision:
            content: object = [
                {"type": "text", "text": VISION_PROMPT + ask},
                {"type": "image_url", "image_url": {"url": image_url}},
            ]
        else:
            content = TEXT_PROMPT_HEAD + ask + "\n\n" + tx_text
        try:
            _n, ans, _dt = self._call(prov, keys[prov], model, [{"role": "user", "content": content}])
        except RateLimited as e:
            self.cooldown[e.name] = time.time() + e.wait
            self.log(f"[verify paused] {e}")
            return None
        except Exception as e:
            self.log(f"[verify error] {e}")
            return None
        return ans if valid_answer(ans) and (OPTION_RE.match(ans) or re.fullmatch(r"[1-6]", ans)) else None

    @staticmethod
    def _text_scale(reading, answers, readers, texts):
        """Text-only models cannot see the screen: trust them less when the copy may be wrong."""
        if not any(n in readers for n, _a in answers):
            return {}
        if reading is None or is_doubtful(reading) or "[FIGURE]" in reading.text:
            return {f"{p}/{m}": 0.5 for p, m, _k in texts}
        return {}

    def _submit_requests(self, pool, usable, img, keys, race, min_timeout, fast_req_timeout=None):
        vision = [t for t in usable if t[2] == "vision"]
        texts = [t for t in usable if t[2] == "text"]
        cloud_vision = [t for t in vision if t[0] != "ollama"]
        readers = {f"{p}/{m}" for p, m, _k in vision}
        fut_name = {}
        max_retries = 0 if (race and fast_req_timeout is not None) else None

        def submit(name, fn, *args, **kwargs):
            f = pool.submit(fn, *args, **kwargs)
            f.add_done_callback(self._note_limit)
            fut_name[f] = name

        has_ollama = len(vision) > len(cloud_vision)
        if race:
            fast_url = to_fast_data_url(img) if vision else None
            image_url, small_url = (fast_url if cloud_vision else None), (fast_url if has_ollama else None)
        else:
            # Encode compact JPEG (<=1024px) for Ollama concurrently with lossless PNG for cloud vision.
            small_fut = pool.submit(to_fast_data_url, img) if has_ollama else None
            image_url = to_data_url(img) if cloud_vision else None
            small_url = small_fut.result() if small_fut is not None else None

        for prov, model, _ in vision:
            data = small_url if prov == "ollama" else image_url
            submit(
                f"{prov}/{model}",
                self._call,
                prov,
                keys[prov],
                model,
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": VISION_PROMPT},
                            {"type": "image_url", "image_url": {"url": data}},
                        ],
                    }
                ],
                min_timeout=min_timeout,
                max_timeout=fast_req_timeout,
                max_retries=max_retries,
            )

        tx_future = None
        if vision and (texts or not race):

            def _rank(t):  # both Gemini first: Groq's free tier has few tokens per minute for images
                if t[0] == "gemini":
                    return 1 if "3.5" in t[1] else 0
                return 2 if t[0] == "groq" else 3

            def _tx_call(*a, **kw):
                return self._call(*a, max_timeout=fast_req_timeout, max_retries=max_retries, **kw)

            tx_list = sorted(cloud_vision, key=_rank) or vision
            tx_future = pool.submit(transcribe, keys, tx_list, image_url or small_url, self.cooldown, check=not race, llm=_tx_call)

        ocr = Once(lambda: self._screen_text(img))  # honours has_ocr=False, and shares the one read with the caches
        for prov, model, _ in texts:
            submit(
                f"{prov}/{model}",
                self._solve_text,
                prov,
                model,
                keys[prov],
                tx_future,
                ocr,
                min_timeout,
                fast_req_timeout,
                max_retries,
            )

        return fut_name, tx_future, image_url, readers, texts, cloud_vision

    def _collect_answers(self, fut_name, tx_future, readers, texts, race, strict, deadline, has_local, t_run):
        answers, winner, early_top = [], None, None
        pending = set(fut_name.values())
        raw, lat = {}, {}
        limit = deadline if strict or not has_local else 60

        def _next_wakeup(remaining: float) -> float:
            elapsed = time.time() - t_run
            # Wake at the next stop-condition boundary (slow=6s, transcript=12s, deadline), capped at 0.15s
            # so pressing Stop interrupts a running solve promptly.
            next_due = min(remaining, 0.15)
            for mark_s in (6.0, 12.0, deadline):
                if mark_s > elapsed:
                    next_due = min(next_due, mark_s - elapsed)
            return max(0.05, next_due)

        for fut in iter_done(list(fut_name), limit, next_wakeup=_next_wakeup):
            if not self.running.is_set():
                break
            if fut is None:  # periodic tick
                elapsed = time.time() - t_run
                if answers and elapsed > deadline:
                    break
                if race or strict or not pending:
                    continue
                slow = elapsed > 6.0
                if tx_future is not None and not tx_future.done() and elapsed < 12.0:
                    continue  # wait for the checked question text before trusting choice numbers
                try:
                    reading = tx_future.result(timeout=0) if tx_future is not None else None
                except Exception:
                    reading = None
                if is_doubtful(reading):
                    continue  # shaky copy: hear every model that sees the picture
                stop = early_stop(
                    answers,
                    parse_options(reading.text if reading else None),
                    pending,
                    slow,
                    self._text_scale(reading, answers, readers, texts),
                    readers,
                )
                if stop:
                    early_top = stop[0]
                    self.log(f"-> {stop[1]}, stopping early!")
                    break
                continue

            pending.discard(fut_name[fut])
            try:
                name, ans, dt = fut.result()
            except RateLimited as e:
                self.log(f"[paused] {e}")
                continue
            except Exception as e:
                self.log(f"[error] {e}")
                continue

            raw[name] = ans
            lat[name] = round(dt, 2)
            if not valid_answer(ans):
                self.log(f"[skipped] {name} -> {str(ans)[:55]}...")
                continue

            self.log(f"{name:<34} -> {ans}  ({dt:.2f}s)")
            answers.append((name, ans))
            if race:
                winner = ans
                break
        return answers, raw, lat, early_top, winner

    def _decide_winner(self, answers, raw, reading, keys, readers, texts, cloud_vision, image_url, early_top):
        tx_text = reading.text if reading else None
        doubtful = is_doubtful(reading)
        scale = self._text_scale(reading, answers, readers, texts)

        def weight(n):
            return wt(n) * scale.get(n, 1.0)

        if tx_text:
            self.log("What the AI read:\n" + tx_text[:1500])
        opts = parse_options(tx_text)
        # prefer choice-style votes over free text when they carry at least as much weight
        keyed, score = tally(answers, opts, scale)
        choice = [(n, a) for n, a, k in keyed if OPTION_RE.match(a) or (opts and k.isdigit())]
        chosen = {n for n, _ in choice}
        other_weight = sum(weight(n) for n, _ in answers if n not in chosen)
        if choice and sum(weight(n) for n, _ in choice) >= other_weight:
            keyed, score = tally(choice, opts, scale)

        def close_vote():
            two = score.most_common(2)
            return len(two) == 2 and two[0][1] - two[1][1] < 1.2

        voted = {n for n, _a in answers}
        judge = pick_judge(doubtful, cloud_vision, voted, self.cooldown, time.time(), keys, image_url)
        can_verify = judge is not None

        verified = False
        if opts and tx_text and can_verify and close_vote():
            self.q.put(("status", "Close vote, verifying each choice..."))
            vans = self._verify(keys, tx_text, image_url, judge)
            if vans:
                base = f"{judge[0]}/{judge[1]}" if judge else STRONG
                vname = base + "#verify"
                self.log(f"[verify] {base} -> {vans}")
                kv = vote_key(vans, opts)
                score[kv] += WEIGHTS.get(vname, wt(base))
                keyed.append((vname, vans, kv))
                raw[vname] = vans
                verified = True

        ranked = score.most_common(2)
        tied = len(ranked) == 2 and abs(ranked[0][1] - ranked[1][1]) < 1e-9
        if early_top in score and not verified and not close_vote():
            top = early_top
        elif tied:
            top = max(
                (k for k, v in score.items() if abs(v - ranked[0][1]) < 1e-9),
                key=lambda k: max((not (doubtful and n.split("#")[0] not in readers), weight(n)) for n, _a, nk in keyed if nk == k),
            )
        else:
            top = ranked[0][0]
        fixed = any(resolve_answer(a, opts)[2] for _n, a, k in keyed if k == top)
        # shaky copy: show the wording of a model that saw the picture
        by_weight = sorted(keyed, key=lambda x: (doubtful and x[0].split("#")[0] not in readers, -weight(x[0]), -len(x[1])))
        winner = next(a for n, a, k in by_weight if k == top)
        agree = sum(1 for _n, _a, k in keyed if k == top)
        keys_by_model = {n: k for n, _a, k in tally([(n, a) for n, a in raw.items() if valid_answer(a)], opts)[0]}

        if opts and top.isdigit() and int(top) in opts and not doubtful:
            winner = f"{top}) {opts[int(top)]}"

        conf = confidence_score(score, keyed, top, doubtful=doubtful, tied=tied)
        note = f" Confidence: {conf}% ({agree}/{len(keyed)} models agree)"
        if opts and top.isdigit():
            note += f" · choice #{top} from the top" + (", number corrected" if fixed else "")
        elif not tx_text and OPTION_RE.match(winner):
            note += " · no transcript, choice number counted by the models"
        if tied:
            note += " · ⚠ tie vote"
        if doubtful:
            note += " · ⚠ question hard to read, check it yourself"
        elif reading and reading.sure:
            note += " · question read twice"
        self.log("Votes: " + ", ".join(f"{k}={v:g}" for k, v in score.most_common()))
        return winner, note, top, agree, keys_by_model, doubtful, tied, conf

    def _solve_hybrid(self, img, keys, t_run, cache_key, phash_scope=None, img_phash=None) -> bool:
        """-> True when the hybrid pipeline produced the answer; False hands over to the classic race."""

        async def call(prov, key, model, messages, **kw):
            stop = kw.pop("cancelled", None)
            return await asyncio.to_thread(self._call, prov, key, model, messages, stop=stop, **kw)

        shown: list[str] = []  # the model whose streamed answer is on screen: the first one to produce a readable answer
        lock = threading.Lock()

        def on_partial(name, answer):
            with lock:
                if shown and shown[0] != name:
                    return
                shown[:] = [name]
            if self._timeline is not None:
                self._timeline.mark("first_answer_shown")
            self.q.put(("answer", f"{answer} …"))
            self.q.put(("status", f"Streaming from {name}..."))

        try:
            res = run_sync(
                execute_hybrid_pipeline(
                    img,
                    keys,
                    call=call,
                    triage=self._triage,
                    cancelled=lambda: not self.running.is_set(),
                    cooldown=self.cooldown,
                    local=self.ollama_target(),
                    on_partial=on_partial,
                    metrics_data=self.metrics.data,
                )
            )
        except Exception as e:
            self.log(f"[hybrid error] {e}")
            return False
        if res.triage_text:
            with self._ocr_lock:
                if self._ocr_read is None or self._ocr_read[0] is not img:
                    self._ocr_read = (img, res.triage_text)
        for err in res.errors.values():
            if isinstance(err, RateLimited):
                self.cooldown[err.name] = time.time() + err.wait
        if not res.ok or not self.running.is_set():
            return False
        k = vote_key(res.answer, {})
        conf = confidence_score(Counter({k: wt(res.provider)}), [(res.provider, res.answer, k)], k)
        self.log(f"{res.provider:<34} -> {res.answer}  ({res.latency_ms:.0f} ms, {res.path} path)  {res.explanation}")
        rec = {
            "t": time.strftime("%Y-%m-%d %H:%M:%S"),
            "secs": round(time.time() - t_run, 2),
            "mode": self.opts["mode"],
            "final": res.answer,
            "answers": {res.provider: res.answer},
            "latency": {res.provider: round(res.latency_ms / 1000, 2)},
            "confidence": conf,
        }
        if self._timeline is not None:
            self._timeline.note = res.path or "hybrid"
        self._publish(
            rec,
            res.answer,
            conf,
            f" Confidence: {conf}% (fastest mode, {res.path} path)",
            cache_key,
            cache_it=False,
            phash_scope=phash_scope,
            img_phash=img_phash,
            cache_phash=True,
        )
        return True

    def _run_prelim(self, img, keys, deadline, prelim_state: dict[str, Any], tl: Timeline | None) -> None:
        """Parallel fast voter for Accurate mode: OCR -> fast text LLM -> ("prelim", answer).
        Never writes to cache, phash_cache, bank, or history.answers."""
        if not self.has_ocr or not self.running.is_set():
            return
        now = time.time()
        candidates = [t for t in FAST_TEXT_TARGETS if keys.get(t[0]) and self.cooldown.get(f"{t[0]}/{t[1]}", 0) <= now]
        ranked = rank_targets_by_latency(candidates, self.metrics.data)
        target = ranked[0] if ranked else None
        if target is None:
            return
        text = self._screen_text(img)
        if not text or classify_text(text) != "" or not self.running.is_set():
            return
        prov, model, _kind = target
        req_effort = effort_for_question(text, fast_effort()) if domain_effort() else fast_effort()
        try:
            _name, reply, _dt = self._call(
                prov,
                keys[prov],
                model,
                [{"role": "user", "content": f"{FAST_TEXT_PROMPT}\n\n{text}"}],
                json_reply=True,
                max_retries=0,
                max_timeout=min(5.0, deadline),
                effort=req_effort,
            )
        except RateLimited as e:
            self.cooldown[e.name] = time.time() + e.wait
            return
        except Exception:
            return
        parsed = parse_json_answer(reply)
        if parsed is None or not self.running.is_set():
            return
        ans, _expl = parsed
        with prelim_state["lock"]:
            if prelim_state["done"]:
                return
            prelim_state["answer"] = ans
            prelim_state["provider"] = f"{prov}/{model}"
        if tl is not None:
            tl.mark("first_answer_shown")
        self.q.put(("prelim", ans))
        self.q.put(("status", f"Preliminary ({prov}/{model}), verifying..."))

    def _publish(
        self,
        rec,
        winner,
        conf,
        note,
        cache_key,
        cache_it,
        phash_scope=None,
        img_phash=None,
        cache_phash=False,
        prelim_answer: str | None = None,
    ):
        tl = self._timeline
        if tl is not None:
            if not tl.note:
                tl.note = "race" if self.opts.get("mode") == MODES[0] else ("strict" if self.opts.get("mode") == MODES[2] else "accurate")
            tl.mark("first_answer_shown")
            tl.mark("final_shown")
            rec["timing"] = tl.to_dict()
        self.last = rec
        self._loop_key = cache_key
        if cache_it:
            self._cache_op("Cache store", self.cache.put, cache_key, {"note": note, "rec": rec})
        prelim_key = vote_key(prelim_answer or "", {})
        if prelim_key.upper() in ("A", "B", "C", "D", "E", "F"):
            prelim_key = str("ABCDEF".index(prelim_key.upper()) + 1)
        prelim_changed = bool(prelim_answer) and prelim_key != vote_key(winner, {})
        # Push answer/status/sound to the UI queue FIRST so disk I/O (fsync) and pHash OCR never block display.
        self.q.put(("answer", winner))
        if prelim_changed:
            self.q.put(("prelim_changed", True))
        self.q.put(("confidence", conf))
        status_msg = "Done." + note + (f" · changed from preliminary ({prelim_answer})" if prelim_changed else "")
        self.q.put(("status", status_msg))
        if self.opts["sound"]:
            self.sound("change" if prelim_changed else "ok")
        last_img = self._last_img

        def _post_work() -> None:
            self.history.append(rec)
            self.metrics.save()
            if cache_phash and phash_scope is not None and img_phash is not None and last_img is not None:
                # after the answer is shown: the OCR proof costs 100+ ms and an unprovable screen is simply not cached
                proof = self._verify_screen(last_img)
                self._phash_entry_id = self._cache_op(
                    "Perceptual cache store", self.phash_cache.put, phash_scope, img_phash, {"note": note, "rec": rec}, proof
                )
            if tl is not None:
                tl.mark("publish_done")
                rec["timing"] = tl.to_dict()
                _TIMING_LOG.info(tl.summary_line())

        if async_publish():
            fut = self._get_post_pool().submit(_post_work)
            with self._post_lock:
                self._post_futures = [f for f in self._post_futures if not f.done()]
                self._post_futures.append(fut)
        else:
            _post_work()

    def solve_once(self, skip_if_unchanged=False):
        tl = Timeline()
        self._timeline = tl
        o = self.opts
        allowed = o.get("allowed")
        keys = {p: (v if p == "ollama" or allowed is None or p in allowed else "") for p, v in o["keys"].items()}
        race, strict = o["mode"] == MODES[0], o["mode"] == MODES[2]
        img = self.capture(o["region"])
        tl.mark("capture_done")

        phash_scope = (o["model"], PROMPT_VERSION, tuple(sorted(p for p, v in keys.items() if v)))
        cache_key = (hashlib.sha256(img.tobytes()).hexdigest(), img.size, *phash_scope)
        if skip_if_unchanged and cache_key == self._loop_key:
            return
        self.last = None
        self._cache_key = cache_key
        self._phash_entry_id = None

        hit = None if strict else self._cache_op("Cache lookup", self.cache.get, cache_key)
        hit_suffix = " · from cache (same screen)"
        hit_kind = "cache"
        img_phash = None
        if not strict and hit is None:
            img_phash = compute_phash(img)
            phit = self._cache_op("Perceptual cache lookup", self.phash_cache.get, phash_scope, img_phash, lambda: self._verify_screen(img))
            if phit is not None:
                entry_id, hit, sim = phit
                self._phash_entry_id = entry_id
                hit_kind = "phash"
                hit_suffix = f" · from pHash cache ({sim * 100:.1f}% similar, text verified)"
        tl.mark("cache_checked")
        if hit:
            tl.note = hit_kind
            self._loop_key = cache_key
            tl.mark("first_answer_shown")
            tl.mark("final_shown")
            self.q.put(("answer", hit["rec"]["final"]))
            self.q.put(("confidence", hit["rec"].get("confidence")))
            self.q.put(("status", "Done." + hit["note"] + hit_suffix))
            self.last = {**hit["rec"], "latency": {}, "mode": o["mode"], "t": time.strftime("%Y-%m-%d %H:%M:%S"), "secs": 0}
            for name in hit["rec"]["answers"]:
                self.metrics.add(name, "cache_hit")
            if o["sound"]:
                self.sound("ok")
            tl.mark("publish_done")
            self.last["timing"] = tl.to_dict()
            _TIMING_LOG.info(tl.summary_line())
            return

        self._last_img, self._bank_id = img, None
        if not strict and self._answer_from_bank(img, o):
            return

        usable = self._pick_models(MODELS[o["model"]], keys)
        if not usable:
            self.q.put(("answer", "—"))
            self.q.put(("confidence", None))
            self.q.put(("status", "No model is available right now."))
            self.log("All models are missing keys, offline, rate limited, or text-only with no vision model/OCR.")
            if o["sound"]:
                self.sound("fail")
            self.running.clear()
            return

        req_timeout = fast_timeout() if race else None
        deadline = (
            STRICT_DEADLINE
            if strict
            else (min(float(HARD_DEADLINE), max(FAST_DEADLINE, req_timeout or FAST_DEADLINE)) if race else ACCURATE_DEADLINE)
        )
        min_timeout = STRICT_DEADLINE if strict else 0
        t_run = time.time()
        self.q.put(("answer", "…"))
        self.q.put(("confidence", None))
        self.q.put(("status", "Asking AI..."))

        if (
            race
            and self.hybrid
            and MODELS[o["model"]] is None
            and self._solve_hybrid(
                img,
                keys,
                t_run,
                cache_key,
                phash_scope=phash_scope,
                img_phash=img_phash,
            )
        ):
            return

        pool = self._get_pool(len(usable) + 2)
        prelim_state: dict[str, Any] = {"lock": threading.Lock(), "done": False, "answer": None, "provider": ""}
        prelim_fut = (
            pool.submit(self._run_prelim, img, keys, deadline, prelim_state, tl)
            if (not race and not strict and self.has_ocr and prelim_enabled())
            else None
        )
        fut_name, tx_future, image_url, readers, texts, cloud_vision = self._submit_requests(
            pool,
            usable,
            img,
            keys,
            race,
            min_timeout,
            req_timeout,
        )
        answers, raw, lat, early_top, winner = self._collect_answers(
            fut_name,
            tx_future,
            readers,
            texts,
            race,
            strict,
            deadline,
            any(t[0] == "ollama" for t in usable),
            t_run,
        )
        with prelim_state["lock"]:
            prelim_state["done"] = True
            prelim_ans = prelim_state["answer"]
        if prelim_fut is not None:
            prelim_fut.cancel()
        for f in fut_name:
            f.cancel()
        if tx_future is not None:
            tx_future.cancel()

        if not self.running.is_set():
            self.q.put(("answer", "—"))
            self.q.put(("confidence", None))
            self.q.put(("status", "Stopped."))
            return

        keys_by_model, top, note, agree, doubtful, tied, conf = {}, None, "", 0, False, False, None
        if not race and answers:
            # reading twice can take longer than answering: wait for it, still reacting to Stop
            wait_until = max(time.time() + 3, t_run + deadline)
            while tx_future and not tx_future.done() and time.time() < wait_until and self.running.is_set():
                time.sleep(0.1)
            try:
                reading = tx_future.result(timeout=0) if tx_future is not None else None
            except Exception:
                reading = None
            winner, note, top, agree, keys_by_model, doubtful, tied, conf = self._decide_winner(
                answers,
                raw,
                reading,
                keys,
                readers,
                texts,
                cloud_vision,
                image_url,
                early_top,
            )
        elif race and winner and answers:
            fast_name, fast_ans = answers[-1]
            k = vote_key(fast_ans, {})
            conf = confidence_score(Counter({k: wt(fast_name)}), [(fast_name, fast_ans, k)], k)
            note = f" Confidence: {conf}% (fastest mode)"

        if not self.running.is_set():  # Stop pressed during verification
            self.q.put(("answer", "—"))
            self.q.put(("confidence", None))
            self.q.put(("status", "Stopped."))
            return

        if not winner:
            self.q.put(("answer", "—"))
            self.q.put(("confidence", None))
            self.q.put(("status", "No answer (see the log below)."))
            if o["sound"]:
                self.sound("fail")
            return

        rec = {
            "t": time.strftime("%Y-%m-%d %H:%M:%S"),
            "secs": round(time.time() - t_run, 2),
            "mode": o["mode"],
            "final": winner,
            "answers": raw,
            "latency": lat,
        }
        if conf is not None:
            rec["confidence"] = conf
        if top is not None:
            rec["final_key"], rec["keys"] = top, keys_by_model
        self._publish(
            rec,
            winner,
            conf,
            note,
            cache_key,
            cache_it=not race and agree >= 2 and not doubtful and not tied,
            phash_scope=phash_scope,
            img_phash=img_phash,
            cache_phash=not strict and not doubtful and not tied and (agree >= 2 or race),
            prelim_answer=prelim_ans,
        )

    async def capture_async(self, region=None):
        """Non-blocking asyncio screen capture via asyncio.to_thread."""
        return await asyncio.to_thread(self.capture, region)

    async def solve_once_async(self, skip_if_unchanged: bool = False) -> None:
        """Non-blocking asyncio wrapper executing the pipeline via asyncio.to_thread."""
        await asyncio.to_thread(self.solve_once, skip_if_unchanged)
