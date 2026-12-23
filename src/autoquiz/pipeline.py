"""Hybrid Google-Lens-style pipeline: local OCR triage, then a speculative async race with early exit.

1. OCR triage runs up to `ocr_budget()` (no 80 ms cliff). Vision starts right away if OCR takes longer than
   `head_start` seconds, and when OCR finishes in time with plain multiple-choice text the fast text model joins
   the same race (whoever returns a valid answer first wins and cancels the rest).
2. The primary fast text model gets `fast_timeout` seconds before vision joins; if it fails (e.g. 429) or is slow,
   backup fast text models and vision join while running requests continue.
3. On the fast path, streaming stops immediately once the closing quote of `"answer"` arrives (when
   `early_stream_stop=True`), closing the SSE connection without waiting for `explanation`.
"""

import asyncio
import inspect
import json
import re
import threading
import time
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from autoquiz.core.config import (
    ALL_TARGETS,
    BACKUP,
    FAST_TEXT_TARGETS,
    HARD_DEADLINE,
    domain_effort,
    fast_effort,
    fast_exclude_qwen,
    fast_path_timeout,
    ocr_head_start,
    stream_early_stop,
)
from autoquiz.engine.normalization import strip_thinking, valid_answer
from autoquiz.engine.prompts import FAST_TEXT_PROMPT, FLOWCHART_VISION_PROMPT
from autoquiz.engine.routing import effort_for_question, rank_targets_by_latency
from autoquiz.image_utils import encode_jpeg, jpeg_data_url
from autoquiz.providers.registry import acall_llm
from autoquiz.triage import TriageResult, run_fast_ocr_triage

Target = tuple[str, str, str]
LLMCall = Callable[..., Coroutine[Any, Any, tuple[str, str, float]]]
TriageFn = Callable[[Image.Image], Awaitable[TriageResult]]

_LETTER_RE = re.compile(r"(?i)^\(?([A-D])(?:[\).:\s]|$)")
_PARTIAL_RE = re.compile(r'"answer"\s*:\s*"([^"\\]{1,300})"')


@dataclass
class HybridResult:
    answer: str = ""  # empty when nobody produced a valid answer
    explanation: str = ""
    provider: str = ""
    path: str = ""  # "fast" (text-only LLM) or "vision"
    latency_ms: float = 0.0
    triage_ms: float = 0.0
    triage_text: str = ""
    cancelled: list[str] = field(default_factory=list)
    errors: dict[str, BaseException] = field(default_factory=dict)  # callers use these for rate-limit cooldowns

    @property
    def ok(self) -> bool:
        return bool(self.answer)


def _clean_answer(answer: str) -> str | None:
    answer = answer.strip()
    if not valid_answer(answer) or len(answer) > 300:
        return None
    if m := _LETTER_RE.match(answer):
        return m.group(1).upper()
    return "ABCD"[int(answer) - 1] if answer in ("1", "2", "3", "4") else answer


def partial_answer(text: str) -> str | None:
    """The answer of a JSON reply that is still streaming, as soon as its closing quote has arrived."""
    m = _PARTIAL_RE.search(text)
    return _clean_answer(m.group(1)) if m else None


def parse_json_answer(text: str) -> tuple[str, str] | None:
    """{"answer": ..., "explanation": ...} -> (answer, explanation); None for anything else, "CANNOT" included.
    Tolerates code fences and chatter around the object. "B) 15" and 2 become "B"."""
    cleaned = strip_thinking(text or "")
    start = cleaned.find("{")
    if start < 0:
        return None
    try:
        obj, _end = json.JSONDecoder().raw_decode(cleaned[start:])
    except ValueError:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("answer"), (str, int)):
        return None
    answer = _clean_answer(str(obj["answer"]))
    if answer is None:
        return None
    return answer, str(obj.get("explanation") or "").strip()[:300]


def _usable(target: Target, keys: dict[str, str], cooldown: dict[str, float]) -> bool:
    return bool(keys.get(target[0])) and cooldown.get(f"{target[0]}/{target[1]}", 0) <= time.time()


def pick_targets(
    keys: dict[str, str],
    cooldown: dict[str, float] | None = None,
    local: Target | None = None,
    metrics_data: dict[str, dict[str, float]] | None = None,
) -> tuple[list[Target], list[Target]]:
    """-> (text-only fast-path targets, vision targets). Free OpenRouter models only when nothing else can see."""
    cooldown = cooldown or {}
    fast = [t for t in FAST_TEXT_TARGETS if _usable(t, keys, cooldown)]
    vision = [t for t in ALL_TARGETS if t[2] == "vision" and _usable(t, keys, cooldown)]
    main = [t for t in vision if f"{t[0]}/{t[1]}" not in BACKUP]
    if fast_exclude_qwen():
        non_qwen = [t for t in main if f"{t[0]}/{t[1]}" != "groq/qwen/qwen3.8-27b"]
        if non_qwen:
            main = non_qwen
    if local is not None and _usable(local, keys, cooldown):
        main.append(local)
    chosen_vision = main or vision
    return rank_targets_by_latency(fast, metrics_data), rank_targets_by_latency(chosen_vision, metrics_data)


def _accepts_kwarg(fn: Any, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.kind is inspect.Parameter.VAR_KEYWORD or p.name == name for p in params)


def _delta_callback(
    name: str,
    on_partial: Callable[[str, str], None] | None,
    on_early_answer: Callable[[str, str], None] | None = None,
) -> Callable[[str], None]:
    last: list[str] = []

    def on_delta(text: str) -> None:
        answer = partial_answer(text)
        if answer and answer not in last:
            last[:] = [answer]
            if on_partial:
                on_partial(name, answer)
            if on_early_answer:
                on_early_answer(name, answer)

    return on_delta


def run_sync(coro: Awaitable[Any]) -> Any:
    """Run a coroutine from a plain thread. asyncio.run() would also wait for provider threads still on the wire
    after an early exit; closing the loop ourselves returns as soon as the answer is ready."""
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


async def execute_hybrid_pipeline(
    img: Image.Image,
    keys: dict[str, str],
    *,
    call: LLMCall = acall_llm,
    triage: TriageFn = run_fast_ocr_triage,
    cancelled: Callable[[], bool] | None = None,
    cooldown: dict[str, float] | None = None,
    local: Target | None = None,
    fast_timeout: float | None = None,
    deadline: float = HARD_DEADLINE,
    on_partial: Callable[[str, str], None] | None = None,
    head_start: float | None = None,
    early_stream_stop: bool | None = None,
    effort: str | None = None,
    metrics_data: dict[str, dict[str, float]] | None = None,
) -> HybridResult:
    """Never raises for provider problems: failures come back in `errors`."""
    t0 = time.perf_counter()
    stop = threading.Event()
    result = HybridResult()
    fast_targets, vision_targets = pick_targets(keys, cooldown, local, metrics_data=metrics_data)
    fast_wait = fast_path_timeout() if fast_timeout is None else fast_timeout
    ocr_wait = ocr_head_start() if head_start is None else head_start
    stop_on_partial = stream_early_stop() if early_stream_stop is None else early_stream_stop
    req_effort = fast_effort() if effort is None else effort
    pass_effort = _accepts_kwarg(call, "effort")

    early_lock = threading.Lock()
    early_hit: list[tuple[str, str]] = []
    loop = asyncio.get_running_loop()
    early_event = asyncio.Event()

    def _record_early(name: str, answer: str) -> None:
        with early_lock:
            if early_hit:
                return
            early_hit.append((name, answer))
        stop.set()
        try:
            loop.call_soon_threadsafe(early_event.set)
        except RuntimeError:
            pass

    tasks: dict[asyncio.Task[Any], tuple[str, str]] = {}  # task -> (provider/model, path)
    jpeg_task = asyncio.create_task(asyncio.to_thread(encode_jpeg, img))  # overlaps with OCR

    async def _run_triage() -> TriageResult:
        return await triage(img)

    triage_task: asyncio.Task[TriageResult] = asyncio.create_task(_run_triage())
    triage_done = False
    vision_started = False
    fast_started = False
    backup_started = False
    fast_deadline = t0 + ocr_wait

    def launch(targets: list[Target], messages: list[dict[str, Any]], path: str, effort_override: str | None = None) -> None:
        for prov, model, _kind in targets:
            name = f"{prov}/{model}"
            extra: dict[str, Any] = {}
            on_early = _record_early if (stop_on_partial and path == "fast") else None
            if on_partial or on_early:
                extra["on_delta"] = _delta_callback(name, on_partial, on_early)
            eff = effort_override if effort_override is not None else req_effort
            if pass_effort and eff is not None:
                extra["effort"] = eff
            coro = call(
                prov,
                keys[prov],
                model,
                messages,
                cancelled=stop.is_set,
                json_reply=True,
                max_retries=0,
                max_timeout=max(1.0, deadline),
                **extra,
            )
            tasks[asyncio.create_task(coro)] = (name, path)

    async def launch_vision() -> None:
        nonlocal vision_started
        if vision_started:
            return
        vision_started = True
        url = jpeg_data_url(await jpeg_task)
        content = [{"type": "text", "text": FLOWCHART_VISION_PROMPT}, {"type": "image_url", "image_url": {"url": url}}]
        launch(vision_targets, [{"role": "user", "content": content}], "vision")

    def launch_fast(text: str, targets: list[Target]) -> None:
        if targets:
            eff = effort_for_question(text, req_effort) if (effort is None and domain_effort()) else req_effort
            launch(targets, [{"role": "user", "content": f"{FAST_TEXT_PROMPT}\n\n{text}"}], "fast", effort_override=eff)

    tri_text = ""
    early_wait_task: asyncio.Task[Any] | None = None

    try:
        # Phase 1: wait up to `ocr_wait` for triage. If it finishes fast, decide immediately without starting vision.
        if ocr_wait > 0:
            done_tri, _ = await asyncio.wait({triage_task}, timeout=ocr_wait)
        else:
            done_tri = set()
        if triage_task in done_tri:
            triage_done = True
            tri = triage_task.result()
            result.triage_ms = tri.elapsed_ms
            tri_text = tri.text
            result.triage_text = tri_text
            if tri.is_fast_path and fast_targets:
                launch_fast(tri_text, fast_targets[:1])
                fast_started = True
                fast_deadline = time.perf_counter() + fast_wait
            else:
                await launch_vision()
        else:
            # OCR is still running past head_start: start vision immediately so there is no 80 ms cliff,
            # while OCR continues in parallel and can still inject the fast text model into the race.
            await launch_vision()
            fast_deadline = time.perf_counter() + fast_wait

        end = t0 + deadline
        if stop_on_partial:
            early_wait_task = asyncio.create_task(early_event.wait())

        while not result.ok:
            if cancelled and cancelled():
                break
            with early_lock:
                if early_hit:
                    ev_name, ev_ans = early_hit[0]
                    result.answer = ev_ans
                    result.provider = ev_name
                    result.path = "fast"
                    result.latency_ms = (time.perf_counter() - t0) * 1000
                    break
            wait_set: list[asyncio.Task[Any]] = list(tasks)
            if not triage_done:
                wait_set.append(triage_task)
            if not wait_set:
                break
            if early_wait_task is not None and not early_wait_task.done():
                wait_set.append(early_wait_task)

            now = time.perf_counter()
            limit = (end if vision_started else min(end, fast_deadline)) - now
            if limit <= 0 and vision_started and triage_done:
                break
            tick = max(0.0, min(limit, 0.1) if cancelled else limit)
            done, _pending = await asyncio.wait(wait_set, timeout=tick, return_when=asyncio.FIRST_COMPLETED)

            if triage_task in done and not triage_done:
                triage_done = True
                try:
                    tri = triage_task.result()
                except Exception:
                    tri = TriageResult(False, "", (time.perf_counter() - t0) * 1000, "ocr error")
                result.triage_ms = tri.elapsed_ms
                tri_text = tri.text
                result.triage_text = tri_text
                if tri.is_fast_path and fast_targets and not fast_started and not result.ok:
                    launch_fast(tri_text, fast_targets[:1])
                    fast_started = True

            for task in done:
                if task is triage_task or task is early_wait_task:
                    continue
                name, path = tasks.pop(task)
                if task.cancelled():
                    continue
                try:
                    _name, text, _secs = task.result()
                except Exception as e:  # RateLimited, Cancelled, RuntimeError, network errors: the race goes on
                    result.errors[name] = e
                    continue
                parsed = parse_json_answer(text)
                if parsed is None:
                    result.errors[name] = ValueError(f"{name}: malformed or refused JSON reply")
                    continue
                result.answer, result.explanation = parsed
                result.provider, result.path = name, path
                result.latency_ms = (time.perf_counter() - t0) * 1000
                break

            if not result.ok:
                # If early_stream_stop fired during the wait, claim it right now.
                with early_lock:
                    if early_hit:
                        ev_name, ev_ans = early_hit[0]
                        result.answer = ev_ans
                        result.provider = ev_name
                        result.path = "fast"
                        result.latency_ms = (time.perf_counter() - t0) * 1000
                        break
                has_fast = any(p == "fast" for _n, p in tasks.values())
                if fast_started and not has_fast and not backup_started and len(fast_targets) > 1 and tri_text:
                    # Primary fast target failed (e.g. 429/error): promote backup fast target AND let vision join immediately
                    # so failover stays instant (no wait until fast_deadline).
                    launch_fast(tri_text, fast_targets[1:])
                    backup_started = True
                    if not vision_started:
                        await launch_vision()
                if not vision_started and (time.perf_counter() >= fast_deadline or not has_fast):
                    await launch_vision()  # fast path failed or is too slow: vision joins, fast keeps running
    finally:
        stop.set()  # also stops retries and backoff inside the provider threads
        leftovers: list[asyncio.Task[Any]] = [*tasks, jpeg_task]
        if not triage_task.done():
            leftovers.append(triage_task)
        if early_wait_task is not None and not early_wait_task.done():
            leftovers.append(early_wait_task)
        result.cancelled = [tasks[t][0] for t in tasks if not t.done()]
        for task in leftovers:
            task.cancel()
        await asyncio.gather(*leftovers, return_exceptions=True)
        if not result.ok:
            result.latency_ms = (time.perf_counter() - t0) * 1000
    return result
