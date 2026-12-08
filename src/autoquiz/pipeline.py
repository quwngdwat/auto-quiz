"""Hybrid Google-Lens-style pipeline: local OCR triage, then a speculative async race with early exit.

1. Triage (<80 ms): plain multiple-choice text -> text-only LLM (fast path); anything else -> vision race.
2. The fast path gets `fast_timeout` seconds. On malformed JSON, an error, "CANNOT" or the timeout the vision
   models join at once, and the fast request keeps running: whoever returns valid JSON first wins.
3. The winner cancels every other task immediately.
"""

import asyncio
import json
import re
import threading
import time
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from autoquiz.core.config import ALL_TARGETS, BACKUP, FAST_PATH_TIMEOUT, FAST_TEXT_TARGETS, HARD_DEADLINE
from autoquiz.engine.normalization import strip_thinking, valid_answer
from autoquiz.engine.prompts import FAST_TEXT_PROMPT, FLOWCHART_VISION_PROMPT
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
) -> tuple[list[Target], list[Target]]:
    """-> (text-only fast-path targets, vision targets). Free OpenRouter models only when nothing else can see."""
    cooldown = cooldown or {}
    fast = [t for t in FAST_TEXT_TARGETS if _usable(t, keys, cooldown)]
    vision = [t for t in ALL_TARGETS if t[2] == "vision" and _usable(t, keys, cooldown)]
    main = [t for t in vision if f"{t[0]}/{t[1]}" not in BACKUP]
    if local is not None and _usable(local, keys, cooldown):
        main.append(local)
    return fast, main or vision


def _delta_callback(name: str, on_partial: Callable[[str, str], None]) -> Callable[[str], None]:
    last: list[str] = []

    def on_delta(text: str) -> None:
        answer = partial_answer(text)
        if answer and answer not in last:
            last[:] = [answer]
            on_partial(name, answer)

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
    fast_timeout: float = FAST_PATH_TIMEOUT,
    deadline: float = HARD_DEADLINE,
    on_partial: Callable[[str, str], None] | None = None,
) -> HybridResult:
    """Never raises for provider problems: failures come back in `errors`. `call` is async and receives
    (provider, key, model, messages, cancelled=..., json_reply=True, max_retries=0, max_timeout=...) and, when
    `on_partial(provider/model, answer)` is given, on_delta=... to stream: it fires from provider threads as soon as
    a model's answer is readable, long before its explanation and closing brace arrive."""
    t0 = time.perf_counter()
    stop = threading.Event()
    result = HybridResult()
    fast_targets, vision_targets = pick_targets(keys, cooldown, local)
    tasks: dict[asyncio.Task[Any], tuple[str, str]] = {}  # task -> (provider/model, path)
    jpeg_task = asyncio.create_task(asyncio.to_thread(encode_jpeg, img))  # overlaps with OCR

    def launch(targets: list[Target], messages: list[dict[str, Any]], path: str) -> None:
        for prov, model, _kind in targets:
            name = f"{prov}/{model}"
            extra: dict[str, Any] = {"on_delta": _delta_callback(name, on_partial)} if on_partial else {}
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
        url = jpeg_data_url(await jpeg_task)
        content = [{"type": "text", "text": FLOWCHART_VISION_PROMPT}, {"type": "image_url", "image_url": {"url": url}}]
        launch(vision_targets, [{"role": "user", "content": content}], "vision")

    try:
        tri = await triage(img)
        result.triage_ms = tri.elapsed_ms
        vision_started = False
        fast_deadline = time.perf_counter()
        if tri.is_fast_path and fast_targets:
            launch(fast_targets, [{"role": "user", "content": f"{FAST_TEXT_PROMPT}\n\n{tri.text}"}], "fast")
            fast_deadline += fast_timeout
        else:
            await launch_vision()
            vision_started = True

        end = t0 + deadline
        while tasks and not result.ok:
            if cancelled and cancelled():
                break
            now = time.perf_counter()
            limit = (end if vision_started else min(end, fast_deadline)) - now
            if limit <= 0 and vision_started:
                break
            tick = max(0.0, min(limit, 0.1) if cancelled else limit)
            done, _pending = await asyncio.wait(list(tasks), timeout=tick, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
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
            if not vision_started and not result.ok and (time.perf_counter() >= fast_deadline or not any(p == "fast" for _n, p in tasks.values())):
                await launch_vision()  # fast path failed or is too slow: vision joins, fast keeps running
                vision_started = True
    finally:
        stop.set()  # also stops retries and backoff inside the provider threads
        leftovers = [*tasks, jpeg_task]
        result.cancelled = [tasks[t][0] for t in tasks if not t.done()]
        for task in leftovers:
            task.cancel()
        await asyncio.gather(*leftovers, return_exceptions=True)
        if not result.ok:
            result.latency_ms = (time.perf_counter() - t0) * 1000
    return result
