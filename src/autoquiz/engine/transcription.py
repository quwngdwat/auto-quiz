import re
import time
import unicodedata
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import NamedTuple

from autoquiz.core.exceptions import Cancelled, RateLimited
from autoquiz.engine.mathtext import loose_key, math_key
from autoquiz.engine.normalization import is_refusal, parse_options
from autoquiz.engine.prompts import TRANSCRIBE_PROMPT
from autoquiz.providers.registry import call_llm


class Reading(NamedTuple):
    text: str
    sure: bool | None  # True: two models read the same; False: they differ; None: only one reading

# "Câu 5 (1 điểm):" / "Question 5." - one model may copy the label and another leave it out
_Q_LABEL = re.compile(
    r"(?im)^[\W_]*(?:câu(?:\s+hỏi)?|question|bài)\s*(?:số\s*)?\d+\s*(?:\([^)\n]*\))?\s*[:.)\-]*"
)

_NEGATIONS = re.compile(r"(?<!\w)(?:không|chưa|sai|ngoại trừ|trừ|not|except|false|incorrect|never|cannot)(?!\w)", re.I)

_FACTS = re.compile(
    r"\d+(?:[.,]\d+)?|[Α-ω]|[=<>≤≥≠≈≡+×÷^%°√∛∜∫∮∂∇∞∈∉∋⊂⊆⊃⊇∪∩∖∅∀∃∄¬∧∨→←↔↦⇒⇐⇔⋈⋉⋊⊥∘⊕⊗ℝℕℤℚℂ]|(?<![^\W\d_])-(?=\s?\d)"
)

_LAYOUT_WORDS = frozenset("table bảng figure hình diagram chart options choices".split())

_KEPT_LETTER = re.compile(r"(?m)^(\s*([1-6])\)\s+)\(?([A-F])[.)]\s+")  # "1) A. text": screen letter copied too

def _reading_facts(transcript):
    """What must not differ between two readings of one screen. Layout and math spelling are ignored."""
    t = _Q_LABEL.sub(" ", unicodedata.normalize("NFC", transcript).replace("[FIGURE]", " "))
    t = _KEPT_LETTER.sub(lambda m: m[1] if "ABCDEF".index(m[3]) == int(m[2]) - 1 else m[0], t)
    k = math_key(t)
    words = Counter(w for w in re.findall(r"[^\W_]+", k.casefold()) if w not in _LAYOUT_WORDS)
    return Counter(_FACTS.findall(k)), len(_NEGATIONS.findall(k)), words, parse_options(t)

def readings_agree(a, b):
    """Same numbers, symbols, negations and choices, and no word read two different ways."""
    facts_a, not_a, words_a, opts_a = _reading_facts(a)
    facts_b, not_b, words_b, opts_b = _reading_facts(b)
    if facts_a != facts_b or not_a != not_b or opts_a.keys() != opts_b.keys():
        return False
    if any(loose_key(opts_a[i]) != loose_key(opts_b[i]) for i in opts_a):
        return False
    only_a, only_b = words_a - words_b, words_b - words_a
    if only_a and only_b:
        return False
    # words present in just one copy: a heading is fine, a missing sentence is not
    longest = max(sum(words_a.values()), sum(words_b.values()))
    return sum((only_a + only_b).values()) <= min(5, max(2, 0.1 * longest))

def _more_complete(a, b):
    """a, b = (preference rank, text) of two agreeing copies -> the fuller text, else the preferred model's."""
    return max(a, b, key=lambda c: (sum(_reading_facts(c[1])[2].values()), -c[0]))[1]

def is_doubtful(reading):
    """The copied question may be wrong."""
    return reading is not None and (reading.sure is False or "[?]" in reading.text)

def _tx_one(llm, keys, cand, image_url, cooldown):
    content = [
        {"type": "text", "text": TRANSCRIBE_PROMPT},
        {"type": "image_url", "image_url": {"url": image_url}},
    ]
    prov, model, _ = cand
    try:
        _n, text, _dt = llm(prov, keys[prov], model, [{"role": "user", "content": content}], raw=True)
    except Cancelled:
        raise
    except RateLimited as e:
        cooldown[e.name] = time.time() + e.wait
        return None
    except Exception:
        return None
    if text and len(text.strip()) > 20 and not is_refusal(text):
        return text.strip()
    return None

def transcribe(keys, vision, image_url, cooldown, check=False, hedge=2.5, limit=20, patience=6, llm=call_llm):
    """Copy the question on the screen as text -> Reading, or None. `vision` is in order of preference.
    check=False: the first usable copy wins (a slow model is hedged with the next one).
    check=True: two models must read the same thing; one more is asked when they differ."""
    if not vision:
        return None
    check = check and len(vision) > 1
    ex = ThreadPoolExecutor(max_workers=len(vision))
    hard_end = time.time() + limit
    end = hard_end
    running, got = {}, []  # future -> preference rank; [(rank, text)]
    nxt, hedge_at = 0, 0.0

    def start():
        nonlocal nxt, hedge_at
        if nxt < len(vision):
            running[ex.submit(_tx_one, llm, keys, vision[nxt], image_url, cooldown)] = nxt
            nxt += 1
            hedge_at = time.time() + hedge * (2 if check else 1)

    try:
        start()
        if check:
            start()
        while running and time.time() < end:
            done, _ = wait(running, timeout=0.1, return_when=FIRST_COMPLETED)
            for f in done:
                rank = running.pop(f)
                try:
                    text = f.result()
                except Cancelled:
                    return None
                if not text:
                    start()  # this model failed: bring in the next one
                    continue
                if not check:
                    return Reading(text, None)
                for other_rank, other in got:
                    if readings_agree(text, other):
                        return Reading(_more_complete((rank, text), (other_rank, other)), True)
                got.append((rank, text))
                if len(got) > 1:
                    start()  # they differ: ask one more
                end = min(hard_end, time.time() + patience)  # do not hold everything for a slow model
            if not done and not got and time.time() >= hedge_at:
                start()
        if not got:
            return None
        return Reading(min(got)[1], False if len(got) > 1 else None)
    finally:
        ex.shutdown(wait=False, cancel_futures=True)
