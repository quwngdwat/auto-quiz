"""Perceptual cache safety: a look-alike screenshot must never reuse the answer of a different question.

Solver-level tests force every screenshot to the same pHash (so pHash alone *would* have returned a hit) and vary only
what the OCR reads, or what is drawn. Cache-level tests use a fake clock."""

import threading

import pytest
from helpers import aq, make_app, outputs, settle
from PIL import Image, ImageDraw

from autoquiz.engine import pipeline
from autoquiz.storage.cache import (
    CACHE_SCHEMA,
    PerceptualCache,
    _Entry,
    semantic_fingerprint,
    thumbnail,
    thumbs_close,
)

SCOPE = ("Auto", "v1", ("gemini",))
Q = "What is 5 + 3 = ? A. 6 B. 8 C. 9 D. 10"


@pytest.fixture
def llm(monkeypatch, tmp_path):
    """Fake providers that record every call; the answer is always the same."""
    monkeypatch.chdir(tmp_path)
    calls: list[str] = []

    def call(provider, key, model, messages, raw=False, min_timeout=0, **_):
        calls.append(provider)
        if raw:
            return f"{provider}/{model}", "What is 5 + 3 = ?\n1) 6\n2) 8\n3) 9\n4) 10", 0.0
        return f"{provider}/{model}", "2) 8", 0.0

    monkeypatch.setattr(aq, "call_llm", call)
    return calls


def shot(n: int = 0, cursor: bool = False, diagram: int = 0) -> Image.Image:
    """A 1920x1080 page; n moves a 2 px dot so two shots differ byte-wise (no exact-cache hit) but not visibly."""
    img = Image.new("RGB", (1920, 1080), "white")
    d = ImageDraw.Draw(img)
    d.rectangle((10 + n * 4, 10, 11 + n * 4, 11), fill="black")
    if cursor:
        d.rectangle((900, 500, 912, 520), fill="black")
    if diagram:
        d.rectangle((300, 300, 1500, 900), outline="black", width=20)
        d.ellipse((600, 400, 600 + diagram * 200, 400 + diagram * 200), fill="black")
    return img


class Screen:
    """What the app 'sees' and what the OCR 'reads'; set both before each solve."""

    def __init__(self):
        self.img, self.text = shot(0), Q

    def attach(self, app, monkeypatch):
        monkeypatch.setattr(pipeline, "compute_phash", lambda _img: 0)  # pHash says "identical" for everything
        app.has_ocr = True
        app.ocr_reader = self._read
        app.capture = lambda _r: self.img

    def _read(self, _img):
        if isinstance(self.text, Exception):
            raise self.text
        return self.text


def solve(app, screen, img, text):
    screen.img, screen.text = img, text
    app.solve_once()
    app.flush_post()
    return outputs(app)


def calls_for(llm, app, screen, img, text):
    settle()  # stragglers of the previous solve must not be counted as calls of this one
    before = len(llm)
    out = solve(app, screen, img, text)
    settle()
    return len(llm) - before, out["status"]


@pytest.fixture
def setup(llm, monkeypatch):
    app, screen = make_app(), Screen()
    screen.attach(app, monkeypatch)
    n, _ = calls_for(llm, app, screen, shot(0), Q)
    assert n > 0 and len(app.phash_cache) == 1
    return app, screen, llm


# --- Test A: exact screenshot ---------------------------------------------------------------------------------------
def test_a_exact_same_screenshot_is_served_without_ai_call(setup):
    app, screen, llm = setup
    n, status = calls_for(llm, app, screen, shot(0), Q)
    assert n == 0 and "from cache (same screen)" in status


# --- Tests B, C, D, E: one meaningful change in the question -> miss ------------------------------------------------
CHANGED = [
    pytest.param("What is 5 + 8 = ? A. 6 B. 8 C. 9 D. 10", id="B-number"),
    pytest.param("What is 5 - 3 = ? A. 6 B. 8 C. 9 D. 10", id="D-plus-minus"),
    pytest.param("What is 5 + 3 ≠ ? A. 6 B. 8 C. 9 D. 10", id="D-equals-vs-neq"),
    pytest.param("What is -5 + 3 = ? A. 6 B. 8 C. 9 D. 10", id="D-negative"),
    pytest.param("What is 5 + 3.5 = ? A. 6 B. 8 C. 9 D. 10", id="D-decimal"),
    pytest.param("What is 5 + 3² = ? A. 6 B. 8 C. 9 D. 10", id="D-exponent"),
    pytest.param("What is 5 + 3 = ? A. 6 B. 8 C. 9 D. 100", id="E-option-content"),
    pytest.param("What is 5 + 3 = ? A. 8 B. 6 C. 9 D. 10", id="E-option-order"),
]


@pytest.mark.parametrize("other", CHANGED)
def test_bcde_meaningful_change_is_a_miss(setup, other):
    app, screen, llm = setup
    assert semantic_fingerprint(other) != semantic_fingerprint(Q)
    n, status = calls_for(llm, app, screen, shot(1), other)  # pHash is identical here: only the text can stop it
    assert n > 0 and "pHash" not in status


def test_c_negation_is_a_miss(llm, monkeypatch):
    app, screen = make_app(), Screen()
    screen.attach(app, monkeypatch)
    true_q, not_true_q = "Which statement is TRUE? A. one B. two", "Which statement is NOT TRUE? A. one B. two"
    assert calls_for(llm, app, screen, shot(0), true_q)[0] > 0
    n, status = calls_for(llm, app, screen, shot(1), not_true_q)
    assert n > 0 and "pHash" not in status


# --- Test F: figures --------------------------------------------------------------------------------------------------
def test_f_text_pointing_at_a_figure_is_never_cached(llm, monkeypatch):
    app, screen = make_app(), Screen()
    screen.attach(app, monkeypatch)
    q = "Refer to the figure below: which vertex is highest? A. P B. Q C. R D. S"
    assert calls_for(llm, app, screen, shot(0, diagram=1), q)[0] > 0
    assert len(app.phash_cache) == 0  # same OCR text on another diagram would be indistinguishable: not stored
    n, status = calls_for(llm, app, screen, shot(1, diagram=2), q)
    assert n > 0 and "pHash" not in status


def test_f_same_text_but_different_drawing_is_a_miss(setup):
    app, screen, llm = setup
    n, status = calls_for(llm, app, screen, shot(1, diagram=3), Q)  # no figure words, but a large new drawing
    assert n > 0 and "pHash" not in status


# --- Tests G, H: OCR failure / uncertainty -> fail closed -----------------------------------------------------------
@pytest.mark.parametrize(
    "bad",
    [RuntimeError("tesseract crashed"), OSError("tesseract missing"), "", "5 +", "What is 5 + � = ? A. 6 B. 8 C. 9"],
    ids=["error", "oserror", "empty", "incomplete", "unreadable-glyph"],
)
def test_gh_unusable_ocr_is_a_miss_and_solving_continues(setup, bad):
    app, screen, llm = setup
    n, status = calls_for(llm, app, screen, shot(1), bad)
    assert n > 0 and status.startswith("Done.") and "pHash" not in status


def test_g_without_ocr_nothing_is_cached_or_served(llm, monkeypatch):
    app, screen = make_app(), Screen()
    screen.attach(app, monkeypatch)
    app.has_ocr = False
    assert calls_for(llm, app, screen, shot(0), Q)[0] > 0 and len(app.phash_cache) == 0
    assert calls_for(llm, app, screen, shot(1), Q)[0] > 0


# --- Test I: harmless noise -> verified hit -----------------------------------------------------------------------
def test_i_cursor_noise_with_same_text_is_a_verified_hit(setup):
    app, screen, llm = setup
    n, status = calls_for(llm, app, screen, shot(1, cursor=True), Q)
    assert n == 0 and "from pHash cache" in status and "text verified" in status


def test_thumbs_close_tolerates_cursor_but_not_a_new_diagram():
    base = thumbnail(shot(0))
    assert thumbs_close(base, thumbnail(shot(1, cursor=True)))
    assert not thumbs_close(base, thumbnail(shot(0, diagram=3)))
    assert not thumbs_close(base, b"")


# --- Tests J, K, L, M: lifecycle ------------------------------------------------------------------------------------
class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def proof(text: str, n: int = 0):
    return semantic_fingerprint(text), thumbnail(shot(n))


def ok():  # a verify() that always proves "Q on shot(0)"
    return proof(Q)


def test_j_expired_entry_is_never_returned_and_is_removed():
    clock = Clock()
    cache = PerceptualCache(ttl=10, clock=clock)
    cache.put(SCOPE, 0, "A", proof(Q))
    assert cache.get(SCOPE, 0, ok) is not None
    clock.now = 10
    assert cache.get(SCOPE, 0, ok) is None and len(cache._entries) == 0


def test_k_capacity_and_deterministic_eviction_never_prefer_expired_entries():
    clock = Clock()
    cache = PerceptualCache(max_entries=2, ttl=10, clock=clock)
    texts = [f"Question number {i} with enough text? A. 1 B. 2" for i in range(5)]
    cache.put(SCOPE, 0, "a", proof(texts[0]))
    clock.now = 8
    cache.put(SCOPE, 0, "b", proof(texts[1]))
    clock.now = 9
    assert cache.get(SCOPE, 0, lambda: proof(texts[0])) is not None  # a becomes most recently used
    clock.now = 12  # a (expires 10) is expired; b (expires 18) is valid but least recently used
    cache.put(SCOPE, 0, "c", proof(texts[2]))
    assert cache.get(SCOPE, 0, lambda: proof(texts[1])) is not None  # b survived: expired a was purged, not b evicted
    assert cache.get(SCOPE, 0, lambda: proof(texts[0])) is None
    for i in (3, 4):  # now only valid entries compete: oldest-used goes first, every time
        cache.put(SCOPE, 0, str(i), proof(texts[i]))
    assert len(cache) == 2
    assert cache.get(SCOPE, 0, lambda: proof(texts[3])) is not None
    assert cache.get(SCOPE, 0, lambda: proof(texts[4])) is not None


def test_l_entries_of_another_schema_or_without_proof_cannot_hit():
    cache = PerceptualCache(clock=Clock())
    assert cache.put(SCOPE, 0, "x", None) is None and len(cache) == 0  # no proof -> not stored
    sem, thumb = proof(Q)
    cache._entries[1] = _Entry(SCOPE, 0, sem, thumb, "old", 1e9, schema=CACHE_SCHEMA - 1)  # e.g. an older layout
    assert cache.get(SCOPE, 0, ok) is None and len(cache) == 0


def test_verify_runs_only_for_candidates_and_a_wrong_proof_is_a_miss():
    cache = PerceptualCache(clock=Clock())
    called = []
    assert cache.get(SCOPE, 0, lambda: called.append(1)) is None and not called  # empty cache: no OCR needed
    cache.put(SCOPE, 0, "x", proof(Q))
    assert cache.get(SCOPE, 2**200 - 1, lambda: called.append(1)) is None and not called  # far in pHash space
    assert cache.get(SCOPE, 0, lambda: proof(Q + " extra")) is None and cache.get(SCOPE, 0, lambda: None) is None


def test_m_concurrent_reads_and_writes_stay_consistent():
    cache = PerceptualCache(max_entries=8)
    texts = [f"Concurrent question {i} with enough text? A. 1 B. 2" for i in range(16)]
    errors: list[BaseException] = []

    def worker(i: int) -> None:
        try:
            for r in range(100):
                t = texts[(i + r) % 16]
                cache.put(SCOPE, 0, t, proof(t))
                hit = cache.get(SCOPE, 0, lambda t=t: proof(t))  # type: ignore[misc]
                assert hit is None or hit[1] == t  # a hit is always the answer stored for this very text
                if r % 7 == 0:
                    cache.invalidate(hit[0] if hit else None)
        except BaseException as e:  # noqa: BLE001 - surface any failure from the thread
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors and len(cache) <= 8


# --- fingerprint rules ---------------------------------------------------------------------------------------------
def test_fingerprint_ignores_only_whitespace_and_unicode_form():
    a = "What is 5 + 3 = ?\nA. 6   B. 8"
    assert semantic_fingerprint(a) == semantic_fingerprint("What is 5 + 3 = ? A. 6 B. 8 ")
    assert semantic_fingerprint("Temperature is −5 degrees now?") == semantic_fingerprint("Temperature is -5 degrees now?")
    assert semantic_fingerprint("Café price is 5 dollars?") == semantic_fingerprint("Café price is 5 dollars?")
    assert semantic_fingerprint("x² is the area of what?") != semantic_fingerprint("x2 is the area of what?")
    assert semantic_fingerprint("Is it TRUE that x > 5?") != semantic_fingerprint("Is it true that x > 5?")
    assert semantic_fingerprint("too short") is None
