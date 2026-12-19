"""In-memory only: screen content is never written to disk by the cache."""

import hashlib
import math
import threading
import time
import unicodedata
from collections import OrderedDict
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import Any

from PIL import Image

from autoquiz.core.config import PHASH_TTL

PHASH_SIZE = 16  # 16x16 low-frequency DCT = 256-bit perceptual hash
PHASH_BITS = PHASH_SIZE * PHASH_SIZE
PHASH_DCT_N = 64
PHASH_SIMILARITY_THRESHOLD = 0.98
CACHE_SCHEMA = 3  # bump when entries change meaning; entries of another schema are dropped, never interpreted
MIN_QUESTION_CHARS = 20  # shorter OCR text cannot identify a question
THUMB_SIZE = 16
THUMB_MAX_CELL_DIFF = 16  # of 255: a mouse cursor changes one 16x16-grid cell by about 8
THUMB_MAX_MEAN_DIFF = 3.0  # of 255: a swapped chart or diagram changes many cells

_DCT_COS = [[math.cos((2 * x + 1) * u * math.pi / (2 * PHASH_DCT_N)) for x in range(PHASH_DCT_N)] for u in range(PHASH_SIZE)]


def compute_phash(img: Image.Image) -> int:
    """Compute a 256-bit DCT perceptual hash for similarity matching (>98%)."""
    gray = img if img.mode == "L" else img.convert("L")
    small = gray.resize((PHASH_DCT_N, PHASH_DCT_N), Image.Resampling.BILINEAR)
    raw_px: Any = small.get_flattened_data() if hasattr(small, "get_flattened_data") else small.getdata()
    px: list[float] = [float(p) for p in raw_px]
    cos = _DCT_COS
    n, hs = PHASH_DCT_N, PHASH_SIZE
    rows = [px[r * n : (r + 1) * n] for r in range(n)]
    tmp = [[sum(rows[r][x] * cos[v][x] for x in range(n)) for v in range(hs)] for r in range(n)]
    coeffs = [sum(cos[u][y] * tmp[y][v] for y in range(n)) for u in range(hs) for v in range(hs)]
    med = sorted(coeffs[1:])[len(coeffs[1:]) // 2]
    bits = 0
    for i, c in enumerate(coeffs):
        if c > med:
            bits |= 1 << i
    return bits


def phash_similarity(h1: int, h2: int, bits: int = PHASH_BITS) -> float:
    """Normalized Hamming similarity in [0.0, 1.0]."""
    return 1.0 - (h1 ^ h2).bit_count() / bits


def thumbnail(img: Image.Image) -> bytes:
    """16x16 grayscale cell means: a coarse look at where ink is, too small to read the screen back."""
    return img.convert("L").resize((THUMB_SIZE, THUMB_SIZE), Image.Resampling.BOX).tobytes()


def thumbs_close(a: bytes, b: bytes) -> bool:
    """True when no screen area changed more than a cursor or a blinking caret would change it."""
    if len(a) != len(b) or not a:
        return False
    diffs = [abs(x - y) for x, y in zip(a, b, strict=True)]
    return max(diffs) <= THUMB_MAX_CELL_DIFF and sum(diffs) / len(diffs) <= THUMB_MAX_MEAN_DIFF


def semantic_fingerprint(text: str) -> str | None:
    """SHA-256 of the whole OCR text, or None when the text cannot prove which question this is.

    Only canonical Unicode composition and whitespace are normalized (U+2212 minus becomes "-"). Digits, operators,
    signs, decimal points, exponents, negation words, case and option order stay exactly as read, so any difference
    the OCR sees gives a different fingerprint. NFKC is avoided on purpose: it turns "x²" into "x2"."""
    norm = " ".join(unicodedata.normalize("NFC", text).replace("\u2212", "-").split())
    if len(norm) < MIN_QUESTION_CHARS or "\ufffd" in norm:  # too short, or the OCR marked unreadable glyphs
        return None
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


Proof = tuple[str, bytes]  # (semantic fingerprint, thumbnail) of one screenshot


@dataclass(frozen=True)
class _Entry:
    scope: Hashable
    phash: int
    sem: str
    thumb: bytes
    value: Any
    expires: float
    schema: int = CACHE_SCHEMA


class PerceptualCache:
    """In-memory answers found by perceptual similarity. pHash only nominates candidates: an answer is returned
    only when the caller's `verify()` proves the same question text (semantic fingerprint) and no screen area
    changed beyond cursor-size noise. Entries expire after `ttl` seconds; nothing is written to disk."""

    def __init__(
        self,
        similarity_threshold: float = PHASH_SIMILARITY_THRESHOLD,
        max_entries: int = 100,
        ttl: float = PHASH_TTL,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.similarity_threshold = similarity_threshold
        self.max_entries = max_entries
        self.ttl = ttl
        self._clock = clock
        self._entries: OrderedDict[int, _Entry] = OrderedDict()
        self._next_id = 1
        self._lock = threading.Lock()

    def _purge(self) -> None:
        """Drop expired and incompatible entries; call with the lock held, before any size check."""
        now = self._clock()
        for eid in [i for i, e in self._entries.items() if e.expires <= now or e.schema != CACHE_SCHEMA]:
            del self._entries[eid]

    def get(self, scope_key: Hashable, phash: int, verify: Callable[[], Proof | None]) -> tuple[int, Any, float] | None:
        """-> (entry id, value, similarity) or None. `verify` runs only when a candidate exists and returns the
        screenshot's Proof (None = could not be established: OCR failed, text unusable, figure question)."""
        with self._lock:
            self._purge()
            cands = sorted(
                ((phash_similarity(phash, e.phash), eid) for eid, e in self._entries.items() if e.scope == scope_key),
                key=lambda c: (-c[0], c[1]),  # most similar first, older entry on ties
            )
            cands = [c for c in cands if c[0] > self.similarity_threshold]
        if not cands:
            return None
        proof = verify()  # slow (OCR): outside the lock
        if proof is None:
            return None
        sem, thumb = proof
        with self._lock:
            self._purge()  # the entry may have expired or been graded wrong meanwhile
            for sim, eid in cands:
                e = self._entries.get(eid)
                if e is not None and e.sem == sem and thumbs_close(e.thumb, thumb):
                    self._entries.move_to_end(eid)
                    return eid, e.value, sim
        return None

    def put(self, scope_key: Hashable, phash: int, value: Any, proof: Proof | None) -> int | None:
        """Store an answer. Without a Proof the entry could never be verified, so it is not stored (-> None)."""
        if proof is None or self.max_entries <= 0:
            return None
        sem, thumb = proof
        with self._lock:
            self._purge()  # expired entries must not push valid ones out
            entry = _Entry(scope_key, phash, sem, thumb, value, self._clock() + self.ttl)
            eid = next((i for i, e in self._entries.items() if e.scope == scope_key and e.sem == sem), None)
            if eid is None:
                eid = self._next_id
                self._next_id += 1
            self._entries[eid] = entry
            self._entries.move_to_end(eid)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
            return eid

    def invalidate(self, entry_id: int | None) -> None:
        if entry_id is None:
            return
        with self._lock:
            self._entries.pop(entry_id, None)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            self._purge()
            return len(self._entries)


class TTLCache:
    def __init__(self, ttl: float = 600, max_entries: int = 50):
        self.ttl, self.max_entries = ttl, max_entries
        self._data: OrderedDict[Hashable, tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()

    def _purge(self) -> None:
        limit = time.monotonic() - self.ttl
        for key in [k for k, (t, _v) in self._data.items() if t < limit]:
            del self._data[key]

    def get(self, key: Hashable) -> Any | None:
        with self._lock:
            self._purge()
            item = self._data.get(key)
            if item is None:
                return None
            self._data.move_to_end(key)
            return item[1]

    def put(self, key: Hashable, value: Any) -> None:
        with self._lock:
            self._data[key] = (time.monotonic(), value)
            self._data.move_to_end(key)
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)

    def invalidate(self, key: Hashable) -> None:
        with self._lock:
            self._data.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        with self._lock:
            self._purge()
            return len(self._data)
