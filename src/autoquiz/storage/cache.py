"""In-memory only: screen content is never written to disk by the cache."""
import math
import threading
import time
from collections import OrderedDict
from collections.abc import Hashable
from typing import Any

from PIL import Image

PHASH_SIZE = 16  # 16x16 low-frequency DCT = 256-bit perceptual hash
PHASH_BITS = PHASH_SIZE * PHASH_SIZE
PHASH_DCT_N = 64
PHASH_SIMILARITY_THRESHOLD = 0.98

_DCT_COS = [
    [math.cos((2 * x + 1) * u * math.pi / (2 * PHASH_DCT_N)) for x in range(PHASH_DCT_N)]
    for u in range(PHASH_SIZE)
]


def compute_phash(img: Image.Image) -> int:
    """Compute a 256-bit DCT perceptual hash for similarity matching (>98%)."""
    gray = img if img.mode == "L" else img.convert("L")
    small = gray.resize((PHASH_DCT_N, PHASH_DCT_N), Image.Resampling.BILINEAR)
    px = list(small.get_flattened_data() if hasattr(small, "get_flattened_data") else small.getdata())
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


class PerceptualCache:
    """Session-lifetime LRU cache matched by perceptual image similarity (>98%) without TTL expiry."""

    def __init__(self, similarity_threshold: float = PHASH_SIMILARITY_THRESHOLD, max_entries: int = 100):
        self.similarity_threshold = similarity_threshold
        self.max_entries = max_entries
        self._entries: OrderedDict[int, tuple[Hashable, int, Any]] = OrderedDict()
        self._next_id = 1
        self._lock = threading.Lock()

    def get(self, scope_key: Hashable, phash: int) -> tuple[int, Any, float] | None:
        with self._lock:
            best: tuple[int, Any, float] | None = None
            for eid, (skey, ehash, val) in self._entries.items():
                if skey != scope_key:
                    continue
                sim = phash_similarity(phash, ehash)
                if sim > self.similarity_threshold and (best is None or sim > best[2]):
                    best = (eid, val, sim)
            if best is not None:
                self._entries.move_to_end(best[0])
            return best

    def put(self, scope_key: Hashable, phash: int, value: Any) -> int:
        with self._lock:
            for eid, (skey, ehash, _val) in self._entries.items():
                if skey == scope_key and ehash == phash:
                    self._entries[eid] = (scope_key, phash, value)
                    self._entries.move_to_end(eid)
                    return eid
            eid = self._next_id
            self._next_id += 1
            self._entries[eid] = (scope_key, phash, value)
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
