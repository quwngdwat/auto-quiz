"""In-memory only: screen content is never written to disk by the cache."""
import threading
import time
from collections import OrderedDict
from collections.abc import Hashable
from typing import Any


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
