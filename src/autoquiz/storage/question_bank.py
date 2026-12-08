"""Offline question bank: answers the user marked correct, found again by text similarity. Opt-in, local SQLite.

Not a neural embedding: each question becomes a vector of character trigrams (stdlib only, no model to download).
A hit needs a high cosine AND identical numbers AND identical negation words, so "2+3" never matches "2+5"
and "which is NOT prime" never matches "which is prime".
shortcut: the whole index is scanned in memory (about 10 ms per 1000 questions); upgrade to a real embedding
model plus an ANN index (Ollama embeddings, sqlite-vec) if the bank grows past a few thousand questions.
"""

import math
import re
import sqlite3
import threading
from collections import Counter
from collections.abc import Hashable

from autoquiz.core.config import data_path

BANK_FILE = "question_bank.sqlite"
MIN_CHARS = 20  # shorter OCR text is mostly noise
# standalone numbers and variable names like x2; "foll0wing" (OCR mistaking o for 0) must not count
NUMBER_RE = re.compile(r"\b(?:\d+|[a-z]\d+)\b")
NEGATIONS = frozenset({"not", "except", "false", "never", "none", "incorrect", "sai", "không", "khong", "chưa"})


def normalize(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


class _Entry:
    __slots__ = ("id", "answer", "grams", "norm", "numbers", "negations", "length")

    def __init__(self, entry_id: int, text: str, answer: str):
        self.id, self.answer = entry_id, answer
        self.length = len(text)
        self.grams = Counter(text[i : i + 3] for i in range(len(text) - 2))
        self.norm = math.sqrt(sum(v * v for v in self.grams.values())) or 1.0
        self.numbers = tuple(NUMBER_RE.findall(text))
        self.negations = frozenset(text.split()) & NEGATIONS

    def cosine(self, other: "_Entry") -> float:
        small, big = (self.grams, other.grams) if len(self.grams) <= len(other.grams) else (other.grams, self.grams)
        return sum(v * big.get(k, 0) for k, v in small.items()) / (self.norm * other.norm)


class QuestionBank:
    def __init__(self, path: str | None = None, threshold: float = 0.95):
        self.threshold = threshold
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path if path is not None else data_path(BANK_FILE), check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS q (id INTEGER PRIMARY KEY, text TEXT UNIQUE, answer TEXT NOT NULL)")
        self._rows: dict[int, _Entry] = {}
        self._texts: dict[str, int] = {}
        for entry_id, text, answer in self._db.execute("SELECT id, text, answer FROM q"):
            self._rows[entry_id] = _Entry(entry_id, text, answer)
            self._texts[text] = entry_id

    def lookup(self, text: str) -> tuple[Hashable, str, float] | None:
        """-> (entry id, answer, similarity) of the best match, or None."""
        text = normalize(text)
        if len(text) < MIN_CHARS:
            return None
        probe = _Entry(0, text, "")
        best: tuple[int, str, float] | None = None
        with self._lock:
            for e in self._rows.values():
                if e.numbers != probe.numbers or e.negations != probe.negations or abs(e.length - probe.length) > 0.15 * e.length:
                    continue
                sim = probe.cosine(e)
                if sim >= self.threshold and (best is None or sim > best[2]):
                    best = (e.id, e.answer, sim)
        return best

    def add(self, text: str, answer: str) -> int | None:
        """Remember a confirmed answer; the same question again just replaces the answer."""
        text, answer = normalize(text), answer.strip()
        if len(text) < MIN_CHARS or not answer:
            return None
        with self._lock:
            entry_id = self._texts.get(text)
            if entry_id is None:
                entry_id = int(self._db.execute("INSERT INTO q (text, answer) VALUES (?, ?)", (text, answer)).lastrowid or 0)
                self._texts[text] = entry_id
            else:
                self._db.execute("UPDATE q SET answer = ? WHERE id = ?", (answer, entry_id))
            self._db.commit()
            self._rows[entry_id] = _Entry(entry_id, text, answer)
            return entry_id

    def remove(self, entry_id: Hashable) -> None:
        with self._lock:
            entry = self._rows.pop(entry_id, None)  # type: ignore[call-overload]
            if entry is not None:
                self._db.execute("DELETE FROM q WHERE id = ?", (entry_id,))
                self._db.commit()
                self._texts = {t: i for t, i in self._texts.items() if i != entry_id}

    def clear(self) -> None:
        with self._lock:
            self._db.execute("DELETE FROM q")
            self._db.commit()
            self._rows.clear()
            self._texts.clear()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def __len__(self) -> int:
        with self._lock:
            return len(self._rows)
