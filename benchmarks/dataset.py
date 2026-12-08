import hashlib
import random
from collections import defaultdict
from pathlib import Path

from autoquiz.engine.mathtext import norm_text
from benchmarks.schemas.question import CATEGORIES, DIFFICULTIES, LETTER_KEYS, QUESTION_TYPES, SPLITS, Question


class DatasetValidationError(ValueError):
    """Raised when a benchmark dataset violates schema, uniqueness, or verification rules."""


def validate_dataset(questions: list[Question], base_dir: Path | None = None, require_verified: bool = True) -> None:
    if not questions:
        raise DatasetValidationError("Dataset is empty.")

    seen_ids: dict[str, str] = {}
    seen_prompts: dict[str, str] = {}

    for q in questions:
        if not q.id.strip():
            raise DatasetValidationError("Question has an empty id.")
        if q.id in seen_ids:
            raise DatasetValidationError(f"Duplicate question id '{q.id}' across splits ({seen_ids[q.id]} vs {q.split}).")
        seen_ids[q.id] = q.split

        if q.category not in CATEGORIES:
            raise DatasetValidationError(f"{q.id}: invalid category '{q.category}'.")
        if q.difficulty not in DIFFICULTIES:
            raise DatasetValidationError(f"{q.id}: invalid difficulty '{q.difficulty}'.")
        if q.question_type not in QUESTION_TYPES:
            raise DatasetValidationError(f"{q.id}: invalid question_type '{q.question_type}'.")
        if q.split not in SPLITS:
            raise DatasetValidationError(f"{q.id}: invalid split '{q.split}'.")
        if not q.question.strip():
            raise DatasetValidationError(f"{q.id}: empty question text.")
        if not q.correct_answer.strip():
            raise DatasetValidationError(f"{q.id}: empty correct_answer.")
        if require_verified and q.metadata.get("verified") is not True:
            raise DatasetValidationError(f"{q.id}: metadata.verified must be True.")

        if q.is_multiple_choice:
            if not q.options or len(q.options) < 2:
                raise DatasetValidationError(f"{q.id}: multiple-choice question requires >= 2 options.")
            keys = tuple(q.options)
            expected_keys = LETTER_KEYS[: len(keys)]
            if keys != expected_keys:
                raise DatasetValidationError(f"{q.id}: option keys must be {expected_keys}, got {keys}.")
            vals = [norm_text(v) for v in q.options.values()]
            if any(not v for v in vals) or len(set(vals)) != len(vals):
                raise DatasetValidationError(f"{q.id}: options contain empty or duplicate values.")
            if q.correct_answer not in q.options:
                raise DatasetValidationError(f"{q.id}: correct_answer '{q.correct_answer}' not in options.")

        if q.is_image:
            if not q.image:
                raise DatasetValidationError(f"{q.id}: image question requires 'image' path.")
            if base_dir is not None and not (base_dir / q.image).is_file():
                raise DatasetValidationError(f"{q.id}: missing image file '{base_dir / q.image}'.")
        elif q.image is not None:
            raise DatasetValidationError(f"{q.id}: non-image question cannot set 'image'.")

        sig = f"{norm_text(q.question)}|{q.image or ''}"
        if sig in seen_prompts:
            raise DatasetValidationError(f"{q.id}: duplicate or near-duplicate question of '{seen_prompts[sig]}'.")
        seen_prompts[sig] = q.id


def provenance_level(q: Question) -> str:
    """What is actually known about a label. `metadata.verified` is a claim, not evidence, so it is not used here."""
    source = str(q.metadata.get("source", ""))
    if source.startswith("synthetic_"):
        return "automatically_generated"  # the answer comes from the generator that drew the question
    if source in {"curated_verified", "migrated_v1"}:
        return "author_curated"  # no record of an independent reviewer: not "independently reviewed"
    return "unverified"


def stratified_split(
    questions: list[Question],
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.6, 0.2, 0.2),
) -> list[Question]:
    """Reproducibly assign train/validation/test splits stratified by (category, difficulty).
    Questions that share `metadata["group"]` (the same source passage, template or family) always land in one split, so a close relative of a
    test question cannot sit in train. The group sits in the stratum of its first question, so with groups the ratios hold for groups and are
    approximate for questions. Without any group this is the plain per-question split."""
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")
    rng = random.Random(seed)  # nosec B311 - deterministic dataset split
    units: dict[str, list[Question]] = {}
    for q in questions:
        units.setdefault(str(q.metadata["group"]) if q.metadata.get("group") else f"\0{q.id}", []).append(q)
    buckets: dict[tuple[str, str], list[list[Question]]] = defaultdict(list)
    for members in units.values():
        buckets[(members[0].category, members[0].difficulty)].append(members)

    assigned: dict[str, str] = {}
    for key in sorted(buckets):
        items = list(buckets[key])
        rng.shuffle(items)
        n = len(items)
        n_train = round(n * ratios[0])
        n_val = round(n * ratios[1])
        if n >= 3:
            n_train = max(1, min(n - 2, n_train))
            n_val = max(1, min(n - n_train - 1, n_val))
        for i, members in enumerate(items):
            where = "train" if i < n_train else "validation" if i < n_train + n_val else "test"
            for q in members:
                assigned[q.id] = where

    return [Question(**{**q.to_dict(), "split": assigned[q.id]}) for q in questions]


def images_sha256(base_dir: Path, questions: list[Question]) -> str:
    """Hash of every referenced image file (path + bytes), so a replaced picture changes the manifest check."""
    h = hashlib.sha256()
    for rel in sorted({q.image for q in questions if q.image}):
        h.update(rel.encode("utf-8"))
        h.update((base_dir / rel).read_bytes())
    return h.hexdigest()


def dataset_sha256(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths, key=lambda x: x.name):
        h.update(p.name.encode("utf-8"))
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()
