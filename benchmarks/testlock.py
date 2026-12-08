"""Test set lock: a recorded fingerprint of the test questions and their answers, and a history of every time it changed.

    python -m benchmarks.testlock lock   --dataset benchmarks/datasets/v2 --reason "initial lock"
    python -m benchmarks.testlock check  --dataset benchmarks/datasets/v2      # exit 1 if the test set is not the locked one
    python -m benchmarks.testlock status --dataset benchmarks/datasets/v2

What this does: an experiment refuses to run, and the independent evaluator refuses to pass, when the test questions or their answers
differ from the locked ones. Changing the test set is allowed only as a new dataset version, and the old fingerprint stays in the history,
so results measured on different test sets are never presented as one.

What this does not do: a hash is not a safe. Anyone who can edit the repository can edit the test set and the lock together. What the lock
adds is that doing so is a visible change in `history` (new version, reason, previous fingerprint) that a reviewer of the commit can see.
Keep `test_lock.json` under review (branch protection or CODEOWNERS); the lock cannot enforce that by itself.

What a lock run records (`kind` of every history entry):
    locked                    the first lock
    version_only              only the dataset version changed; the test fingerprint, train, validation and metadata did not
    train_validation_changed  train or validation questions changed; the test fingerprint did not
    metadata_changed          ground-truth records or manifest fields changed; no question did
    test_changed              the test fingerprint changed. Never recorded automatically: it needs `--allow-test-change`, a reason and a new
                              dataset version, and keeps the before/after fingerprints
A version-only, train/validation or metadata update never pretends the test set changed: the fingerprint stays, the history grows.

Labels never reach fitting: `assert_fit_data_has_no_test` is called before every strategy is prepared, the adaptive engine refuses test
observations itself, and `state_fingerprint` proves that what was fitted did not change while the validation and test questions were scored.
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from autoquiz.core.atomic import atomic_write_text
from benchmarks.loader import LoadedDataset, load_dataset
from benchmarks.schemas.question import Question

LOCK_NAME = "test_lock.json"
LOCK_VERSION = 2  # 2: history entries carry a `kind`, the lock carries `parts` (train, validation, metadata fingerprints)
KINDS = ("locked", "version_only", "train_validation_changed", "metadata_changed", "test_changed")
DERIVED_MANIFEST_KEYS = {
    "version",
    "sha256",
    "images_sha256",
    "text_count",
    "image_count",
    "total_count",
    "splits",
    "image_splits",
    "verification_summary",
}


class TestLeakageError(ValueError):
    """Test questions or labels were about to be used for fitting, calibrating or tuning."""

    __test__ = False  # not a pytest test class


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=repr)


def state_fingerprint(state: Any) -> str:
    """Hash of whatever a strategy fitted. Equal before and after scoring means scoring did not change it."""
    return hashlib.sha256(_canonical(state).encode("utf-8")).hexdigest()


def assert_fit_data_has_no_test(questions: list[Question], where: str) -> None:
    leaked = [q.id for q in questions if q.split == "test"]
    if leaked:
        raise TestLeakageError(f"{where}: {len(leaked)} test question(s) were passed for fitting, e.g. {leaked[:3]}")


def fingerprint_split(ds: LoadedDataset, split: str) -> str:
    """Hash of every question of a split with its options and correct answer (and its image bytes). A change to any of them changes it;
    a change to another split, or to how a record was verified, does not."""
    entries = []
    for q in sorted(ds.by_split(split, include_images=True), key=lambda q: q.id):
        image = hashlib.sha256((ds.path / q.image).read_bytes()).hexdigest() if q.image else None
        entries.append(
            {
                "id": q.id,
                "question": q.question,
                "options": q.options or None,
                "correct_answer": q.correct_answer,
                "question_type": q.question_type,
                "category": q.category,
                "difficulty": q.difficulty,
                "image_sha256": image,
            }
        )
    return hashlib.sha256(_canonical(entries).encode("utf-8")).hexdigest()


def fingerprint_test_set(ds: LoadedDataset) -> str:
    return fingerprint_split(ds, "test")


def dataset_parts(ds: LoadedDataset) -> dict[str, str]:
    """Everything a lock watches besides the test set. Metadata = ground-truth records and the manifest fields that are not derived."""
    manifest = {k: v for k, v in ds.manifest.items() if k not in DERIVED_MANIFEST_KEYS}
    return {
        "train_fingerprint": fingerprint_split(ds, "train"),
        "validation_fingerprint": fingerprint_split(ds, "validation"),
        "metadata_fingerprint": hashlib.sha256(_canonical({"ground_truth": ds.ground_truth, "manifest": manifest}).encode("utf-8")).hexdigest(),
    }


class LockError(ValueError):
    """The lock file cannot be used (missing, corrupt, not a lock) or a change to it needs a deliberate step."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def lock_chain_problems(lock: dict[str, Any]) -> list[str]:
    """Is the history itself coherent: each entry names the one before it, a test_changed entry is a new dataset version with a new fingerprint,
    and every other kind keeps the fingerprint (a version-only entry that changed it would hide a test change)."""
    bad: list[str] = []
    history = lock.get("history")
    if not isinstance(history, list) or not history or not all(isinstance(e, dict) for e in history):
        return ["the lock has no usable history"]
    for i, e in enumerate(history):
        kind = e.get("kind", "locked" if i == 0 else "test_changed")  # a version-1 lock has no kinds: every later entry was a test change
        if kind not in KINDS:
            bad.append(f"history[{i}] has an unknown kind {kind!r}")
        want_prev = history[i - 1].get("test_fingerprint") if i else None
        if e.get("previous_fingerprint") != want_prev:
            bad.append(f"history[{i}] does not name the fingerprint before it")
        if not str(e.get("reason", "")).strip():
            bad.append(f"history[{i}] has no reason")
        if not i:
            continue
        before = history[i - 1]
        if kind == "test_changed":
            if e.get("dataset_version") == before.get("dataset_version"):
                bad.append(f"history[{i}] changed the test set without a new dataset version")
            if e.get("test_fingerprint") == before.get("test_fingerprint"):
                bad.append(f"history[{i}] repeats the previous fingerprint")
        elif e.get("test_fingerprint") != before.get("test_fingerprint"):
            bad.append(f"history[{i}] is a {kind} entry but the test fingerprint changed")
    last = history[-1]
    if lock.get("test_fingerprint") != last.get("test_fingerprint") or lock.get("dataset_version") != last.get("dataset_version"):
        bad.append("the lock's current fingerprint or version differs from its last history entry")
    return bad


def read_lock(path: Path) -> dict[str, Any]:
    """The lock as a dict, or LockError saying what is wrong with the file. Never guesses and never rewrites a file it cannot read."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        raise LockError(f"{path.name} cannot be read: {e}") from e
    try:
        lock = json.loads(text)
    except ValueError as e:
        raise LockError(f"{path.name} is not valid JSON ({e}); restore it from version control, it is not overwritten") from e
    if not isinstance(lock, dict) or not isinstance(lock.get("history"), list) or "test_fingerprint" not in lock:
        raise LockError(f"{path.name} is not a test-set lock (no history or test_fingerprint); it is not overwritten")
    return lock


def classify_change(lock: dict[str, Any], ds: LoadedDataset) -> tuple[str, dict[str, Any]]:
    """What differs between the dataset and what the lock last recorded.
    -> (kind, details). kind: unchanged | version_only | train_validation_changed | metadata_changed | test_changed.
    details["parts_known"] is False for a lock that predates `parts`: train/validation/metadata could not be compared, and nothing is guessed."""
    now_parts = dataset_parts(ds)
    before_parts = lock.get("parts") if isinstance(lock.get("parts"), dict) else None
    changed: list[str] = []
    if before_parts:
        changed = [k.removesuffix("_fingerprint") for k, v in now_parts.items() if before_parts.get(k) != v]
    details: dict[str, Any] = {
        "parts_known": before_parts is not None,
        "changed_parts": changed,
        "version_changed": lock.get("dataset_version") != ds.version,
    }
    if lock.get("test_fingerprint") != fingerprint_test_set(ds):
        return "test_changed", details
    if "train" in changed or "validation" in changed:
        return "train_validation_changed", details
    if changed:
        return "metadata_changed", details
    return ("version_only" if details["version_changed"] else "unchanged"), details


def check_lock(root: Path, ds: LoadedDataset) -> list[str]:
    path = Path(root) / LOCK_NAME
    if not path.exists():
        return [f'the dataset has no {LOCK_NAME}; lock it with: python -m benchmarks.testlock lock --dataset {root} --reason "initial lock"']
    try:
        lock = read_lock(path)
    except LockError as e:
        return [str(e)]
    bad = lock_chain_problems(lock)
    if lock.get("test_fingerprint") != fingerprint_test_set(ds):
        bad.append(
            "the test questions or answers are not the locked ones. Results on a changed test set are not comparable: bump the dataset version "
            "in manifest.json, then re-lock with --allow-test-change and a reason"
        )
    if lock.get("dataset_version") != ds.version:
        bad.append(
            f"the lock is for dataset version {lock.get('dataset_version')!r}, the dataset says {ds.version!r}. If the test set is unchanged, "
            "record the new version with: python -m benchmarks.testlock lock"
        )
    return bad


def _entry(kind: str, ds: LoadedDataset, lock: dict[str, Any] | None, reason: str, **more: Any) -> dict[str, Any]:
    return {
        "kind": kind,
        "dataset_version": ds.version,
        "test_fingerprint": fingerprint_test_set(ds),
        "test_count": len(ds.by_split("test", include_images=True)),
        "locked_utc": _now(),
        "reason": reason.strip(),
        "previous_fingerprint": lock["test_fingerprint"] if lock else None,
        "previous_dataset_version": lock.get("dataset_version") if lock else None,
        **more,
    }


NOTE = (
    "A hash detects a change; it does not stop one. Whoever can edit the repository can edit the test set and this file together, "
    "which is why every change is a history entry with its kind, a timestamp, a reason and the previous fingerprint and version."
)


def write_lock(root: Path, ds: LoadedDataset, reason: str = "", *, allow_test_change: bool = False) -> tuple[dict[str, Any], str]:
    """Create the lock or record what changed since it was written. -> (lock, what), what being the kind recorded, "unchanged" or "migrated".
    A changed test fingerprint is never recorded on its own: it needs allow_test_change, a reason and a new dataset version."""
    path = Path(root) / LOCK_NAME
    parts = dataset_parts(ds)
    if not path.exists():
        if not reason.strip():
            raise ValueError("a reason is required")
        entry = _entry("locked", ds, None, reason)
        lock = {
            "lock_version": LOCK_VERSION,
            "history": [entry],
            "note": NOTE,
            "dataset_version": ds.version,
            "test_fingerprint": entry["test_fingerprint"],
            "parts": parts,
        }
        atomic_write_text(path, json.dumps(lock, indent=2, ensure_ascii=False) + "\n")
        return lock, "locked"
    lock = read_lock(path)  # a corrupt lock stops here; it is never replaced by a fresh one
    problems = lock_chain_problems(lock)
    if problems:
        raise LockError("the lock's history is not coherent, it is not changed: " + "; ".join(problems))
    kind, details = classify_change(lock, ds)
    history: list[dict[str, Any]] = lock["history"]
    legacy = not isinstance(lock.get("parts"), dict)
    if kind == "unchanged":
        if not legacy:
            return lock, "unchanged"
        lock = migrate_lock(lock, ds)  # records the parts as they are now; the history is not touched
        atomic_write_text(path, json.dumps(lock, indent=2, ensure_ascii=False) + "\n")
        return lock, "migrated"
    if kind == "test_changed":
        before, after = lock["test_fingerprint"], fingerprint_test_set(ds)
        if not allow_test_change:
            raise LockError(
                f"the test set changed (fingerprint {before[:16]} -> {after[:16]}). The lock is not updated by itself: bump the dataset version, "
                "then re-lock deliberately with --allow-test-change and --reason"
            )
        if ds.version == lock.get("dataset_version"):
            raise ValueError(
                f"the test set changed but the dataset version is still {ds.version!r}. Set a new version in manifest.json first, so results on "
                "the old test set are not mixed with the new one"
            )
        if not reason.strip():
            raise ValueError("a reason is required")
        history.append(_entry("test_changed", ds, lock, reason, before_fingerprint=before, after_fingerprint=after))
    else:
        note = (
            ""
            if details["parts_known"]
            else "train, validation and metadata were not recorded by this lock, so changes to them could not be compared"
        )
        what = {
            "version_only": f"dataset version {lock.get('dataset_version')} -> {ds.version}; test set unchanged",
            "train_validation_changed": "train or validation questions changed; test set unchanged",
            "metadata_changed": "ground-truth records or manifest fields changed; no question did, test set unchanged",
        }[kind]
        history.append(_entry(kind, ds, lock, reason.strip() or what, changed_parts=details["changed_parts"], **({"note": note} if note else {})))
    lock.update(
        {"lock_version": LOCK_VERSION, "note": NOTE, "dataset_version": ds.version, "test_fingerprint": fingerprint_test_set(ds), "parts": parts}
    )
    atomic_write_text(path, json.dumps(lock, indent=2, ensure_ascii=False) + "\n")
    return lock, kind


def migrate_lock(lock: dict[str, Any], ds: LoadedDataset) -> dict[str, Any]:
    """Version-1 lock -> version 2. Pure: a new dict, the history is copied as it is. The parts are taken from `ds` AS THEY ARE NOW: what they were
    when the lock was first written is unknown, and the migration says so instead of inventing it."""
    out = json.loads(json.dumps(lock))
    out.update(
        {
            "lock_version": LOCK_VERSION,
            "parts": dataset_parts(ds),
            "migration": {
                "from": lock.get("lock_version", 1),
                "to": LOCK_VERSION,
                "utc": _now(),
                "note": "train, validation and metadata fingerprints did not exist before this migration; they start from the dataset as it was then",
            },
        }
    )
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="benchmarks.testlock", description="Lock and check the test set")
    p.add_argument("command", choices=("lock", "check", "status"))
    p.add_argument("--dataset", default="benchmarks/datasets/v2")
    p.add_argument("--reason", default="")
    p.add_argument(
        "--allow-test-change", action="store_true", help="lock: deliberately record a CHANGED test set (new dataset version and --reason required)"
    )
    args = p.parse_args(argv)
    root = Path(args.dataset)
    try:
        ds = load_dataset(root)
        if args.command == "lock":
            lock, what = write_lock(root, ds, args.reason, allow_test_change=args.allow_test_change)
            print(f"Test set {what}: version {lock['dataset_version']}, fingerprint {lock['test_fingerprint'][:16]}, history {len(lock['history'])}")
            return 0
        problems = check_lock(root, ds)
    except (ValueError, FileNotFoundError, OSError) as e:  # LockError is a ValueError
        print(f"Error: {e}", file=sys.stderr)
        return 1
    if args.command == "status":
        n = len(ds.by_split("test", include_images=True))
        print(f"dataset version {ds.version}, test fingerprint {fingerprint_test_set(ds)[:16]}, test questions {n}")
    for item in problems:
        print(f"[FAIL] {item}")
    print("Test set matches its lock" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
