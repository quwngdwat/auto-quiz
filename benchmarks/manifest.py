"""Experiment manifest: what was run, on which data, with which code, and the SHA-256 of every artifact.

A hash shows that a file was not changed after the manifest was written. It does not show that the inputs were true,
that the provider calls really happened, or that the labels are right."""

import hashlib
import importlib.metadata
import json
import platform
import shutil
import subprocess  # nosec B404 - only runs `git` with fixed arguments to read the revision
from pathlib import Path
from typing import Any

from autoquiz.engine.prompts import TEXT_PROMPT_HEAD
from benchmarks.artifact_guard import assert_no_credentials
from benchmarks.splits import split_hashes
from benchmarks.testlock import LOCK_NAME
from evaluation import EVALUATOR_VERSION

MANIFEST_NAME = "experiment_manifest.json"
ARTIFACTS = (
    "benchmark_results.json",
    "benchmark_metadata.json",
    "benchmark_summary.md",
    "benchmark_comparison.csv",
    "provider_request_evidence.csv",
    "provider_attempt_ledger.jsonl",
)
DEPENDENCIES = ("requests", "pillow", "mss", "keyring", "keyboard", "pytesseract")
MOCK_NOTICE = "MOCK / NOT REAL PROVIDER EVIDENCE"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_hash(obj: Any) -> str:
    """SHA-256 of the JSON with sorted keys and no spaces, so the same content always gives the same hash."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def _git(root: Path, *args: str) -> str | None:
    exe = shutil.which("git")
    if not exe:
        return None
    try:
        done = subprocess.run([exe, "-C", str(root), *args], capture_output=True, text=True, timeout=10, check=True)  # nosec B603
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip()


def _version(pkg: str) -> str | None:
    try:
        return importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return None


def build_manifest(out_dir: Path, config: dict[str, Any], dataset_path: Path, repo_root: Path) -> dict[str, Any]:
    results = json.loads((out_dir / "benchmark_results.json").read_text(encoding="utf-8"))
    meta = results["metadata"]
    commit = _git(repo_root, "rev-parse", "HEAD")
    dirty = _git(repo_root, "status", "--porcelain")
    try:
        shown = str(dataset_path.resolve().relative_to(repo_root.resolve()))
    except ValueError:
        shown = dataset_path.name  # never write an absolute path of the user's machine
    mock = meta.get("execution_mode") == "mock"
    return {
        "manifest_version": 1,
        "evidence_class": "mock" if mock else "live",
        **({"notice": MOCK_NOTICE} if mock else {}),
        "experiment_id": meta.get("experiment_id", ""),
        "timestamp_utc": meta.get("timestamp_utc"),
        "git_commit": commit,
        "source_revision": "unknown: not a git checkout" if commit is None else ("dirty: uncommitted changes" if dirty else "clean"),
        "software_version": meta.get("software_version"),
        "evaluator_version": EVALUATOR_VERSION,
        "python_version": platform.python_version(),
        "dependency_versions": {p: _version(p) for p in DEPENDENCIES},
        "seed": meta.get("seed"),
        "dataset": {
            "path": shown,
            "version": meta.get("dataset_version"),
            "split_counts": meta.get("dataset_counts"),
            "verification_breakdown": meta.get("verification_breakdown"),
            "unverified_excluded": meta.get("unverified_excluded"),
            **_split_info(dataset_path),
        },
        "dataset_hash": meta.get("dataset_checksum"),
        "test_lock": _lock_info(dataset_path, meta),
        "configuration": config,
        "configuration_hash": canonical_hash(config),
        "prompt_hash": hashlib.sha256(TEXT_PROMPT_HEAD.encode("utf-8")).hexdigest(),
        "predictions_hash": canonical_hash(results["evaluations"]),
        "providers": sorted(meta.get("providers_configured", {})),
        "models": meta.get("models_configured", []),
        "files": {name: sha256_file(out_dir / name) for name in ARTIFACTS if (out_dir / name).is_file()},
    }


def _split_info(dataset_path: Path) -> dict[str, Any]:
    path = dataset_path / "split_manifest.json"
    if not path.is_file():
        return {"split_hashes": None, "split_manifest_sha256": None}
    return {"split_hashes": split_hashes(json.loads(path.read_text(encoding="utf-8"))), "split_manifest_sha256": sha256_file(path)}


def _lock_info(dataset_path: Path, meta: dict[str, Any]) -> dict[str, Any]:
    """What the run measured against, beside what the lock file says. A hash detects a changed test set; it does not prevent one."""
    frozen = meta.get("frozen_state") or {}
    out: dict[str, Any] = {
        "test_fingerprint": meta.get("test_fingerprint"),
        "fitted_state_unchanged_by_scoring": all(e.get("unchanged") is True for e in frozen.values()) if frozen else None,
        "lock_file": None,
        "lock_file_sha256": None,
        "matches_lock": False,
        "history": [],
        "note": "A hash detects a change to the test set; it does not prevent one. Review changes to test_lock.json like any other code change.",
    }
    path = dataset_path / LOCK_NAME
    if path.is_file():
        lock = json.loads(path.read_text(encoding="utf-8"))
        out.update(
            {
                "lock_file": LOCK_NAME,
                "lock_file_sha256": sha256_file(path),
                "matches_lock": lock.get("test_fingerprint") == meta.get("test_fingerprint"),
                "history": [{k: e.get(k) for k in ("dataset_version", "test_fingerprint", "locked_utc", "reason")} for e in lock.get("history", [])],
            }
        )
    return out


def write_manifest(out_dir: Path, config: dict[str, Any], dataset_path: Path, repo_root: Path, secrets: tuple[str, ...] = ()) -> Path:
    path = out_dir / MANIFEST_NAME
    text = json.dumps(build_manifest(out_dir, config, dataset_path, repo_root), indent=2, ensure_ascii=False) + "\n"
    assert_no_credentials(text, "experiment manifest", secrets)
    path.write_text(text, encoding="utf-8")
    return path
