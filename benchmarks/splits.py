"""Split manifest: which question is in which split, with a hash per split, and a check that the splits are clean.

    python -m benchmarks.splits write --dataset benchmarks/datasets/v2   # record the splits the question files define
    python -m benchmarks.splits check --dataset benchmarks/datasets/v2   # exit 1 on a bad split or a manifest that no longer matches

The question files carry the split of each question; this file is a second, independent record of them. Changing a split in one place
and not the other is caught. A hash of the IDs shows a split was not changed after it was recorded; it is not a lock (see `testlock`)."""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from benchmarks.dataset import norm_text
from benchmarks.leakage import leakage_report
from benchmarks.loader import LoadedDataset, load_dataset
from benchmarks.schemas.question import SPLITS, Question

SPLIT_MANIFEST = "split_manifest.json"
METHOD = "stratified by (category, difficulty), seeded; questions sharing metadata.group stay in one split"


def ids_hash(ids: list[str]) -> str:
    """SHA-256 of the sorted IDs as compact JSON: the same set of IDs always gives the same hash, whatever the order in the file."""
    return hashlib.sha256(json.dumps(sorted(ids), separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def _blocks(questions: list[Question]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for s in SPLITS:
        ids = sorted(q.id for q in questions if q.split == s)
        out[s] = {"count": len(ids), "ids": ids, "sha256": ids_hash(ids)}
    return out


def build_split_manifest(ds: LoadedDataset) -> dict[str, Any]:
    return {
        "manifest_version": 1,
        "dataset_version": ds.version,
        "dataset_sha256": ds.checksum,
        "seed": ds.manifest.get("seed"),
        "method": METHOD,
        "splits": _blocks(ds.questions),
        "image_splits": _blocks(ds.image_questions),
        "unverified_excluded": sorted(q.id for q in ds.unverified),
    }


def split_hashes(manifest: dict[str, Any]) -> dict[str, str]:
    """The hashes an experiment records, so a run names exactly which splits it used."""
    return {f"{kind}:{s}": manifest[kind][s]["sha256"] for kind in ("splits", "image_splits") for s in SPLITS}


def write_split_manifest(root: Path) -> dict[str, Any]:
    root = Path(root)
    manifest_path = root / "manifest.json"
    dataset_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dataset_manifest.pop("split_manifest_file", None)  # the loader does not need the pointer to load the questions
    manifest_path.write_text(json.dumps(dataset_manifest, indent=2) + "\n", encoding="utf-8")
    ds = load_dataset(root, require_split_manifest=False)
    out = build_split_manifest(ds)
    (root / SPLIT_MANIFEST).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    dataset_manifest["split_manifest_file"] = SPLIT_MANIFEST
    manifest_path.write_text(json.dumps(dataset_manifest, indent=2) + "\n", encoding="utf-8")
    return out


def compare_with_manifest(recorded: dict[str, Any], ds: LoadedDataset) -> list[str]:
    """Differences between the recorded manifest and what the question files say now. Cheap: runs on every load."""
    bad: list[str] = []
    if recorded.get("dataset_sha256") != ds.checksum:
        bad.append("split manifest was written for a different dataset hash")
    current = build_split_manifest(ds)
    for kind in ("splits", "image_splits"):
        for s in SPLITS:
            have, want = recorded.get(kind, {}).get(s) or {}, current[kind][s]
            if have.get("ids") != want["ids"]:
                moved = sorted(set(have.get("ids") or []) ^ set(want["ids"]))
                bad.append(f"{kind}.{s}: question files and manifest disagree on {len(moved)} ids, e.g. {moved[:3]}")
            elif have.get("sha256") != want["sha256"] or have.get("count") != want["count"]:
                bad.append(f"{kind}.{s}: recorded hash or count is wrong")
    if recorded.get("unverified_excluded") != current["unverified_excluded"]:
        bad.append("the list of unverified questions differs")
    return bad


def check_splits(root: Path) -> tuple[list[str], dict[str, Any]]:
    """Everything that can be wrong with the splits. -> (problems, report). An empty problem list means the splits are clean."""
    root = Path(root)
    problems: list[str] = []
    ds = load_dataset(root, require_split_manifest=False)
    path = root / SPLIT_MANIFEST
    if not path.is_file():
        problems.append(f"{SPLIT_MANIFEST} is missing; create it with: python -m benchmarks.splits write --dataset {root}")
    else:
        problems += compare_with_manifest(json.loads(path.read_text(encoding="utf-8")), ds)
    scored = ds.questions + ds.image_questions
    for s in ("train", "test"):
        if not any(q.split == s for q in ds.questions):
            problems.append(f"the {s} split is empty")
    seen: dict[str, str] = {}
    for q in ds.questions:
        key = norm_text(q.question)
        if key in seen and seen[key] != q.split:
            problems.append(f"exact duplicate question across splits: {q.id} ({q.split}) repeats a {seen[key]} question")
        seen.setdefault(key, q.split)
    groups: dict[str, set[str]] = defaultdict(set)
    for q in scored:
        if q.metadata.get("group"):
            groups[str(q.metadata["group"])].add(q.split)
    problems += [
        f"group {g!r} is spread over {sorted(sp)}: a close relative of a test question could be in train" for g, sp in groups.items() if len(sp) > 1
    ]
    leak = leakage_report(scored, root)
    problems += [
        f"near-duplicate across splits: {p['a']} ({p['splits'][0]}) ~ {p['b']} ({p['splits'][1]}), similarity {p['similarity']}"
        for p in leak["near_duplicate_pairs"]
        if p["cross_split"]
    ]
    problems += [f"identical image across splits: {i['ids']}" for i in leak["duplicate_images"] if i["cross_split"]]
    sources: dict[str, dict[str, int]] = defaultdict(lambda: dict.fromkeys(SPLITS, 0))
    for q in scored:
        sources[str(q.metadata.get("source", "unknown"))][q.split] += 1
    report = {
        "scored": len(scored),
        "groups": len(groups),
        "near_duplicate_pairs": len(leak["near_duplicate_pairs"]),
        "sources": {k: v for k, v in sorted(sources.items())},
        "unverified_excluded": len(ds.unverified),
    }
    return problems, report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="benchmarks.splits", description="Record and check the dataset splits")
    p.add_argument("command", choices=("write", "check"))
    p.add_argument("--dataset", default="benchmarks/datasets/v2")
    args = p.parse_args(argv)
    try:
        if args.command == "write":
            out = write_split_manifest(Path(args.dataset))
            print(f"Wrote {Path(args.dataset) / SPLIT_MANIFEST}: " + ", ".join(f"{s}={out['splits'][s]['count']}" for s in SPLITS))
            return 0
        problems, report = check_splits(Path(args.dataset))
    except (ValueError, FileNotFoundError, OSError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    print(
        f"{report['scored']} scored questions, {report['groups']} groups, {report['near_duplicate_pairs']} near-duplicate pairs, "
        f"{report['unverified_excluded']} unverified kept out"
    )
    for source, counts in report["sources"].items():
        print(f"  source {source}: {counts}")
    for item in problems:
        print(f"[FAIL] {item}")
    print("Splits OK" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
