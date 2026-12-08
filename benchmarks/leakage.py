"""Train/validation/test leakage audit: duplicates that cross splits would let weights tuned on train inflate test scores.

python -m benchmarks.leakage benchmarks/datasets/v2          # exit code 1 when a cross-split pair is found
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

from benchmarks.dataset import norm_text
from benchmarks.loader import load_dataset
from benchmarks.schemas import Question

NEAR_DUPLICATE_JACCARD = 0.85  # character-trigram overlap of question + options; "17 x 6" vs "17 x 8" stays below it


def _trigrams(text: str) -> set[str]:
    t = f"  {norm_text(text)} "
    return {t[i : i + 3] for i in range(len(t) - 2)}


def _content(q: Question) -> str:
    return q.question + " " + " ".join((q.options or {}).values())


def leakage_report(questions: list[Question], base_dir: Path | None = None) -> dict[str, Any]:
    pairs: list[dict[str, Any]] = []
    grams = {q.id: _trigrams(_content(q)) for q in questions}
    for a, b in combinations(questions, 2):
        ga, gb = grams[a.id], grams[b.id]
        score = len(ga & gb) / len(ga | gb) if ga | gb else 0.0
        if score >= NEAR_DUPLICATE_JACCARD:
            pairs.append({"a": a.id, "b": b.id, "splits": [a.split, b.split], "similarity": round(score, 3), "cross_split": a.split != b.split})
    images: dict[str, list[Question]] = defaultdict(list)
    if base_dir is not None:
        for q in questions:
            if q.image and (base_dir / q.image).is_file():
                images[hashlib.sha256((base_dir / q.image).read_bytes()).hexdigest()].append(q)
    same_image = [
        {"ids": [q.id for q in qs], "splits": sorted({q.split for q in qs}), "cross_split": len({q.split for q in qs}) > 1}
        for qs in images.values()
        if len(qs) > 1
    ]
    return {
        "questions": len(questions),
        "near_duplicate_pairs": pairs,
        "duplicate_images": same_image,
        "cross_split_count": sum(bool(p["cross_split"]) for p in pairs) + sum(bool(i["cross_split"]) for i in same_image),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", help="dataset directory containing manifest.json")
    args = parser.parse_args(argv)
    ds = load_dataset(args.dataset)
    report = leakage_report(ds.by_split("train", True) + ds.by_split("validation", True) + ds.by_split("test", True), Path(args.dataset))
    print(
        f"questions={report['questions']} near_duplicate_pairs={len(report['near_duplicate_pairs'])} "
        f"duplicate_images={len(report['duplicate_images'])} cross_split={report['cross_split_count']}"
    )
    for p in report["near_duplicate_pairs"] + report["duplicate_images"]:
        print(" ", p)
    return 1 if report["cross_split_count"] else 0


if __name__ == "__main__":
    sys.exit(main())
