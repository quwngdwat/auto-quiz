import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from benchmarks.dataset import dataset_sha256, images_sha256, validate_dataset
from benchmarks.ground_truth import GT_NAME, REVIEWS_NAME, check_ground_truth, read_ground_truth, read_reviews, split_by_verification
from benchmarks.schemas.question import Question


@dataclass(frozen=True)
class LoadedDataset:
    version: str
    checksum: str
    path: Path
    manifest: dict[str, Any]
    questions: list[Question]  # scored text questions only
    image_questions: list[Question]  # scored image questions only
    ground_truth: dict[str, dict[str, Any]] = field(default_factory=dict)  # a record for every question, scored or not
    unverified: list[Question] = field(default_factory=list)  # kept apart: never in a split, a prompt or a score

    def by_split(self, split: str, include_images: bool = False) -> list[Question]:
        pool = self.questions + (self.image_questions if include_images else [])
        return [q for q in pool if q.split == split]


def read_jsonl_questions(path: Path) -> list[Question]:
    items: list[Question] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(Question.from_dict(json.loads(line)))
    return items


def load_dataset(dataset_dir: str | Path, require_split_manifest: bool = True) -> LoadedDataset:
    root = Path(dataset_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing dataset manifest: {manifest_path}")
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)

    text_file = root / manifest.get("text_file", "questions.jsonl")
    gt_name = manifest.get("ground_truth_file")
    if not gt_name or not (root / gt_name).is_file():
        raise ValueError(f"Dataset has no ground truth file ({GT_NAME}). Create it with: python -m benchmarks.ground_truth init --dataset {root}")
    all_text = read_jsonl_questions(text_file)
    img_name = manifest.get("image_file")
    all_images = read_jsonl_questions(root / img_name) if img_name and (root / img_name).is_file() else []
    records = read_ground_truth(root / gt_name)
    problems = check_ground_truth(all_text + all_images, records, read_reviews(root / REVIEWS_NAME), root)
    if problems:
        raise ValueError(f"Ground truth is not consistent with the questions ({len(problems)} problems), first: {problems[0]}")
    questions, unverified_text = split_by_verification(all_text, records)
    image_questions, unverified_images = split_by_verification(all_images, records)
    validate_dataset(questions, base_dir=root)
    if image_questions:
        validate_dataset(image_questions, base_dir=root)
    unverified = unverified_text + unverified_images
    if unverified:
        validate_dataset(unverified, base_dir=root, require_verified=False)
    ids = [q.id for q in all_text + all_images]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate IDs between text and image datasets: {sorted({i for i in ids if ids.count(i) > 1})}")

    tracked = [text_file, root / gt_name] + ([root / img_name] if all_images and img_name else [])
    checksum = dataset_sha256(tracked)
    expected_sha = manifest.get("sha256")
    if expected_sha and checksum != expected_sha:
        raise ValueError(f"Dataset checksum mismatch: expected {expected_sha}, got {checksum}")

    expected_images = manifest.get("images_sha256")
    if expected_images:
        actual_images = images_sha256(root, all_images)
        if actual_images != expected_images:
            raise ValueError(f"Image checksum mismatch: expected {expected_images}, got {actual_images}")

    ds = LoadedDataset(
        version=str(manifest.get("version", "unknown")),
        checksum=checksum,
        path=root,
        manifest=manifest,
        questions=questions,
        image_questions=image_questions,
        ground_truth={str(r["question_id"]): r for r in records},
        unverified=unverified,
    )
    if require_split_manifest:
        from benchmarks.splits import SPLIT_MANIFEST, compare_with_manifest  # local: splits imports this module

        name = manifest.get("split_manifest_file")
        if not name or not (root / name).is_file():
            raise ValueError(f"Dataset has no split manifest ({SPLIT_MANIFEST}). Create it with: python -m benchmarks.splits write --dataset {root}")
        changed = compare_with_manifest(json.loads((root / name).read_text(encoding="utf-8")), ds)
        if changed:
            raise ValueError(
                f"Split manifest does not match the question files ({len(changed)} differences), first: {changed[0]}. If the change is intended, "
                f"review it, then run: python -m benchmarks.splits write --dataset {root}"
            )
    return ds
