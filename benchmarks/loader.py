import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.dataset import dataset_sha256, validate_dataset
from benchmarks.schemas.question import Question


@dataclass(frozen=True)
class LoadedDataset:
    version: str
    checksum: str
    path: Path
    manifest: dict[str, Any]
    questions: list[Question]
    image_questions: list[Question]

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


def load_dataset(dataset_dir: str | Path) -> LoadedDataset:
    root = Path(dataset_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing dataset manifest: {manifest_path}")
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)

    text_file = root / manifest.get("text_file", "questions.jsonl")
    questions = read_jsonl_questions(text_file)
    validate_dataset(questions, base_dir=root)

    image_questions: list[Question] = []
    img_name = manifest.get("image_file")
    if img_name and (root / img_name).is_file():
        image_questions = read_jsonl_questions(root / img_name)
        validate_dataset(image_questions, base_dir=root)
        overlap = {q.id for q in questions} & {q.id for q in image_questions}
        if overlap:
            raise ValueError(f"Duplicate IDs between text and image datasets: {sorted(overlap)}")

    tracked = [text_file] + ([root / img_name] if image_questions and img_name else [])
    checksum = dataset_sha256(tracked)
    expected_sha = manifest.get("sha256")
    if expected_sha and checksum != expected_sha:
        raise ValueError(f"Dataset checksum mismatch: expected {expected_sha}, got {checksum}")

    return LoadedDataset(
        version=str(manifest.get("version", "unknown")),
        checksum=checksum,
        path=root,
        manifest=manifest,
        questions=questions,
        image_questions=image_questions,
    )
