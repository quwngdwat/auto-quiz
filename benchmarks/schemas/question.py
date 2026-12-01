from dataclasses import dataclass, field
from typing import Any

CATEGORIES = (
    "mathematics",
    "programming",
    "database",
    "networking",
    "general_knowledge",
    "image_based",
)
DIFFICULTIES = ("easy", "medium", "hard")
QUESTION_TYPES = ("multiple_choice", "open", "image_multiple_choice", "image_open")
SPLITS = ("train", "validation", "test")
LETTER_KEYS = ("A", "B", "C", "D", "E", "F")


@dataclass(frozen=True)
class Question:
    """One verified benchmark item with deterministic ground truth."""

    id: str
    category: str
    difficulty: str
    question_type: str
    question: str
    correct_answer: str
    split: str
    options: dict[str, str] | None = None
    explanation: str = ""
    image: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_multiple_choice(self) -> bool:
        return self.question_type in ("multiple_choice", "image_multiple_choice")

    @property
    def is_image(self) -> bool:
        return self.question_type in ("image_multiple_choice", "image_open") or self.image is not None

    def ordered_options(self) -> dict[int, str]:
        """Convert {'A': 'x', 'B': 'y', ...} -> {1: 'x', 2: 'y', ...} for autoquiz.engine."""
        if not self.options:
            return {}
        return {i: self.options[k] for i, k in enumerate(self.options, 1)}

    def correct_choice_number(self) -> int | None:
        if not self.options or self.correct_answer not in self.options:
            return None
        return list(self.options).index(self.correct_answer) + 1

    def to_prompt_text(self) -> str:
        """Render as numbered choices matching Auto-Quiz's native text solver format."""
        if not self.options:
            return self.question
        lines = [f"{i}) {text}" for i, text in enumerate(self.options.values(), 1)]
        return f"{self.question}\n" + "\n".join(lines)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Question":
        return cls(
            id=str(raw["id"]),
            category=str(raw["category"]),
            difficulty=str(raw["difficulty"]),
            question_type=str(raw["question_type"]),
            question=str(raw["question"]),
            correct_answer=str(raw["correct_answer"]),
            split=str(raw["split"]),
            options=dict(raw["options"]) if raw.get("options") is not None else None,
            explanation=str(raw.get("explanation") or ""),
            image=str(raw["image"]) if raw.get("image") else None,
            metadata=dict(raw.get("metadata") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "category": self.category,
            "difficulty": self.difficulty,
            "question_type": self.question_type,
            "question": self.question,
            "options": self.options,
            "correct_answer": self.correct_answer,
            "explanation": self.explanation,
            "image": self.image,
            "split": self.split,
            "metadata": self.metadata,
        }
