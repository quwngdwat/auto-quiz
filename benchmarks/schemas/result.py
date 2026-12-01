from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class ModelResponseRecord:
    """Single model invocation telemetry recorded during a strategy evaluation."""

    model: str
    provider: str
    raw_answer: str | None
    normalized_key: str | None
    latency_s: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    timed_out: bool = False
    error: str = ""
    weight: float = 1.0


@dataclass(frozen=True)
class QuestionEvaluation:
    """Strategy output for one question on one split."""

    strategy: str
    question_id: str
    category: str
    difficulty: str
    split: str
    predicted_raw: str | None
    predicted_label: str | None  # "A".."F" for MC, or normalized text for open
    ground_truth: str
    correct: bool
    answered: bool
    confidence: float | None  # normalized to [0, 1]
    latency_s: float
    requests_count: int
    timeout_count: int
    error_count: int
    input_tokens: int | None
    output_tokens: int | None
    cost_usd: float | None  # None = unknown cost (never coerced to 0.0)
    unknown_cost_requests: int
    model_responses: tuple[ModelResponseRecord, ...] = ()
    stage_failures: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["model_responses"] = [asdict(r) for r in self.model_responses]
        return d


@dataclass(frozen=True)
class ImageStageResult:
    """Evaluation outcome for one image-benchmark question under a specific mode."""

    mode: str  # text_only | transcription | image_direct | full_pipeline
    question_id: str
    expected_transcript: str
    actual_transcript: str | None
    transcription_exact: bool
    char_error_rate: float | None
    token_error_rate: float | None
    option_extraction_ok: bool
    predicted_label: str | None
    ground_truth: str
    correct: bool
    latency_s: float
    error: str = ""


@dataclass(frozen=True)
class StrategySummary:
    """Aggregated evaluation summary for one strategy."""

    strategy: str
    evaluated_n: int
    answered_n: int
    failed_n: int
    classification: dict[str, Any]
    calibration: dict[str, Any]
    latency: dict[str, Any]
    cost: dict[str, Any]
    by_category: dict[str, dict[str, Any]]
    by_difficulty: dict[str, dict[str, Any]]
    by_model: dict[str, dict[str, Any]]
    baseline_comparison: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
