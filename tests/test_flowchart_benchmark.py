"""The flowchart benchmark must be self-consistent: every answer key is re-derived by running the algorithm."""

import pytest
from PIL import Image, ImageChops

from autoquiz.triage import classify_text
from benchmarks import flowchart_evaluator
from benchmarks.generate_benchmark_images import DATASET, IMAGES, ROOT, ensure_images, generate_all, load_dataset

ITEMS = load_dataset(DATASET)
FIELDS = {"id", "category", "image_ref", "question_text", "options", "correct_answer", "execution_trace", "expected_keywords"}


def run_flowchart(item_id: str) -> str:
    """The same algorithms the diagrams draw, written as plain Python."""
    if item_id == "fc_001":
        total, i = 0, 1
        while i <= 5:
            total, i = total + i, i + 1
        return str(total)
    if item_id == "fc_002":
        n = 12
        r = n // 2 if n % 2 == 0 else 3 * n + 1
        return "BIG" if r > 5 else "SMALL"
    if item_id == "fc_003":
        a, b = 48, 18
        while b != 0:
            a, b = b, a % b
        return str(a)
    if item_id == "fc_004":
        return str(sum(1 for x in [3, 8, 2, 9, 4] if x % 2 == 0))
    count = 0
    for i in range(1, 4):
        count += sum(1 for _ in range(1, i + 1))
    return str(count)


def test_dataset_schema():
    assert [i["id"] for i in ITEMS] == ["fc_001", "fc_002", "fc_003", "fc_004", "fc_005"]
    assert {i["category"] for i in ITEMS} == {"iteration", "branching", "math_algorithm", "array_processing", "nested_loops"}
    for item in ITEMS:
        assert set(item) == FIELDS
        assert set(item["options"]) == {"A", "B", "C", "D"} and item["correct_answer"] in item["options"]
        assert item["execution_trace"] and item["expected_keywords"]
    assert len({i["correct_answer"] for i in ITEMS}) > 1  # a model that always says "B" must not score 100%


@pytest.mark.parametrize("item", ITEMS, ids=[i["id"] for i in ITEMS])
def test_answer_key_matches_a_real_run(item):
    assert item["options"][item["correct_answer"]] == run_flowchart(item["id"])


@pytest.mark.parametrize("item", ITEMS, ids=[i["id"] for i in ITEMS])
def test_committed_images_exist_and_are_sized(item):
    with Image.open(ROOT / item["image_ref"]) as img:
        assert img.format == "PNG" and img.size == (1000, 800)


def test_generator_is_deterministic(tmp_path):
    first = generate_all(tmp_path / "a")
    second = generate_all(tmp_path / "b")
    assert [p.name for p in first] == [i["image_ref"].split("/")[-1] for i in ITEMS]
    assert all(a.read_bytes() == b.read_bytes() for a, b in zip(first, second, strict=True))
    for generated in first:  # committed images match generated pixels across OSes
        with Image.open(generated) as g_img, Image.open(IMAGES / generated.name) as c_img:
            assert ImageChops.difference(g_img, c_img).getbbox() is None


def test_ensure_images_only_generates_what_is_missing(tmp_path):
    ensure_images(tmp_path)
    stamp = {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()}
    ensure_images(tmp_path)
    assert {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()} == stamp


@pytest.mark.parametrize("item", ITEMS, ids=[i["id"] for i in ITEMS])
def test_flowchart_questions_never_take_the_text_only_path(item):
    """Even with perfect OCR (options readable) a text-only model must not answer a diagram question."""
    ocr_text = item["question_text"] + "\n" + "\n".join(f"{k}. {v}" for k, v in item["options"].items())
    assert classify_text(ocr_text) == "mentions a figure"


def test_evaluator_mock_run(capsys):
    assert flowchart_evaluator.main(["--mock"]) == 0
    out = capsys.readouterr().out
    assert "Accuracy:        100.0%" in out and "Average latency:" in out and "MOCK RUN" in out


def test_evaluator_live_without_keys(monkeypatch, capsys):
    for info in flowchart_evaluator.PROVIDERS.values():
        monkeypatch.delenv(info["env"], raising=False)
    assert flowchart_evaluator.main([]) == 2
    assert "GROQ_API_KEY" in capsys.readouterr().err


def test_summary_counts_wrong_and_missing_answers():
    rows = [
        flowchart_evaluator.Row("a", "x", "A", "A", 100, "vision", 1.0),
        flowchart_evaluator.Row("b", "x", "B", "-", 300, "-", 0.0),
    ]
    text = flowchart_evaluator.summary(rows, "t")
    assert "Accuracy:        50.0%" in text and "Average latency: 200 ms" in text
