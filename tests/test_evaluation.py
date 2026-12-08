"""Unit tests for autoquiz.engine.evaluation (calibration, metrics, McNemar, markdown report)."""

from collections import Counter
from pathlib import Path

import pytest

from autoquiz.engine import evaluation as ev
from benchmarks.loader import load_dataset

V2_DIR = Path(__file__).resolve().parent.parent / "benchmarks" / "datasets" / "v2"


def test_dataset_is_well_formed_and_balanced():
    ds = load_dataset(V2_DIR)
    for split in ("train", "validation", "test"):
        counts = Counter(q.correct_answer for q in ds.by_split(split) if q.is_multiple_choice)
        assert set(counts) == {"A", "B", "C", "D"}
        assert max(counts.values()) - min(counts.values()) <= 1


def test_metric_values():
    assert ev.brier([1.0, 0.0], [True, False]) == 0
    assert ev.brier([], []) == ev.ece([], []) == 0
    assert ev.ece([0.9] * 10, [True] * 9 + [False]) == pytest.approx(0)
    assert ev.ece([0.9] * 2, [False] * 2) == pytest.approx(0.9)
    assert ev.macro_prf([1, 2], [1, 2]) == (1, 1, 1)
    assert ev.macro_prf([None, None], [1, 2]) == (0, 0, 0)
    assert ev.mcnemar_p([True], [True]) == 1
    assert ev.mcnemar_p([True] * 10, [False] * 10) == pytest.approx(2 / 1024)


def test_binning_and_threshold():
    table = ev.fit_binning([0.95] * 8, [True] * 8)
    assert ev.apply_binning(table, 1.0) == pytest.approx((8 + 0.95) / 9)
    ds = [ev.Decision(1, 0.4), ev.Decision(1, 0.9)]
    assert ev.choose_threshold(ds, [2, 1]) == 0.9
    assert ev.choose_threshold(ds, [2, 2]) > 1


def synthetic_rows():
    """Made-up replies used to test the arithmetic only. They are not benchmark results."""
    ds = load_dataset(V2_DIR)
    items = [
        ev.Item(q.id, q.split, q.correct_choice_number() or 1) for q in ds.questions if q.split in ("validation", "test") and q.is_multiple_choice
    ]
    responses: dict[str, dict[str, ev.Response]] = {}
    for i, item in enumerate(items):
        wrong = item.answer % 4 + 1
        for model, bad_every in (("t/a", 5), ("t/b", 4), ("t/c", 3)):
            responses.setdefault(model, {})[item.qid] = ev.Response(
                wrong if i % bad_every == 0 else item.answer,
                1.0,
                0.001 if model == "t/a" else 0.0,
            )
    return items, responses


def test_report_compares_all_methods():
    items, responses = synthetic_rows()
    text = ev.to_markdown(ev.compare(items, responses))
    for name in ("single: t/a", "majority voting", "weighted voting", "weighted + calibration", "weighted + abstention"):
        assert name in text


def test_a_missing_split_is_an_error():
    with pytest.raises(ValueError):
        ev.compare([ev.Item("a", "test", 1)], {"m": {}})
