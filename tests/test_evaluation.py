import json
from collections import Counter
from pathlib import Path

import pytest

from autoquiz import benchmark
from autoquiz.core.exceptions import RateLimited
from autoquiz.engine import evaluation as ev

DATASET = str(Path(__file__).parent.parent / "benchmarks" / "dataset.jsonl")


def test_dataset_is_well_formed_and_balanced():
    rows = benchmark.read_jsonl(DATASET)
    assert len({r["id"] for r in rows}) == len(rows) == 60
    for r in rows:
        assert len(set(r["options"])) == 4 and r["answer"] in ev.CHOICES
    for split in ("validation", "test"):
        counts = Counter(r["answer"] for r in rows if r["split"] == split)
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
    rows = []
    for i, q in enumerate(benchmark.read_jsonl(DATASET)):
        wrong = q["answer"] % 4 + 1
        for model, bad_every in (("t/a", 5), ("t/b", 4), ("t/c", 3)):
            rows.append({"model": model, "id": q["id"], "latency": 1.0,
                         "choice": wrong if i % bad_every == 0 else q["answer"]})
    return rows


def test_report_compares_all_methods(tmp_path, capsys):
    text = benchmark.report(benchmark.read_jsonl(DATASET), synthetic_rows(), {"t/a": 0.001})
    for name in ("single: t/a", "majority voting", "weighted voting", "weighted + calibration",
                 "weighted + abstention"):
        assert name in text
    path = tmp_path / "r.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in synthetic_rows()))
    prices = tmp_path / "p.json"
    prices.write_text('{"t/a": 1}')
    assert benchmark.main(["report", str(path), "--dataset", DATASET, "--prices", str(prices)]) == 0
    path.write_text(json.dumps(synthetic_rows()[0]) + "\n")
    assert benchmark.main(["report", str(path), "--dataset", DATASET]) == 1
    assert "incomplete" in capsys.readouterr().err


def test_a_missing_split_is_an_error():
    with pytest.raises(ValueError):
        ev.compare([ev.Item("a", "test", 1)], {"m": {}})


def test_collect_resumes_and_stops_on_rate_limit(tmp_path):
    data = benchmark.read_jsonl(DATASET)[:3]
    out = str(tmp_path / "x" / "r.jsonl")
    seen = []

    def llm(provider, key, model, messages):
        seen.append(model)
        if len(seen) == 2:
            raise RuntimeError("boom")
        if len(seen) == 3 and len(benchmark.read_jsonl(out)) >= 2:
            raise RateLimited("p/m", 5)
        return "p/m", f"{data[0]['answer']}) {data[0]['options'][data[0]['answer'] - 1]}", 0.1

    assert benchmark.collect(data, [("p", "m")], {"p": "k"}, out, llm=llm, pause=0) == 2
    assert benchmark.collect(data, [("p", "m")], {"p": "k"}, out, llm=llm, pause=0) == 2
    rows = benchmark.read_jsonl(out)
    assert rows[0]["choice"] == data[0]["answer"] and rows[1]["error"] == "boom" and len(rows) == 4
    assert rows[2]["error"] == "" and rows[3]["error"] == ""


def test_collect_without_keys(monkeypatch, capsys):
    for name in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY", "COHERE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    assert benchmark.main(["collect", "--dataset", DATASET, "--out", "unused"]) == 2
