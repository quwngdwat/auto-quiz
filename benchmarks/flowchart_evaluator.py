"""Accuracy and latency of the hybrid pipeline on the flowchart benchmark.

    python -m benchmarks.flowchart_evaluator --mock    # offline harness check, NOT a real accuracy number
    python -m benchmarks.flowchart_evaluator           # live: needs GROQ_API_KEY and/or GEMINI_API_KEY

(`benchmarks/evaluator.py` already belongs to the V2 runner, hence the different file name.)
"""

import argparse
import asyncio
import json
import os
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from autoquiz.core.config import PROVIDERS
from autoquiz.pipeline import HybridResult, LLMCall, TriageFn, execute_hybrid_pipeline
from autoquiz.triage import TriageResult
from benchmarks.generate_benchmark_images import DATASET, ROOT, ensure_images, load_dataset


@dataclass
class Row:
    id: str
    category: str
    expected: str
    got: str
    latency_ms: float
    path: str
    keyword_hits: float

    @property
    def correct(self) -> bool:
        return self.got == self.expected


def keyword_hits(item: dict[str, Any], explanation: str) -> float:
    words = [w.lower() for w in item["expected_keywords"]]
    return sum(w in explanation.lower() for w in words) / len(words) if words else 1.0


async def evaluate(
    items: list[dict[str, Any]],
    keys: dict[str, str],
    call: LLMCall | None = None,
    triage: TriageFn | None = None,
    root: Path = ROOT,
) -> list[Row]:
    kwargs: dict[str, Any] = {}
    if call:
        kwargs["call"] = call
    if triage:
        kwargs["triage"] = triage
    rows = []
    for item in items:
        with Image.open(root / item["image_ref"]) as opened:
            img = opened.convert("RGB")
        res: HybridResult = await execute_hybrid_pipeline(img, keys, **kwargs)
        rows.append(
            Row(
                item["id"],
                item["category"],
                item["correct_answer"],
                res.answer or "-",
                res.latency_ms,
                res.path or "-",
                keyword_hits(item, res.explanation),
            )
        )
    return rows


def summary(rows: list[Row], title: str) -> str:
    lines = [title, f"{'id':<8}{'category':<18}{'expected':<10}{'got':<6}{'ms':>8}  path    ok"]
    lines += [f"{r.id:<8}{r.category:<18}{r.expected:<10}{r.got:<6}{r.latency_ms:>8.0f}  {r.path:<7} {'yes' if r.correct else 'NO'}" for r in rows]
    lat = [r.latency_ms for r in rows]
    lines += [
        "-" * 60,
        f"Accuracy:        {100 * sum(r.correct for r in rows) / len(rows):.1f}%  ({sum(r.correct for r in rows)}/{len(rows)})",
        f"Average latency: {statistics.fmean(lat):.0f} ms   (max {max(lat):.0f} ms)",
        f"Keyword hits:    {100 * statistics.fmean(r.keyword_hits for r in rows):.0f}% of expected keywords found in explanations",
    ]
    return "\n".join(lines)


def oracle(item: dict[str, Any]) -> LLMCall:
    async def call(prov: str, key: str, model: str, messages: list[dict[str, Any]], **kw: Any) -> tuple[str, str, float]:
        await asyncio.sleep(0.05)
        reply = {"answer": item["correct_answer"], "explanation": " ".join(item["expected_keywords"])}
        return f"{prov}/{model}", json.dumps(reply), 0.05

    return call


async def no_text(img: Image.Image) -> TriageResult:
    return TriageResult(False, "", 0.0, "mock")


async def _mock_rows(items: list[dict[str, Any]], root: Path) -> list[Row]:
    rows: list[Row] = []
    for item in items:
        rows += await evaluate([item], {"gemini": "mock", "groq": "mock"}, oracle(item), no_text, root)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="benchmarks.flowchart_evaluator", description=__doc__.splitlines()[0])
    parser.add_argument("--mock", action="store_true", help="offline run with an oracle provider (harness check only)")
    args = parser.parse_args(argv)
    ensure_images()
    items = load_dataset(DATASET)
    if args.mock:
        rows = asyncio.run(_mock_rows(items, ROOT))
        print(summary(rows, "MOCK RUN: oracle provider, only the harness and the pipeline overhead are measured"))
        return 0
    keys = {p: os.environ.get(info["env"], "") for p, info in PROVIDERS.items() if info["env"]}
    if not (keys.get("groq") or keys.get("gemini")):
        print("Live mode needs GROQ_API_KEY and/or GEMINI_API_KEY in the environment (or use --mock).", file=sys.stderr)
        return 2
    rows = asyncio.run(evaluate(items, keys))
    print(summary(rows, "LIVE RUN: hybrid pipeline on the flowchart benchmark"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
