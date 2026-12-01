"""Benchmark V2 CLI entry point.

Examples:
    python -m benchmarks.runner --dataset benchmarks/datasets/v2 --strategy all --mock
    python -m benchmarks.runner --dataset benchmarks/datasets/v2 --strategy single,majority,weighted --seed 42 --mock
    python -m benchmarks.runner --dataset benchmarks/datasets/v2 --strategy weighted --live
"""
import argparse
import os
import sys
from pathlib import Path

from autoquiz.capture.image_processor import to_data_url
from autoquiz.core.config import PROVIDERS
from autoquiz.core.logger import redact
from benchmarks.cost_tracker import load_pricing
from benchmarks.evaluator import ALL_STRATEGIES, build_strategies, run_benchmark
from benchmarks.loader import load_dataset
from benchmarks.reporter import write_reports
from benchmarks.strategies.base import make_live_executor, make_mock_executor
from benchmarks.strategies.full_pipeline import render_question_image


def parse_strategies(raw: str) -> list[str]:
    if raw.strip().lower() == "all":
        return list(ALL_STRATEGIES)
    parts = [p.strip().lower() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("No strategy specified.")
    invalid = [p for p in parts if p not in ALL_STRATEGIES]
    if invalid:
        raise ValueError(f"Invalid strategy: {', '.join(invalid)}. Choose from: all, {', '.join(ALL_STRATEGIES)}")
    return list(dict.fromkeys(parts))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="benchmarks.runner", description="Auto-Quiz Benchmark V2 runner")
    parser.add_argument("--dataset", default="benchmarks/datasets/v2", help="Path to versioned benchmark dataset directory")
    parser.add_argument("--strategy", default="all", help="all, single, majority, weighted, dynamic, full (comma-separated)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible ordering and bootstrap CI")
    parser.add_argument("--mock", action="store_true", help="Run with deterministic offline mock providers (no API calls)")
    parser.add_argument("--live", action="store_true", help="Explicitly enable live cloud/local API calls")
    parser.add_argument("--include-image", action="store_true", help="Also run the separate image-based benchmark")
    parser.add_argument("--out-dir", default="benchmarks/reports/latest", help="Output directory for JSON/CSV/MD reports")
    parser.add_argument("--pricing", default=None, help="Optional path to pricing JSON config")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint.jsonl in --out-dir")
    args = parser.parse_args(argv)

    if args.mock and args.live:
        print("Error: --mock and --live cannot be used together.", file=sys.stderr)
        return 2
    if not args.mock and not args.live:
        print("Error: specify either --mock (offline) or --live (real API calls).", file=sys.stderr)
        return 2

    try:
        selected = parse_strategies(args.strategy)
        dataset = load_dataset(args.dataset)
        pricing = load_pricing(args.pricing)
    except (ValueError, FileNotFoundError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2

    keys = {p: ("local" if p == "ollama" else os.environ.get(info["env"], "")) for p, info in PROVIDERS.items()}
    secrets = tuple(v for v in keys.values() if v and v != "local")

    if args.live and not any(keys[p] for p in ("groq", "gemini")):
        print("Error: live mode requires GROQ_API_KEY and/or GEMINI_API_KEY in the environment.", file=sys.stderr)
        return 2

    all_qs = dataset.questions + dataset.image_questions
    by_prompt = {q.question: q for q in all_qs}
    if args.mock:
        vision_qs = [q for q in dataset.questions if q.split in ("validation", "test")] + dataset.image_questions
        by_image = {to_data_url(render_question_image(q, dataset.path)): q for q in vision_qs}
        executor = make_mock_executor(seed=args.seed, questions_by_prompt=by_prompt, questions_by_image=by_image)
    else:
        executor = make_live_executor(keys)
    eff_keys = {p: "mock-key" for p in PROVIDERS} if args.mock else keys

    strategies = build_strategies(selected, eff_keys, pricing, dataset.path, seed=args.seed)
    out_dir = Path(args.out_dir)
    ckpt = out_dir / "checkpoint.jsonl"
    if not args.resume and ckpt.exists():
        ckpt.unlink()

    try:
        report = run_benchmark(
            dataset=dataset,
            strategies=strategies,
            executor=executor,
            pricing=pricing,
            seed=args.seed,
            mock=args.mock,
            include_image=args.include_image,
            checkpoint_path=ckpt,
            keys=eff_keys,
        )
        paths = write_reports(report, out_dir, secrets=secrets)
    except ValueError as e:
        print(redact(f"Error: {e}", secrets), file=sys.stderr)
        return 2
    except Exception as e:
        print(redact(f"Benchmark error: {e}", secrets), file=sys.stderr)
        return 1

    print(f"Benchmark V2 complete ({'mock' if args.mock else 'live'}): wrote reports to {out_dir}")
    for label, path in paths.items():
        print(f"  - {label}: {path}")
    return 130 if report["metadata"]["interrupted"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
