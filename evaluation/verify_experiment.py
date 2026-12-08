"""python -m evaluation.verify_experiment --experiment artifacts/live_experiment_001 [--dataset benchmarks/datasets/v2] [--out DIR]

Exit code: 0 passed (warnings allowed unless --strict), 1 verification failed, 2 could not run."""

import argparse
import json
import sys
from pathlib import Path

from evaluation.evaluator import LIMITS, MOCK_NOTICE, Verification, Verifier


def render_markdown(v: Verification) -> str:
    lines = ["# Experiment verification", ""]
    if v.execution_mode == "mock":
        lines += [f"**{MOCK_NOTICE}**", ""]
    lines += [
        f"- Verdict: **{v.verdict}**",
        f"- Experiment: `{v.experiment_id}` (`{v.experiment}`)",
        f"- Mode: {v.execution_mode}",
        "",
        "| Status | Check | Detail |",
        "|---|---|---|",
    ]
    lines += [f"| {c.status} | {c.name} | {c.detail.replace('|', '/')} |" for c in v.checks]
    lines += ["", "## What this does not show", ""] + [f"- {t}" for t in LIMITS]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Recompute an experiment's metrics from its raw artifacts and verify its integrity")
    p.add_argument("--experiment", required=True, type=Path)
    p.add_argument("--dataset", type=Path, default=None, help="Dataset directory (default: the path in the manifest)")
    p.add_argument("--out", type=Path, default=None, help="Write verification_report.json and .md here")
    p.add_argument("--strict", action="store_true", help="Treat warnings as failures")
    args = p.parse_args(argv)
    if not args.experiment.is_dir():
        print(f"Error: {args.experiment} is not a directory", file=sys.stderr)
        return 2
    result = Verifier(args.experiment, args.dataset).run()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "verification_report.json").write_text(json.dumps(result.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (args.out / "verification_report.md").write_text(render_markdown(result), encoding="utf-8")
    counts = {s: sum(c.status == s for c in result.checks) for s in ("PASS", "FAIL", "WARN", "INFO")}
    if result.execution_mode == "mock":
        print(MOCK_NOTICE)
    for c in result.checks:
        if c.status in ("FAIL", "WARN") or (c.status == "INFO" and c.name == "label verification"):
            print(f"[{c.status}] {c.name}: {c.detail}")
    print(f"Verification {result.verdict}: {counts['PASS']} passed, {counts['FAIL']} failed, {counts['WARN']} warnings")
    return 1 if result.verdict == "FAILED" or (args.strict and counts["WARN"]) else 0


if __name__ == "__main__":
    sys.exit(main())
