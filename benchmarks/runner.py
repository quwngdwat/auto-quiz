"""Benchmark V2 CLI entry point.

Examples:
    python -m benchmarks.runner --dataset benchmarks/datasets/v2 --strategy all --mock
    python -m benchmarks.runner --dataset benchmarks/datasets/v2 --strategy single,majority,weighted --seed 42 --mock
    python -m benchmarks.runner --dataset benchmarks/datasets/v2 --strategy weighted --live --plan-only      # show the plan, send nothing
    python -m benchmarks.runner --dataset benchmarks/datasets/v2 --strategy weighted --live                  # shows the plan, asks "yes"
    python -m benchmarks.runner ... --live --confirm-plan <plan id>                                          # no terminal: approve that exact plan

A live run never starts sending requests before the plan has been shown and confirmed. Exit codes: 0 done, 1 error, 2 invalid input, 3 not
confirmed (nothing was sent), 130 interrupted.
"""

import argparse
import os
import sys
import threading
import time
import uuid
from pathlib import Path

from autoquiz.core.config import PROVIDERS
from autoquiz.core.logger import redact
from benchmarks.cost_tracker import load_pricing
from benchmarks.evaluator import ADAPTIVE_STRATEGIES, ALL_STRATEGIES, build_strategies, run_benchmark
from benchmarks.ledger import LEDGER_NAME, AttemptLedger, ledgered
from benchmarks.live_plan import build_plan, confirmation, mock_executor_for, render_plan
from benchmarks.loader import load_dataset
from benchmarks.manifest import write_manifest
from benchmarks.reporter import write_reports
from benchmarks.request_budget import RequestBudget
from benchmarks.run_config import build_run_config, identity_inputs
from benchmarks.strategies.base import make_cached_executor, make_live_executor
from benchmarks.testlock import check_lock

RESEARCH = ("single", "majority", "weighted", "dynamic", *ADAPTIVE_STRATEGIES)


def parse_strategies(raw: str) -> list[str]:
    """`all` keeps the original five; `research` is the baselines plus the adaptive ablation family (text only)."""
    if raw.strip().lower() == "all":
        return list(ALL_STRATEGIES)
    if raw.strip().lower() == "research":
        return list(RESEARCH)
    parts = [p.strip().lower() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("No strategy specified.")
    valid = ALL_STRATEGIES + ADAPTIVE_STRATEGIES
    invalid = [p for p in parts if p not in valid]
    if invalid:
        raise ValueError(f"Invalid strategy: {', '.join(invalid)}. Choose from: all, research, {', '.join(valid)}")
    return list(dict.fromkeys(parts))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="benchmarks.runner", description="Auto-Quiz Benchmark V2 runner")
    parser.add_argument("--dataset", default="benchmarks/datasets/v2", help="Path to versioned benchmark dataset directory")
    parser.add_argument(
        "--strategy",
        default="all",
        help="all, research, or a comma-separated list of: single, majority, weighted, dynamic, full, "
        "adaptive_base, domain, confidence, complementarity, adaptive",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible ordering and bootstrap CI")
    parser.add_argument("--mock", action="store_true", help="Run with deterministic offline mock providers (no API calls)")
    parser.add_argument("--live", action="store_true", help="Enable live cloud/local API calls (the plan is shown and must be confirmed first)")
    parser.add_argument("--plan-only", action="store_true", help="With --live: print the plan and exit without sending anything")
    parser.add_argument("--confirm-plan", default="", metavar="PLAN_ID", help="With --live: approve exactly the plan with this id (no terminal)")
    parser.add_argument("--include-image", action="store_true", help="Also run the separate image-based benchmark")
    parser.add_argument("--out-dir", default="benchmarks/reports/latest", help="Output directory for JSON/CSV/MD reports")
    parser.add_argument("--pricing", default=None, help="Optional path to pricing JSON config")
    parser.add_argument(
        "--domain-source",
        choices=("classifier", "metadata"),
        default="classifier",
        help="Domain for adaptive strategies: the keyword classifier (deployable) or the dataset category (oracle)",
    )
    parser.add_argument(
        "--share-responses",
        action="store_true",
        help="Reuse one answer per model and prompt across strategies (paired comparison; always on for 'research')",
    )
    parser.add_argument(
        "--max-http-requests",
        type=int,
        default=None,
        metavar="N",
        help="With --live: hard cap on HTTP requests for this invocation (every retry counts), enforced before each request. "
        "Required when the plan's maximum cannot be proven (e.g. the `full` strategy)",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint.jsonl in --out-dir")
    parser.add_argument(
        "--allow-unknown-identity",
        action="store_true",
        help="With --resume: continue even when the account behind a provider key cannot be identified (set AUTOQUIZ_ACCOUNT_<PROVIDER> or "
        "AUTOQUIZ_IDENTITY_HMAC_KEY instead to make it provable). Without this flag such a resume is refused",
    )
    parser.add_argument("--experiment-id", default="", help="Label for this run (default: generated). Appears in every evidence row")
    args = parser.parse_args(argv)

    if args.mock and args.live:
        print("Error: --mock and --live cannot be used together.", file=sys.stderr)
        return 2
    if not args.mock and not args.live:
        print("Error: specify either --mock (offline) or --live (real API calls).", file=sys.stderr)
        return 2
    if args.max_http_requests is not None and (not args.live or args.max_http_requests < 1):
        print("Error: --max-http-requests N (N >= 1) belongs to --live runs.", file=sys.stderr)
        return 2
    if (args.plan_only or args.confirm_plan) and not args.live:
        print("Error: --plan-only and --confirm-plan belong to --live runs.", file=sys.stderr)
        return 2

    try:
        selected = parse_strategies(args.strategy)
        dataset = load_dataset(args.dataset)
        pricing = load_pricing(args.pricing)
    except (ValueError, FileNotFoundError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    lock_problems = check_lock(Path(args.dataset), dataset)  # no bypass flag: change the test set by making a new dataset version
    if lock_problems:
        for item in lock_problems:
            print(f"Error: test set lock: {item}", file=sys.stderr)
        return 2

    keys = {p: ("local" if p == "ollama" else os.environ.get(info["env"], "")) for p, info in PROVIDERS.items()}
    try:
        account_labels, identity_hmac_key = identity_inputs(os.environ)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    secrets = tuple(v for v in (*keys.values(), identity_hmac_key) if v and v != "local")

    if args.live and not args.plan_only and not any(keys[p] for p in ("groq", "gemini")):
        print("Error: live mode requires GROQ_API_KEY and/or GEMINI_API_KEY in the environment.", file=sys.stderr)
        return 2

    out_dir = Path(args.out_dir)
    plan = None
    confirmed_by = ""
    if args.live:  # before the ledger or any provider object exists: showing the plan has no side effects and sends nothing
        try:
            plan = build_plan(
                dataset,
                selected,
                keys,
                pricing,
                seed=args.seed,
                domain_source=args.domain_source,
                include_image=bool(args.include_image),
                share_responses=bool(args.share_responses or args.strategy.strip().lower() == "research"),
                resume=bool(args.resume),
                out_dir=out_dir,
                max_http_requests_cap=args.max_http_requests,
            )
        except Exception as e:
            print(redact(f"Error: could not build the live plan, so nothing was sent: {e}", secrets), file=sys.stderr)
            return 2
        print(render_plan(plan))
        if args.plan_only:
            print("Plan only: no request was sent.")
            return 0
        if not plan["live_allowed"]:
            print(f"Error: {plan['live_blocked_reason']} No request was sent.", file=sys.stderr)
            return 2
        confirmed_by, why = confirmation(plan, args.confirm_plan)
        if not confirmed_by:
            print(f"{why} No request was sent.", file=sys.stderr)
            return 3

    ledger_path = out_dir / LEDGER_NAME
    experiment_id = args.experiment_id
    if args.resume and ledger_path.is_file():  # one run, one id: a resume continues the experiment its ledger belongs to
        earlier = AttemptLedger(ledger_path, resume=True).experiment_id
        if experiment_id and earlier and experiment_id != earlier:
            print(f"Error: --resume continues experiment {earlier!r}, not {experiment_id!r}.", file=sys.stderr)
            return 2
        experiment_id = experiment_id or earlier
    experiment_id = experiment_id or f"exp-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex[:8]}"
    ledger = AttemptLedger(ledger_path, experiment_id, resume=args.resume, secrets=secrets)
    cancel = threading.Event()

    if args.mock:
        executor = mock_executor_for(dataset, args.seed)
    else:
        budget = RequestBudget(args.max_http_requests)
        executor = ledgered(
            make_live_executor(keys, cancelled=cancel.is_set, before_send=budget.acquire), ledger
        )  # below the cache: only real requests are recorded
    if args.share_responses or args.strategy.strip().lower() == "research":
        executor = make_cached_executor(executor)
    eff_keys = {p: "mock-key" for p in PROVIDERS} if args.mock else keys

    strategies = build_strategies(selected, eff_keys, pricing, dataset.path, seed=args.seed, domain_source=args.domain_source)
    shared = bool(args.share_responses or args.strategy.strip().lower() == "research")
    try:
        run_config = build_run_config(
            dataset,
            strategies,
            mock=args.mock,
            seed=args.seed,
            include_image=bool(args.include_image),
            pricing=pricing,
            keys=eff_keys,
            domain_source=args.domain_source,
            share_responses=shared,
            account_labels=account_labels,
            identity_hmac_key=identity_hmac_key,
        )
    except ValueError as e:
        print(redact(f"Error: {e}", secrets), file=sys.stderr)
        return 2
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
            run_config=run_config,
            identity_policy="warn" if args.allow_unknown_identity else "strict",
            experiment_id=experiment_id,
            ledger=ledger,
            cancel=cancel,
        )
        paths = write_reports(report, out_dir, secrets=secrets, ledger_entries=ledger.entries)
        paths["manifest_json"] = write_manifest(
            Path(out_dir),
            {
                "strategies": report["metadata"]["strategies_requested"],
                "seed": args.seed,
                "domain_source": args.domain_source,
                "config_fingerprint": report["metadata"]["config_fingerprint"],
                "config_snapshot": report["metadata"]["config"],
                "shared_responses": bool(args.share_responses or args.strategy.strip().lower() == "research"),
                "include_image": bool(args.include_image),
                "execution_mode": "mock" if args.mock else "live",
                "pricing_version": report["metadata"]["pricing_version"],
                **({"live_plan": plan, "live_confirmation": confirmed_by} if plan else {}),
            },
            Path(args.dataset),
            Path(__file__).resolve().parent.parent,
            secrets,
        )
    except ValueError as e:
        print(redact(f"Error: {e}", secrets), file=sys.stderr)
        return 2
    except Exception as e:
        print(redact(f"Benchmark error: {e}", secrets), file=sys.stderr)
        return 1

    if ledger.write_error:
        print(f"Warning: the attempt ledger file could not be fully written ({ledger.write_error}); the CSV has every call.", file=sys.stderr)
        return 1
    print(f"Benchmark V2 complete ({'mock' if args.mock else 'live'}): wrote reports to {out_dir}")
    for label, path in paths.items():
        print(f"  - {label}: {path}")
    return 130 if report["metadata"]["interrupted"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
