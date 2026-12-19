"""Opt-in live latency benchmark for Auto-Quiz (LAT-0).

Runs repeated solves over `benchmarks/images/*.png` (and optionally `benchmarks/datasets/v2/images/*.png`)
across paths (`cache`, `fast`, `vision`, `accurate`) and compares cold vs warm connection TTFB.

Nothing is sent over the network unless `--live` is passed AND the plan is explicitly confirmed by typing
"yes" (or passing `--confirm-plan <plan_id>`).

Examples:
    python -m benchmarks.latency_live --mock --runs 2
    python -m benchmarks.latency_live --live --plan-only
    python -m benchmarks.latency_live --live --runs 3 --include-v2
    python -m benchmarks.latency_live --live --runs 3 --confirm-plan <plan_id>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import requests
from PIL import Image

from autoquiz.core.config import MODES, PROVIDERS
from autoquiz.engine.pipeline import Solver
from autoquiz.providers import registry
from autoquiz.storage.cache import PerceptualCache, TTLCache
from autoquiz.storage.history_store import HistoryStore
from autoquiz.storage.metrics import Metrics
from benchmarks.latency_tracker import percentile
from benchmarks.live_plan import CONFIRM_ANSWER, is_interactive

DEFAULT_IMAGES_DIR = Path("benchmarks/images")
V2_IMAGES_DIR = Path("benchmarks/datasets/v2/images")
DEFAULT_OUT_DIR = Path("benchmarks/reports/latency")
PATHS = ("cache", "fast", "vision", "accurate")


def collect_images(images_dir: Path, include_v2: bool, max_images: int = 0) -> list[Path]:
    files = sorted(images_dir.glob("*.png")) if images_dir.is_dir() else []
    if include_v2 and V2_IMAGES_DIR.is_dir():
        files.extend(sorted(V2_IMAGES_DIR.glob("*.png")))
    if max_images > 0:
        files = files[:max_images]
    return files


def detect_keys() -> dict[str, str]:
    keys: dict[str, str] = {}
    for pid, meta in PROVIDERS.items():
        env_name = meta.get("env", "")
        keys[pid] = os.environ.get(env_name, "") if env_name else ""
    return keys


def build_latency_plan(
    images: list[Path],
    runs: int,
    paths: list[str],
    keys: dict[str, str],
    out_dir: Path,
) -> dict[str, Any]:
    active_providers = [p for p, k in sorted(keys.items()) if k]
    missing_providers = [p for p, k in sorted(keys.items()) if not k and p != "ollama"]
    # Rough upper-bound estimate of logical model calls per image per run (no retries).
    calls_per_path = {"cache": 0, "fast": 2, "vision": 3, "accurate": 6}
    per_run = sum(calls_per_path.get(p, 0) for p in paths)
    est_requests = len(images) * runs * per_run
    body: dict[str, Any] = {
        "images": len(images),
        "image_names": [str(p) for p in images[:10]],
        "runs": runs,
        "paths": paths,
        "active_providers": active_providers,
        "missing_providers": missing_providers,
        "estimated_logical_calls": est_requests,
        "out_dir": str(out_dir),
    }
    plan_id = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:12]
    body["plan_id"] = plan_id
    return body


def render_latency_plan(plan: dict[str, Any]) -> str:
    lines = [
        "=== LIVE LATENCY PLAN (nothing has been sent yet) ===",
        f"Images:           {plan['images']}",
        f"Runs per image:   {plan['runs']}",
        f"Paths:            {', '.join(plan['paths'])}",
        f"Active providers: {', '.join(plan['active_providers']) or 'none'}",
        f"Missing keys:     {', '.join(plan['missing_providers']) or 'none'}",
        f"Est. calls:       ~{plan['estimated_logical_calls']} (logical model calls, before retries)",
        f"Output dir:       {plan['out_dir']}",
        f"Plan id:          {plan['plan_id']}",
    ]
    return "\n".join(lines)


def confirm_latency_plan(
    plan: dict[str, Any],
    confirm_plan: str,
    ask: Callable[[str], str] | None = None,
    interactive: Callable[[], bool] | None = None,
) -> tuple[bool, str]:
    if confirm_plan:
        if confirm_plan.strip() == plan["plan_id"]:
            return True, ""
        return False, f"--confirm-plan {confirm_plan!r} does not match plan id {plan['plan_id']}."
    if (interactive or is_interactive)():
        ans = (ask or input)(f'Type "{CONFIRM_ANSWER}" to send these live latency probes (may use quota / be billed): ')
        return (True, "") if ans.strip() == CONFIRM_ANSWER else (False, "Not confirmed.")
    return False, f"Not confirmed: no interactive terminal. Review the plan, then re-run with --confirm-plan {plan['plan_id']}."


def summarize_ms(values: list[float]) -> dict[str, float]:
    if not values:
        return {"count": 0, "p50_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "p50_ms": round(percentile(ordered, 50.0), 1),
        "p95_ms": round(percentile(ordered, 95.0), 1),
        "mean_ms": round(statistics.mean(ordered), 1),
        "min_ms": round(ordered[0], 1),
        "max_ms": round(ordered[-1], 1),
    }


def _mock_llm(
    provider: str,
    key: str,
    model: str,
    messages: Any,
    raw: bool = False,
    json_reply: bool = False,
    on_delta: Any = None,
    **_kw: Any,
) -> tuple[str, str, float]:
    delay = 0.02 if "20b" in model else 0.04
    time.sleep(delay)
    if json_reply:
        text = '{"answer": "A", "explanation": "mock"}'
        if on_delta:
            on_delta('{"answer": "A"')
            on_delta(text)
    elif raw:
        text = "What is 2+2?\nA) 4\nB) 5\nC) 6\nD) 7"
    else:
        text = "A) 4"
    return f"{provider}/{model}", text, delay


def probe_connections(keys: dict[str, str], runs: int) -> dict[str, dict[str, Any]]:
    """Measure HEAD request TTFB on a fresh Session (cold TLS) vs reused Session (warm keep-alive)."""
    out: dict[str, dict[str, Any]] = {}
    for pid, key in sorted(keys.items()):
        if not key or pid == "ollama":
            continue
        provider = registry.get(pid)
        endpoint_fn = getattr(provider, "endpoint", None)
        endpoint: str = endpoint_fn() if callable(endpoint_fn) else PROVIDERS[pid]["url"]
        headers_fn = getattr(provider, "headers", None)
        headers: dict[str, str] = headers_fn(key) if callable(headers_fn) else {}
        cold_ms: list[float] = []
        warm_ms: list[float] = []
        for _ in range(max(1, runs)):
            s = requests.Session()
            t0 = time.perf_counter()
            try:
                s.head(endpoint, headers=headers, timeout=5)
                cold_ms.append((time.perf_counter() - t0) * 1000.0)
            except requests.exceptions.RequestException:
                pass
            finally:
                s.close()
        with requests.Session() as warm:
            # Prime connection first
            try:
                warm.head(endpoint, headers=headers, timeout=5)
            except requests.exceptions.RequestException:
                continue
            for _ in range(max(1, runs)):
                t0 = time.perf_counter()
                try:
                    warm.head(endpoint, headers=headers, timeout=5)
                    warm_ms.append((time.perf_counter() - t0) * 1000.0)
                except requests.exceptions.RequestException:
                    pass
        out[pid] = {"cold_ms": summarize_ms(cold_ms), "warm_ms": summarize_ms(warm_ms)}
    return out


def _make_solver(
    img: Image.Image,
    keys: dict[str, str],
    mode: str,
    hybrid: bool,
    mock: bool,
    cache: TTLCache,
    phash_cache: PerceptualCache,
    scratch: Path,
) -> Solver:
    solver = Solver(
        capture=lambda _r: img,
        history=HistoryStore(path=str(scratch / "history.jsonl"), enabled=False),
        metrics=Metrics(path=str(scratch / "metrics.json")),
        cache=cache,
        phash_cache=phash_cache,
        llm=_mock_llm if mock else registry.call_llm,
        list_local_models=lambda: [],
        has_ocr=not mock,
        hybrid=hybrid,
    )
    solver.opts = {"keys": keys, "region": None, "model": "Auto (race all)", "mode": mode, "sound": False}
    solver.running.set()
    return solver


def run_probes(images: list[Path], runs: int, paths: list[str], keys: dict[str, str], mock: bool) -> dict[str, Any]:
    results: dict[str, dict[str, list[float]]] = {p: {"ttfa_ms": [], "ttf_ms": []} for p in paths}
    with tempfile.TemporaryDirectory(prefix="autoquiz_lat_") as td:
        scratch = Path(td)
        for img_path in images:
            with Image.open(img_path) as im:
                img = im.convert("RGB")
            for _ in range(runs):
                cache = TTLCache()
                phash_cache = PerceptualCache()
                if "cache" in paths:
                    warm_solver = _make_solver(img, keys, MODES[1], hybrid=False, mock=mock, cache=cache, phash_cache=phash_cache, scratch=scratch)
                    warm_solver.solve_once()  # populate cache once (not counted)
                    warm_solver.close()
                    s = _make_solver(img, keys, MODES[1], hybrid=False, mock=mock, cache=cache, phash_cache=phash_cache, scratch=scratch)
                    s.solve_once()
                    if s._timeline and (v := s._timeline.ttfa_ms()) is not None:
                        results["cache"]["ttfa_ms"].append(v)
                    if s._timeline and (v := s._timeline.ttf_ms()) is not None:
                        results["cache"]["ttf_ms"].append(v)
                    s.close()
                if "fast" in paths:
                    s = _make_solver(img, keys, MODES[0], hybrid=True, mock=mock, cache=TTLCache(), phash_cache=PerceptualCache(), scratch=scratch)
                    s.solve_once()
                    if s._timeline and (v := s._timeline.ttfa_ms()) is not None:
                        results["fast"]["ttfa_ms"].append(v)
                    if s._timeline and (v := s._timeline.ttf_ms()) is not None:
                        results["fast"]["ttf_ms"].append(v)
                    s.close()
                if "vision" in paths:
                    s = _make_solver(img, keys, MODES[0], hybrid=False, mock=mock, cache=TTLCache(), phash_cache=PerceptualCache(), scratch=scratch)
                    s.solve_once()
                    if s._timeline and (v := s._timeline.ttfa_ms()) is not None:
                        results["vision"]["ttfa_ms"].append(v)
                    if s._timeline and (v := s._timeline.ttf_ms()) is not None:
                        results["vision"]["ttf_ms"].append(v)
                    s.close()
                if "accurate" in paths:
                    s = _make_solver(img, keys, MODES[1], hybrid=False, mock=mock, cache=TTLCache(), phash_cache=PerceptualCache(), scratch=scratch)
                    s.solve_once()
                    if s._timeline and (v := s._timeline.ttfa_ms()) is not None:
                        results["accurate"]["ttfa_ms"].append(v)
                    if s._timeline and (v := s._timeline.ttf_ms()) is not None:
                        results["accurate"]["ttf_ms"].append(v)
                    s.close()

    summary = {p: {"ttfa_ms": summarize_ms(d["ttfa_ms"]), "ttf_ms": summarize_ms(d["ttf_ms"])} for p, d in results.items()}
    connections = {} if mock else probe_connections(keys, min(runs, 3))
    return {
        "source": "mock" if mock else "live",
        "label": "[mô phỏng]" if mock else "[đo thật]",
        "images": len(images),
        "runs": runs,
        "paths": summary,
        "connections": connections,
    }


def render_report_md(report: dict[str, Any]) -> str:
    label = report["label"]
    lines = [
        f"# Latency Probe Report {label}",
        "",
        f"- Source: `{report['source']}` {label}",
        f"- Images: {report['images']}, runs per image: {report['runs']}",
        "",
        "| Path | Samples | TTFA p50 (ms) | TTFA p95 (ms) | TTF p50 (ms) | TTF p95 (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for path, stats in report["paths"].items():
        ttfa, ttf = stats["ttfa_ms"], stats["ttf_ms"]
        lines.append(f"| `{path}` | {ttfa['count']} | {ttfa['p50_ms']} | {ttfa['p95_ms']} | {ttf['p50_ms']} | {ttf['p95_ms']} |")
    if report["connections"]:
        lines += [
            "",
            "## Cold vs Warm Connection (HEAD TTFB)",
            "",
            "| Provider | Cold p50 (ms) | Cold p95 (ms) | Warm p50 (ms) | Warm p95 (ms) |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for pid, c in report["connections"].items():
            cold, warm = c["cold_ms"], c["warm_ms"]
            lines.append(f"| `{pid}` | {cold['p50_ms']} | {cold['p95_ms']} | {warm['p50_ms']} | {warm['p95_ms']} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="benchmarks.latency_live", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", type=Path, default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--include-v2", action="store_true", help="Also include benchmarks/datasets/v2/images/*.png")
    parser.add_argument("--max-images", type=int, default=0, help="Limit image count (0 = all)")
    parser.add_argument("--runs", type=int, default=2, help="Iterations per image")
    parser.add_argument("--paths", default=",".join(PATHS), help="Comma-separated subset of: cache,fast,vision,accurate")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--mock", action="store_true", help="Offline simulation only (no network requests)")
    parser.add_argument("--live", action="store_true", help="Enable live requests (plan is shown and must be confirmed)")
    parser.add_argument("--plan-only", action="store_true", help="With --live: print plan and exit without sending anything")
    parser.add_argument("--confirm-plan", default="", metavar="PLAN_ID", help="Approve exactly the plan with this id")
    args = parser.parse_args(argv)

    if args.mock and args.live:
        print("Error: --mock and --live cannot be used together.", file=sys.stderr)
        return 2
    if not args.mock and not args.live:
        print("Error: specify either --mock (offline) or --live (real API calls).", file=sys.stderr)
        return 2
    if args.runs < 1:
        print("Error: --runs must be >= 1.", file=sys.stderr)
        return 2

    paths = [p.strip().lower() for p in args.paths.split(",") if p.strip()]
    invalid = [p for p in paths if p not in PATHS]
    if invalid or not paths:
        print(f"Error: invalid --paths {args.paths!r}. Choose from: {', '.join(PATHS)}.", file=sys.stderr)
        return 2

    images = collect_images(args.images, args.include_v2, args.max_images)
    if not images:
        print(f"Error: no PNG images found in {args.images}.", file=sys.stderr)
        return 2

    keys = {"groq": "mock", "gemini": "mock", "openrouter": "", "cohere": "", "ollama": ""} if args.mock else detect_keys()
    if args.live:
        plan = build_latency_plan(images, args.runs, paths, keys, args.out_dir)
        print(render_latency_plan(plan))
        if args.plan_only:
            return 0
        if not plan["active_providers"]:
            print("No API keys found in environment (GROQ_API_KEY / GEMINI_API_KEY / OPENROUTER_API_KEY / COHERE_API_KEY).", file=sys.stderr)
            return 3
        ok, msg = confirm_latency_plan(plan, args.confirm_plan)
        if not ok:
            print(msg, file=sys.stderr)
            return 3

    report = run_probes(images, args.runs, paths, keys, mock=args.mock)
    md = render_report_md(report)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "latency_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (args.out_dir / "latency_report.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
