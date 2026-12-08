"""Orchestration overhead of the Solver with *simulated* providers (fixed sleep per call, no network).

It measures what Auto-Quiz itself adds (scheduling, voting, caches, cancellation), NOT real model speed or accuracy.

    python -m benchmarks.perf_profile [--runs 20] [--latency-ms 30]
"""

from __future__ import annotations

import argparse
import statistics
import threading
import time
import tracemalloc
from collections.abc import Callable

from PIL import Image

from autoquiz.core.config import MODES
from autoquiz.engine.pipeline import Solver

KEYS = {"groq": "k", "gemini": "k", "openrouter": "", "cohere": "", "ollama": ""}


def no_ollama(fresh: bool = False) -> None:
    return None


def make_solver(latency_s: float, failing: str | None = None, calls: list[str] | None = None) -> Solver:
    def llm(provider, key, model, messages, raw=False, min_timeout=0, **_):
        if calls is not None:
            calls.append(provider)
        time.sleep(latency_s)
        if provider == failing:
            raise RuntimeError("simulated outage")
        return f"{provider}/{model}", ("What is 2 + 2?\n1) 3\n2) 4\n3) 5\n4) 6" if raw else "2) 4"), latency_s

    solver = Solver(capture=lambda _r: Image.new("RGB", (1280, 720), "white"), llm=llm, list_local_models=lambda: [], has_ocr=False)
    solver.running.set()
    solver.ollama_target = no_ollama  # type: ignore[method-assign,assignment]
    solver.opts = {"keys": KEYS, "region": None, "model": "Auto (race all)", "mode": MODES[1], "sound": False}
    return solver


def p95(values: list[float]) -> float:
    return sorted(values)[max(0, round(0.95 * len(values)) - 1)]


def timed(runs: int, make: Callable[[], Solver], warm: bool = False, stop_after: float | None = None) -> dict[str, float]:
    times: list[float] = []
    hits = 0
    solver = make() if warm else None
    if solver is not None:
        solver.solve_once()  # fills the cache; not counted
    tracemalloc.start()
    for _ in range(runs):
        s = solver or make()
        if stop_after is not None:
            threading.Timer(stop_after, s.running.clear).start()
        t0 = time.perf_counter()
        s.solve_once()
        times.append(time.perf_counter() - t0)
        hits += any(k == "status" and "from cache" in str(v) for k, v in list(s.q.queue))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    total = sum(times)
    return {
        "mean_ms": statistics.mean(times) * 1e3,
        "median_ms": statistics.median(times) * 1e3,
        "p95_ms": p95(times) * 1e3,
        "throughput_per_s": runs / total,
        "cache_hit_rate": hits / runs,
        "peak_kib": peak / 1024,
    }


def adaptive_cost(runs: int) -> dict[str, float]:
    """Cost of the adaptive weights themselves: fit on `n` graded questions x 4 models, then one decision (3 repetitions each)."""
    import random

    from autoquiz.engine.adaptive import Observation, fit

    rng = random.Random(0)
    models = ["groq/a", "gemini/b", "openrouter/c", "cohere/d"]
    obs = []
    for i in range(181):  # the size of the V2 text dataset
        truth = rng.choice("ABCD")
        votes = {m: truth if rng.random() < 0.6 else rng.choice("ABCD") for m in models}
        obs.append(Observation(str(i), "train", ["math", "sql", "net", "prog", "gk"][i % 5], truth, votes))
    fit_s, decide_s = [], []
    for _ in range(runs):
        t0 = time.perf_counter()
        model = fit(obs)
        fit_s.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        model.decide("math", obs[0].votes)
        decide_s.append(time.perf_counter() - t0)
    return {"fit_ms": statistics.median(fit_s) * 1e3, "decide_ms": statistics.median(decide_s) * 1e3, "decide_p95_ms": p95(decide_s) * 1e3}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--latency-ms", type=float, default=30.0, help="simulated latency of every provider call")
    args = parser.parse_args(argv)
    lat = args.latency_ms / 1000
    scenarios = {
        "cold, all providers": lambda: timed(args.runs, lambda: make_solver(lat)),
        "warm exact cache": lambda: timed(args.runs, lambda: make_solver(lat), warm=True),
        "one provider down": lambda: timed(args.runs, lambda: make_solver(lat, failing="groq")),
        "stopped after 50 ms": lambda: timed(args.runs, lambda: make_solver(2.0), stop_after=0.05),
    }
    print(f"SIMULATED providers ({args.latency_ms:g} ms per call), {args.runs} runs each")
    print(f"{'scenario':<24}{'mean':>9}{'median':>9}{'p95':>9}{'solves/s':>10}{'hit rate':>10}{'peak KiB':>10}")
    for name, run in scenarios.items():
        m = run()
        print(
            f"{name:<24}{m['mean_ms']:>8.1f}ms{m['median_ms']:>7.1f}ms{m['p95_ms']:>7.1f}ms"
            f"{m['throughput_per_s']:>10.1f}{m['cache_hit_rate']:>10.0%}{m['peak_kib']:>10.0f}"
        )
    a = adaptive_cost(args.runs)
    print(
        f"adaptive weights (181 questions x 4 models): fit {a['fit_ms']:.2f} ms median, "
        f"decision {a['decide_ms']:.3f} ms median / {a['decide_p95_ms']:.3f} ms p95"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
