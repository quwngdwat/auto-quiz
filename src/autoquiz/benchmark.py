"""Benchmark runner.

  python -m autoquiz.benchmark collect --out benchmarks/results/responses.jsonl   (needs API keys)
  python -m autoquiz.benchmark report benchmarks/results/responses.jsonl
"""
import argparse
import json
import os
import sys
import time
from collections.abc import Callable

from autoquiz.core.config import ALL_TARGETS, PROVIDERS
from autoquiz.core.exceptions import RateLimited
from autoquiz.core.logger import redact
from autoquiz.engine.evaluation import Item, Response, compare, to_markdown
from autoquiz.engine.normalization import vote_key
from autoquiz.engine.prompts import TEXT_PROMPT_HEAD
from autoquiz.providers.registry import call_llm

DEFAULT_DATASET = "benchmarks/dataset.jsonl"


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def prompt_for(q: dict) -> str:
    choices = "\n".join(f"{i}) {text}" for i, text in enumerate(q["options"], 1))
    return f"{TEXT_PROMPT_HEAD}\n\n{q['question']}\n{choices}"


def collect(dataset: list[dict], targets: list[tuple[str, str]], keys: dict[str, str], out: str,
            llm: Callable = call_llm, pause: float = 2.0) -> int:
    """Appends one row per (model, question) and skips pairs already recorded, so a run can resume."""
    done = {(r["model"], r["id"]) for r in read_jsonl(out) if not r.get("error")} if os.path.exists(out) else set()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    written = 0
    with open(out, "a", encoding="utf-8") as f:
        for provider, model in targets:
            name = f"{provider}/{model}"
            for q in dataset:
                if (name, q["id"]) in done:
                    continue
                choice, seconds, error = None, 0.0, ""
                try:
                    _n, answer, seconds = llm(provider, keys[provider], model,
                                              [{"role": "user", "content": prompt_for(q)}])
                    key = vote_key(answer, dict(enumerate(q["options"], 1)))
                    choice = int(key) if key in ("1", "2", "3", "4") else None
                except RateLimited as e:
                    # not the model's mistake: leave it unrecorded and stop this model; run again later
                    print(redact(str(e), keys.values()), file=sys.stderr)
                    break
                except Exception as e:
                    error = redact(str(e), keys.values())[:200]
                row = {"model": name, "id": q["id"], "choice": choice, "latency": round(seconds, 3), "error": error}
                f.write(json.dumps(row) + "\n")
                f.flush()
                written += 1
                time.sleep(pause)
    return written


def report(dataset: list[dict], rows: list[dict], prices: dict[str, float] | None = None,
           target: float = 0.9) -> str:
    prices = prices or {}
    items = [Item(q["id"], q["split"], q["answer"]) for q in dataset]
    responses: dict[str, dict[str, Response]] = {}
    for r in rows:
        if r.get("error"):
            continue
        responses.setdefault(r["model"], {})[r["id"]] = Response(r["choice"], r["latency"], prices.get(r["model"], 0.0))
    ids = {i.qid for i in items}
    incomplete = {m: len(ids - set(v)) for m, v in responses.items() if ids - set(v)}
    if not responses or incomplete:
        raise ValueError(f"incomplete run, missing answers per model: {incomplete or 'everything'}")
    return to_markdown(compare(items, responses, target))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="autoquiz.benchmark", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--dataset", default=DEFAULT_DATASET)
    c.add_argument("--out", required=True)
    c.add_argument("--models", nargs="*", help="provider/model; default: every cloud model with a key")
    c.add_argument("--pause", type=float, default=2.0)
    r = sub.add_parser("report")
    r.add_argument("responses")
    r.add_argument("--dataset", default=DEFAULT_DATASET)
    r.add_argument("--prices", help="JSON file {model: price per request}")
    r.add_argument("--target", type=float, default=0.9)
    a = parser.parse_args(argv)

    dataset = read_jsonl(a.dataset)
    if a.command == "collect":
        keys = {p: ("local" if p == "ollama" else os.environ.get(i["env"], "")) for p, i in PROVIDERS.items()}
        if a.models:
            targets = [(m.split("/", 1)[0], m.split("/", 1)[1]) for m in a.models]
        else:
            targets = [(p, m) for p, m, _k in ALL_TARGETS]
        targets = [(p, m) for p, m in targets if keys.get(p)]
        if not targets:
            print("No API key found in the environment.", file=sys.stderr)
            return 2
        print(f"wrote {collect(dataset, targets, keys, a.out, pause=a.pause)} rows to {a.out}")
        return 0
    prices = None
    if a.prices:
        with open(a.prices, encoding="utf-8") as f:
            prices = json.load(f)
    try:
        print(report(dataset, read_jsonl(a.responses), prices, a.target))
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
