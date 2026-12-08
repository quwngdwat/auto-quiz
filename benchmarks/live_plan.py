"""What a live run is going to do, shown and confirmed before any request is sent.

The call counts come from an offline dry run of the same strategies on the same dataset with the deterministic mock providers, so they follow
the real code paths. They are an estimate: the answer cache can save calls and every retry sends another HTTP request. The plan therefore
also states a MAXIMUM number of HTTP requests, derived in `http_bound` from the retry layers the code really has (provider retries, the
parameter fallback, the RateLimited repeat, cache hits that may be misses). When that bound cannot be proven (the production Solver behind
`full`, a provider with an unknown retry path) the plan says UNKNOWN and the live run is refused unless `--max-http-requests N` is given: that
cap is enforced before every request.

Cost is only estimated for models that have a price in pricing.json, and only for the input side (prompt characters / 4, images not
counted). A price of null stays "unknown"; it is never shown as 0.

A plan has an id (a hash of everything in it). `--confirm-plan <id>` approves exactly that plan, so changing the dataset, the strategies, the
seed or the models invalidates an earlier approval. Nothing here sends a request."""

import hashlib
import json
import sys
import threading
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from autoquiz.capture.image_processor import to_data_url
from autoquiz.providers import registry
from benchmarks.evaluator import build_strategies, run_benchmark
from benchmarks.http_bound import EXECUTOR_CALLS_PER_LOGICAL_CALL, max_http_requests, provider_policy
from benchmarks.loader import LoadedDataset
from benchmarks.strategies.base import ProviderExecutor, make_cached_executor, make_mock_executor
from benchmarks.strategies.full_pipeline import render_question_image
from benchmarks.testlock import fingerprint_test_set

PLAN_VERSION = 2
CONFIRM_ANSWER = "yes"


def mock_executor_for(dataset: LoadedDataset, seed: int, with_images: bool = True) -> ProviderExecutor:
    """The offline executor the runner uses for --mock. The dry run skips the image lookup: it only counts calls, not answers."""
    by_prompt = {q.question: q for q in dataset.questions + dataset.image_questions}
    vision = [q for q in dataset.questions if q.split in ("validation", "test")] + dataset.image_questions if with_images else []
    by_image = {to_data_url(render_question_image(q, dataset.path)): q for q in vision}
    return make_mock_executor(seed=seed, questions_by_prompt=by_prompt, questions_by_image=by_image)


def _text_of(messages: list[dict[str, Any]]) -> tuple[int, int]:
    content = messages[0]["content"]
    if isinstance(content, str):
        return len(content), 0
    parts = [x for x in content if isinstance(x, dict)]
    return sum(len(x.get("text", "")) for x in parts), sum(1 for x in parts if x.get("type") == "image_url")


def dry_run_calls(
    dataset: LoadedDataset,
    selected: list[str],
    keys_present: dict[str, bool],
    pricing: dict[str, Any],
    seed: int,
    domain_source: str,
    include_image: bool,
    share_responses: bool,
) -> dict[str, dict[str, int]]:
    """-> {"provider/model": {"calls", "cache_hits", "prompt_chars", "images"}}. `calls` are counted below the cache exactly where the live
    ledger records (real requests); `cache_hits` are the calls the shared-response cache answered, which send nothing."""
    counts: dict[str, Counter[str]] = {}
    above: Counter[str] = Counter()
    lock = threading.Lock()
    mock = mock_executor_for(dataset, seed, with_images=False)

    def counting(provider: str, model: str, messages: list[dict[str, Any]], raw: bool, min_timeout: float) -> Any:
        chars, images = _text_of(messages)
        with lock:
            c = counts.setdefault(f"{provider}/{model}", Counter())
            c["calls"] += 1
            c["prompt_chars"] += chars
            c["images"] += images
        return mock(provider, model, messages, raw, min_timeout)

    inner: ProviderExecutor = make_cached_executor(counting) if share_responses else counting

    def executor(provider: str, model: str, messages: list[dict[str, Any]], raw: bool, min_timeout: float) -> Any:
        with lock:
            above[f"{provider}/{model}"] += 1
        return inner(provider, model, messages, raw, min_timeout)

    keys = {p: ("mock-key" if present else "") for p, present in keys_present.items()}
    strategies = build_strategies(selected, keys, pricing, dataset.path, seed=seed, domain_source=domain_source)
    run_benchmark(
        dataset=dataset, strategies=strategies, executor=executor, pricing=pricing, seed=seed, mock=True, include_image=include_image, keys=keys
    )
    return {m: {**c, "cache_hits": above[m] - c["calls"]} for m, c in sorted(counts.items())}


def _retries(provider: str) -> int | None:
    try:
        return getattr(registry.get(provider), "max_retries", None)
    except KeyError:
        return None


def build_plan(
    dataset: LoadedDataset,
    selected: list[str],
    keys: dict[str, str],
    pricing: dict[str, Any],
    *,
    seed: int,
    domain_source: str,
    include_image: bool,
    share_responses: bool,
    resume: bool,
    out_dir: Path,
    max_http_requests_cap: int | None = None,
) -> dict[str, Any]:
    present = {p: bool(k) for p, k in keys.items()}
    calls = dry_run_calls(dataset, selected, present, pricing, seed, domain_source, include_image, share_responses)
    rates = pricing.get("models") or {}
    models: list[dict[str, Any]] = []
    for name, c in calls.items():
        provider = name.split("/", 1)[0]
        retries = _retries(provider)
        policy, _why = provider_policy(provider)
        key = "local" if provider == "ollama" else ("set" if present.get(provider) else "missing")
        rate: dict[str, Any] = rates[name] if isinstance(rates.get(name), dict) else {}
        models.append(
            {
                "model": name,
                "provider": provider,
                "calls": c["calls"],
                "cache_hits": c["cache_hits"],
                "images": c["images"],
                "prompt_chars": c["prompt_chars"],
                "key": key,
                "max_retries": retries,
                "parameter_fallback_possible": policy.parameter_fallback if policy else None,
                "input_per_1m": rate.get("input_per_1m"),
                "output_per_1m": rate.get("output_per_1m"),
            }
        )
    sent = [m for m in models if m["key"] != "missing"]
    bound, unbounded = max_http_requests(sent, selected)
    over_cap = max_http_requests_cap is not None and bound is not None and bound > max_http_requests_cap
    if bound is None and max_http_requests_cap is None:
        blocked = (
            "the maximum number of HTTP requests cannot be proven (" + "; ".join(unbounded) + "). Pass --max-http-requests N to run with a hard cap."
        )
    elif over_cap:
        blocked = f"the proven maximum of {bound} HTTP requests exceeds --max-http-requests {max_http_requests_cap}: lower the plan or raise the cap."
    else:
        blocked = ""
    unpriced = [m["model"] for m in sent if m["input_per_1m"] is None or m["output_per_1m"] is None]
    lower = sum(m["prompt_chars"] / 4 * m["input_per_1m"] / 1e6 for m in sent if m["input_per_1m"] is not None)
    verification = Counter(str(dataset.ground_truth[q.id]["verification_status"]) for q in dataset.questions + dataset.image_questions)
    plan: dict[str, Any] = {
        "plan_version": PLAN_VERSION,
        "dataset": {
            "path": str(dataset.path),
            "version": dataset.version,
            "sha256": dataset.checksum,
            "test_fingerprint": fingerprint_test_set(dataset),
            "questions": {s: len(dataset.by_split(s)) for s in ("train", "validation", "test")},
            "labels": dict(sorted(verification.items())),
            "unverified_excluded": len(dataset.unverified),
        },
        "run": {
            "strategies": selected,
            "seed": seed,
            "domain_source": domain_source,
            "include_image": include_image,
            "shared_responses": share_responses,
            "resume": resume,
            "max_http_requests": max_http_requests_cap,
        },
        "models": models,
        "logical_calls": sum(m["calls"] + m["cache_hits"] for m in sent),
        "cache_hits": sum(m["cache_hits"] for m in sent),
        "estimated_http_requests": sum(m["calls"] for m in sent),
        "calls_without_key": sum(m["calls"] for m in models if m["key"] == "missing"),
        "max_http_requests": bound,
        "worst_case_http_requests": bound,  # the name the verifier reads; None = not provable
        "max_http_requests_unprovable": unbounded,
        "token_estimate": {"input_tokens": round(sum(m["prompt_chars"] for m in sent) / 4), "output_tokens": None},
        "assumptions": [
            "calls per question are fixed by the strategy and the dataset, not by what a model answers (checked per strategy; `full` is not)",
            f"each logical call sends at most {EXECUTOR_CALLS_PER_LOGICAL_CALL} executor calls (the first and one repeat after a short rate limit)",
            "each executor call sends at most (1 + max_retries) requests, twice that where a provider can repair an HTTP 400 and re-send",
            "a cache hit sends nothing in the estimate; in the maximum it is counted as a miss, because a failed first call is never cached",
            "a resume starts a new request count; the cap applies per invocation",
            "the separate image benchmark (--include-image) is not part of these numbers",
        ],
        "live_allowed": not blocked,
        "live_blocked_reason": blocked,
        "cost": {
            "unpriced_models": unpriced,
            "input_only_lower_bound_usd": round(lower, 6) if sent and not unpriced else None,
            "note": "pricing.json; input side only, prompt characters / 4, images and retries not counted; null price = unknown, never 0",
        },
        "out_dir": str(out_dir),
        "out_dir_has_results": out_dir.is_dir() and any(out_dir.iterdir()),
    }
    plan["plan_id"] = plan_id(plan)
    return plan


def plan_id(plan: dict[str, Any]) -> str:
    body = {k: v for k, v in plan.items() if k != "plan_id"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()[:12]


def render_plan(plan: dict[str, Any]) -> str:
    d, r, c = plan["dataset"], plan["run"], plan["cost"]
    q = d["questions"]
    out = [
        "=== LIVE BENCHMARK PLAN (nothing has been sent yet) ===",
        f"Dataset:      {d['path']}  version {d['version']}",
        f"Dataset hash: sha256 {d['sha256']}",
        f"Questions:    train {q['train']}, validation {q['validation']}, test {q['test']} (test set locked: {d['test_fingerprint'][:16]})",
        "Labels:       " + (", ".join(f"{n} {k}" for k, n in d["labels"].items()) or "none") + f"; unverified, excluded: {d['unverified_excluded']}",
        f"Strategies:   {', '.join(r['strategies'])}  (seed {r['seed']}, domain {r['domain_source']}, "
        f"images {'on' if r['include_image'] else 'off'}, shared answers {'on' if r['shared_responses'] else 'off'})",
        "Providers and models:",
    ]
    for m in plan["models"]:
        note = {"set": "", "local": "  [local server]", "missing": "  [NO API KEY: these calls fail locally, nothing is sent]"}[m["key"]]
        retries = "?" if m["max_retries"] is None else m["max_retries"]
        out.append(f"  {m['model']}: ~{m['calls']} requests + {m['cache_hits']} cache hits, max retries {retries}{note}")
    cap = r["max_http_requests"]
    maximum = plan["max_http_requests"]
    tokens = plan["token_estimate"]
    out += [
        f"Estimated logical calls: ~{plan['logical_calls']} (strategy -> model; offline dry run of the same code with mock providers)",
        f"Estimated HTTP requests: ~{plan['estimated_http_requests']} (no retries; cache hits send nothing)",
        "Maximum HTTP requests:  "
        + (
            f"{maximum} (every call using every retry layer)"
            if maximum is not None
            else "UNKNOWN, cannot be proven: " + "; ".join(plan["max_http_requests_unprovable"])
        ),
        f"Request cap:            {'--max-http-requests ' + str(cap) + ' (enforced before every request)' if cap is not None else 'none'}",
        f"Estimated token usage:  input ~{tokens['input_tokens']} (prompt characters / 4, images not counted); output unknown",
    ]
    if c["input_only_lower_bound_usd"] is not None:
        out.append(
            f"Estimated cost:     at least ${c['input_only_lower_bound_usd']:.4f} (input tokens only; output, images and retries not included)"
        )
    else:
        out.append(
            f"Estimated cost:     UNKNOWN: no price is set in pricing.json for {len(c['unpriced_models'])} of the models above. "
            "Free tiers may still rate-limit you; paid keys are billed by your provider."
        )
    out.append(
        f"Output:       {plan['out_dir']}"
        + ("  (already contains files; they will be overwritten unless --resume)" if plan["out_dir_has_results"] else "")
    )
    retry = [
        f"{n}: {p['max_retries']} retries per request"
        + (", HTTP 400 repair and re-send possible" if p["parameter_fallback_possible"] else "")
        + f", {EXECUTOR_CALLS_PER_LOGICAL_CALL} executor calls per logical call"
        for n, p in sorted({m["provider"]: m for m in plan["models"]}.items())
        if p["max_retries"] is not None
    ]
    out.append("Retry budget:  " + ("; ".join(retry) or "unknown"))
    cache = "on: a repeated prompt is answered from the cache and sends nothing" if r["shared_responses"] else "off: every call is sent"
    out.append(f"Cache:         shared answers {cache}")
    out.append("Assumptions:   " + " | ".join(plan["assumptions"]))
    if not plan["live_allowed"]:
        out.append(f"LIVE RUN NOT ALLOWED: {plan['live_blocked_reason']}")
    out.append(f"Plan id:      {plan['plan_id']}")
    return "\n".join(out)


def is_interactive() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def confirmation(
    plan: dict[str, Any], confirm_plan: str, ask: Callable[[str], str] | None = None, interactive: Callable[[], bool] | None = None
) -> tuple[str, str]:
    """-> (how, message). how is "confirm-plan" or "interactive" when the user approved this plan, "" when not (message says why)."""
    if confirm_plan:
        if confirm_plan.strip() == plan["plan_id"]:
            return "confirm-plan", ""
        return "", f"--confirm-plan {confirm_plan!r} is not the id of this plan ({plan['plan_id']}): the plan changed or the id is wrong."
    if (interactive or is_interactive)():
        answer = (ask or input)(f'Type "{CONFIRM_ANSWER}" to send these requests (they may use your API quota or be billed): ')
        return ("interactive", "") if answer.strip() == CONFIRM_ANSWER else ("", "Not confirmed.")
    return "", f"Not confirmed: there is no terminal to ask. Review the plan, then re-run with --confirm-plan {plan['plan_id']}."
