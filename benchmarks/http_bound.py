"""An upper bound on the HTTP requests a live benchmark can send, derived from the control flow the code really has.

Vocabulary (the same words are used in the plan, the ledger and the docs):
  logical model call  one strategy asking one model one question: one `invoke_model`
  executor call       one call of the executor below the strategy: the first, or the one repeat `invoke_model` makes after a short RateLimited
  cache hit           an executor call answered from the shared-response cache: NO HTTP request
  HTTP attempt        one real request to a provider: the first send, a transient-error retry or a parameter fallback
  provider fallback   the second `_post` of `ChatProvider._generate` after an HTTP 400 that the provider can repair (Groq qwen, Gemini minimal effort)

Control flow (each layer multiplies the one below it):
  1. `ChatProvider._post`: at most 1 + max_retries attempts (transient statuses and connect errors; a read timeout raises at once).
  2. `ChatProvider._generate`: a repairable HTTP 400 makes a SECOND `_post`, with a full new retry budget: at most 2 x (1 + max_retries).
  3. `invoke_model`: a RateLimited with a short wait is retried ONCE: at most 2 executor calls per logical call.
  4. A cache hit costs 0 attempts, but a hit in the dry run can be a miss live (the first caller failed and a failure is never cached),
     so the bound counts every logical call as if it missed.

  max_http = sum over models of (calls + cache hits) x 2 x (2 if fallback else 1) x (1 + max_retries)

The bound is only claimed when every layer is known. A provider with another retry path, or a strategy whose number of model calls is not
fixed by the dataset (the production Solver behind `full`), gives no bound: the result says UNKNOWN and why, and a live run needs an explicit
enforced `--max-http-requests` instead of a number nobody proved."""

from dataclasses import dataclass
from typing import Any

from autoquiz.providers import registry
from autoquiz.providers.base import ChatProvider

EXECUTOR_CALLS_PER_LOGICAL_CALL = 2  # invoke_model: the first call, and one repeat after a RateLimited with 0 < wait <= rate_limit_wait_cap
UNBOUNDED_STRATEGIES = {
    "full": "the production Solver decides how many model calls a question needs (races, judges, retries), so it is not fixed by the dataset",
}
CHECKED_METHODS = ("_post", "_generate", "generate")  # a provider that replaces any of these has a retry path this module has not seen


@dataclass(frozen=True)
class ProviderPolicy:
    provider: str
    max_retries: int
    parameter_fallback: bool

    @property
    def http_per_executor_call(self) -> int:
        return (2 if self.parameter_fallback else 1) * (1 + self.max_retries)

    @property
    def http_per_logical_call(self) -> int:
        return EXECUTOR_CALLS_PER_LOGICAL_CALL * self.http_per_executor_call


def provider_policy(provider: str) -> tuple[ProviderPolicy | None, str]:
    """-> (policy, "") or (None, why the retry behaviour of this provider cannot be bounded)."""
    try:
        p: Any = registry.get(provider)
    except KeyError:
        return None, f"provider {provider!r} is not registered"
    if not isinstance(p, ChatProvider):
        return None, f"provider {provider!r} is not a ChatProvider, its retry path is unknown"
    changed = [m for m in CHECKED_METHODS if getattr(type(p), m) is not getattr(ChatProvider, m)]
    if changed:
        return None, f"provider {provider!r} overrides {', '.join(changed)}: its retry path is not covered by the bound"
    retries = getattr(p, "max_retries", None)
    if not isinstance(retries, int) or isinstance(retries, bool) or retries < 0:
        return None, f"provider {provider!r} has no usable max_retries ({retries!r})"
    return ProviderPolicy(provider, retries, type(p).adjust_after_400 is not ChatProvider.adjust_after_400), ""


def max_http_requests(models: list[dict[str, Any]], strategies: list[str]) -> tuple[int | None, list[str]]:
    """models: [{"provider", "calls", "cache_hits"}] for the models whose requests are really sent.
    -> (the bound, []) or (None, the reasons it cannot be proven)."""
    reasons = [f"strategy {s!r}: {why}" for s, why in UNBOUNDED_STRATEGIES.items() if s in strategies]
    total = 0
    for m in models:
        policy, why = provider_policy(m["provider"])
        if policy is None:
            reasons.append(why)
            continue
        total += (m["calls"] + m["cache_hits"]) * policy.http_per_logical_call
    return (None, reasons) if reasons else (total, [])
