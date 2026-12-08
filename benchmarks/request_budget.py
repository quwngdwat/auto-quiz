"""A hard cap on the HTTP requests one benchmark invocation may send.

`acquire()` runs in the provider just before every real request (`GenerateRequest.before_send`), under a lock, so the cap is exact even
with models running in parallel: request number N+1 is never sent. The refusal is a RateLimited AND a Cancelled: the benchmark stops the
way it does for a long rate limit (what was recorded is kept, the run can be resumed), and the ledger files the call as cancelled."""

import threading

from autoquiz.core.exceptions import Cancelled, RateLimited

BUDGET_WAIT_S = 3600.0  # long enough that invoke_model does not retry it


class RequestBudgetExhausted(RateLimited, Cancelled):
    def __init__(self, limit: int) -> None:
        super().__init__("request budget", BUDGET_WAIT_S, f"HTTP request budget of {limit} reached")
        self.args = (f"--max-http-requests {limit} reached: no further request is sent. Raise the budget and --resume to continue.",)


class RequestBudget:
    def __init__(self, limit: int | None) -> None:
        self.limit = limit
        self.used = 0
        self._lock = threading.Lock()

    def acquire(self) -> None:
        with self._lock:
            if self.limit is not None and self.used >= self.limit:
                raise RequestBudgetExhausted(self.limit)
            self.used += 1
