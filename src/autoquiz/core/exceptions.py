

class RateLimited(Exception):
    def __init__(self, name, wait, reason="rate limited (429)"):
        super().__init__(f"{name}: {reason}, skipping for ~{int(wait)}s")
        self.name, self.wait = name, wait


class Cancelled(Exception):
    """The user pressed Stop; no further request may be sent."""
