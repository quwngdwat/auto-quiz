from collections.abc import Collection, Mapping
from typing import Any

from autoquiz.core.config import ALL_TARGETS, BACKUP, STRONG, WEAK_PROVIDERS
from autoquiz.engine.voting import wt

Target = tuple[Any, ...]  # (provider, model, kind)


def pick_judge(
    doubtful: bool,
    cloud_vision: Collection[Target],
    voted: Collection[str],
    cooldown: Mapping[str, float],
    now: float,
    keys: Mapping[str, str],
    image_url: str | None,
) -> Target | None:
    """The model that re-checks a close vote: nobody who already voted, nobody cooling down after a rate limit.
    A doubtful reading is re-read by a cloud vision model; otherwise a strong text model is preferred (STRONG, then the
    heaviest). None when no model qualifies."""

    def free(t: Target) -> bool:
        name = f"{t[0]}/{t[1]}"
        return name not in voted and cooldown.get(name, 0) <= now

    if doubtful:
        pool = [t for t in cloud_vision if free(t)]
    else:
        pool = [
            t
            for t in ALL_TARGETS
            if t[0] != "ollama"
            and t[0] not in WEAK_PROVIDERS
            and f"{t[0]}/{t[1]}" not in BACKUP
            and keys.get(t[0])
            and free(t)
            and (t[2] == "text" or image_url is not None)
        ]
        strong = [t for t in pool if f"{t[0]}/{t[1]}" == STRONG]
        if strong:
            return strong[0]
    return max(pool, key=lambda t: wt(f"{t[0]}/{t[1]}")) if pool else None
