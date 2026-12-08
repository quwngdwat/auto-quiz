"""pick_judge: who re-checks a close vote (extracted from Solver._decide_winner; behaviour unchanged)."""

from autoquiz.core.config import STRONG
from autoquiz.engine.judge import pick_judge

KEYS = {"groq": "k", "gemini": "k", "openrouter": "k", "cohere": "k"}
STRONG_T = ("groq", "openai/gpt-oss-120b", "text")
VISION = [("gemini", "gemini-3.5-flash-lite", "vision"), ("groq", "qwen/qwen3.8-27b", "vision")]


def name(t):
    return f"{t[0]}/{t[1]}"


def test_strong_text_model_is_preferred_for_a_normal_close_vote():
    assert name(pick_judge(False, VISION, set(), {}, 0.0, KEYS, None)) == STRONG


def test_voters_and_rate_limited_models_are_skipped():
    assert name(pick_judge(False, VISION, {STRONG}, {}, 0.0, KEYS, None)) != STRONG
    judge = pick_judge(False, VISION, set(), {STRONG: 100.0}, 50.0, KEYS, None)
    assert name(judge) != STRONG
    assert name(pick_judge(False, VISION, set(), {STRONG: 100.0}, 150.0, KEYS, None)) == STRONG  # cooldown over


def test_no_key_weak_provider_backup_and_ollama_are_never_judges():
    judge = pick_judge(False, VISION, {STRONG}, {}, 0.0, {"cohere": "k", "groq": "k"}, None)
    assert judge[0] != "cohere" and judge[0] == "groq"
    assert pick_judge(False, VISION, set(), {}, 0.0, {"cohere": "k"}, None) is None  # cohere is a weak provider
    assert pick_judge(False, VISION, set(), {}, 0.0, {}, None) is None  # no keys at all
    only_openrouter = pick_judge(False, VISION, set(), {}, 0.0, {"openrouter": "k"}, "data:image")
    assert only_openrouter is None  # both openrouter models are backups


def test_vision_only_models_need_an_image():
    judge = pick_judge(False, VISION, {STRONG, "groq/openai/gpt-oss-20b"}, {}, 0.0, {"gemini": "k"}, None)
    assert judge is None
    assert pick_judge(False, VISION, {STRONG, "groq/openai/gpt-oss-20b"}, {}, 0.0, {"gemini": "k"}, "data:image")[0] == "gemini"


def test_a_doubtful_reading_is_rechecked_by_a_cloud_vision_model_that_has_not_voted():
    judge = pick_judge(True, VISION, {name(VISION[0])}, {}, 0.0, KEYS, "data:image")
    assert judge == VISION[1]
    assert pick_judge(True, VISION, {name(v) for v in VISION}, {}, 0.0, KEYS, "data:image") is None
    assert pick_judge(True, [], set(), {}, 0.0, KEYS, "data:image") is None


def test_doubtful_does_not_fall_back_to_text_models():
    assert pick_judge(True, [], set(), {}, 0.0, KEYS, "data:image") is None  # STRONG is available but is not a re-reader


def test_the_heaviest_free_model_wins_whatever_the_order():
    from autoquiz.engine.voting import wt

    weights = {name(t): wt(name(t)) for t in VISION}
    assert len(set(weights.values())) == 2  # the test is only meaningful when the weights differ
    heaviest = max(VISION, key=lambda t: weights[name(t)])
    for order in (VISION, VISION[::-1]):
        assert pick_judge(True, order, set(), {}, 0.0, KEYS, "data:image") == heaviest
