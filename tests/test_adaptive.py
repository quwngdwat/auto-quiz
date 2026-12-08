"""Adaptive weighting: correctness, fallbacks, calibration, leakage guards.

`simulate` builds SIMULATED votes (seeded random); it checks the algorithm, not any real model.
"""

import json
import random

import pytest

from autoquiz.engine import adaptive
from autoquiz.engine.adaptive import AdaptiveConfig, Observation, cap_shares, fit, plurality, select_config
from autoquiz.engine.domain import UNKNOWN, classify_domain

KEYS = "ABCD"


def simulate(n, skill, seed, split="train", conf=None):
    """skill[model][domain] = P(correct). conf[model] = reported confidence (constant) or None."""
    rng = random.Random(seed)
    domains = sorted({d for s in skill.values() for d in s})
    out = []
    for i in range(n):
        dom = domains[i % len(domains)]
        truth = rng.choice(KEYS)
        votes = {m: truth if rng.random() < s[dom] else rng.choice([k for k in KEYS if k != truth]) for m, s in skill.items()}
        confs = {m: conf[m] for m in votes if conf and conf.get(m) is not None}
        out.append(Observation(f"{split}{seed}-{i}", split, dom, truth, votes, confs))
    return out


SKILL = {
    "a": {"math": 0.92, "sql": 0.30},
    "b": {"math": 0.30, "sql": 0.92},
    "c": {"math": 0.55, "sql": 0.55},
}


def accuracy(model, obs):
    return sum(model.decide(o.domain, o.votes, o.confidences).key == o.truth for o in obs) / len(obs)


# --- weights are a valid distribution --------------------------------------------------------------------------


def test_weights_are_nonnegative_and_sum_to_one():
    model = fit(simulate(200, SKILL, 1))
    for dom in ("math", "sql", UNKNOWN, "never_seen"):
        ex = model.weights(dom, {"a": "A", "b": "B", "c": "A"})
        ws = [t.weight for t in ex.models.values()]
        assert all(w >= 0 for w in ws)
        assert sum(ws) == pytest.approx(1.0)


def test_one_model_cannot_take_everything_even_with_extreme_history():
    obs = [Observation(str(i), "train", "math", "A", {"hero": "A", "x": "B", "y": "B", "z": "B"}) for i in range(60)]
    ws = fit(obs).weights("math", {"hero": "A", "x": "B", "y": "B", "z": "B"}).models
    assert max(t.weight for t in ws.values()) <= 0.6 + 1e-9
    assert min(t.weight for t in ws.values()) > 0


def test_cap_shares_sums_to_one_and_relaxes_when_cap_is_infeasible():
    out = cap_shares([0.9, 0.05, 0.05], 0.5)
    assert sum(out) == pytest.approx(1.0) and max(out) <= 0.5 + 1e-9
    two = cap_shares([0.9, 0.1], 0.3)  # 2 models cannot all be below 0.3: the cap becomes 1/N
    assert two == pytest.approx([0.5, 0.5])


# --- domain-aware ----------------------------------------------------------------------------------------------


def test_domain_skill_moves_the_weights():
    model = fit(simulate(240, SKILL, 2), AdaptiveConfig(use_confidence=False, use_complementarity=False))
    votes = {"a": "A", "b": "B", "c": "C"}
    math_w = {m: t.weight for m, t in model.weights("math", votes).models.items()}
    sql_w = {m: t.weight for m, t in model.weights("sql", votes).models.items()}
    assert math_w["a"] > math_w["b"] and sql_w["b"] > sql_w["a"]


def test_simulated_domain_skill_beats_global_weighting_on_held_out_data():
    train, test = simulate(240, SKILL, 3), simulate(600, SKILL, 4, split="validation")
    off = AdaptiveConfig(use_confidence=False, use_complementarity=False)
    domain = accuracy(fit(train, off), test)
    global_only = accuracy(fit(train, AdaptiveConfig(use_domain=False, use_confidence=False, use_complementarity=False)), test)
    assert domain > global_only + 0.03


def test_unknown_domain_falls_back_to_global_and_says_so():
    model = fit(simulate(120, SKILL, 5))
    ex = model.weights(UNKNOWN, {"a": "A", "b": "B", "c": "C"})
    assert "unknown_domain" in ex.fallbacks
    glob = fit(simulate(120, SKILL, 5), AdaptiveConfig(use_domain=False))
    same = glob.weights("math", {"a": "A", "b": "B", "c": "C"})
    assert {m: round(t.r, 6) for m, t in ex.models.items()} == {m: round(t.r, 6) for m, t in same.models.items()}


def test_thin_domain_uses_global_skill():
    obs = simulate(120, SKILL, 6) + [Observation("x", "train", "rare", "A", {"a": "A", "b": "B", "c": "A"})]
    ex = fit(obs).weights("rare", {"a": "A", "b": "B", "c": "A"})
    assert "thin_domain" in ex.fallbacks


def test_new_model_gets_the_mean_of_known_models_not_a_free_ride():
    model = fit(simulate(120, SKILL, 7))
    ex = model.weights("math", {"a": "A", "b": "A", "c": "A", "newbie": "B"}, None)
    assert "new_model" in ex.models["newbie"].fallbacks
    known = [ex.models[m].r for m in ("a", "b", "c")]
    assert min(known) <= ex.models["newbie"].r <= max(known)


def test_model_with_too_little_history_is_not_trusted():
    obs = simulate(120, SKILL, 8) + [Observation("t", "train", "math", "A", {"lucky": "A"})] * 3
    ex = fit(obs).weights("math", {"lucky": "A", "a": "B"})
    assert "new_model" in ex.models["lucky"].fallbacks  # 3 answers < min_samples


# --- confidence: optional, calibrated, bounded -----------------------------------------------------------------


def test_no_confidence_is_a_fallback_not_an_error():
    model = fit(simulate(120, SKILL, 9))
    ex = model.weights("math", {"a": "A", "b": "B"})
    assert "no_confidence" in ex.fallbacks
    assert all(t.c == 0.0 for t in ex.models.values())


def test_confidence_off_matches_confidence_on_without_data():
    obs = simulate(120, SKILL, 10)
    on = fit(obs, AdaptiveConfig(use_complementarity=False)).weights("math", {"a": "A", "b": "B", "c": "A"})
    off = fit(obs, AdaptiveConfig(use_complementarity=False, use_confidence=False)).weights("math", {"a": "A", "b": "B", "c": "A"})
    assert {m: round(t.weight, 9) for m, t in on.models.items()} == {m: round(t.weight, 9) for m, t in off.models.items()}


def test_overconfident_model_is_calibrated_down():
    # "b" always claims 99% but is right about half of the time: temperature scaling must flatten it
    obs = simulate(160, {"a": {"x": 0.8}, "b": {"x": 0.5}}, 11, conf={"a": 0.8, "b": 0.99})
    model = fit(obs)
    assert model.calibrated("b", 0.99) < 0.75
    assert model.calibrated("a", 0.8) == pytest.approx(0.8, abs=0.1)


def test_confidence_cannot_dominate():
    obs = simulate(160, {"a": {"x": 0.8}, "b": {"x": 0.5}}, 12, conf={"a": 0.8, "b": 0.5})
    model = fit(obs, AdaptiveConfig(beta=5.0, use_complementarity=False))
    ex = model.weights("x", {"a": "A", "b": "B"}, {"a": 0.8, "b": 0.999999})
    assert max(abs(t.c) for t in ex.models.values()) <= adaptive.CLIP
    assert max(t.weight for t in ex.models.values()) <= 0.6 + 1e-9


def test_uncalibrated_confidence_is_ignored_with_a_reason():
    few = simulate(6, {"a": {"x": 0.8}, "b": {"x": 0.5}}, 13, conf={"a": 0.9, "b": 0.9})
    ex = fit(few + simulate(100, SKILL, 13)).weights("x", {"a": "A", "b": "B"}, {"a": 0.9, "b": 0.9})
    assert "confidence_uncalibrated" in ex.fallbacks


# --- complementarity -------------------------------------------------------------------------------------------


def test_always_wrong_model_is_never_rewarded_for_disagreeing():
    # "bad" disagrees with the majority on every question but is always wrong
    obs = [Observation(str(i), "train", "d", "A", {"p": "A", "q": "A", "bad": "B"}) for i in range(40)]
    model = fit(obs, AdaptiveConfig(use_domain=False, use_confidence=False))
    ex = model.weights("d", {"p": "A", "q": "A", "bad": "B"})
    assert ex.models["bad"].d <= 0
    assert ex.models["bad"].weight < ex.models["p"].weight


def test_model_that_breaks_a_wrong_majority_gets_credit():
    # without "hero" the vote is a 2-2 tie that goes to A (wrong); with it C wins 3-2
    votes = {"p": "A", "q": "A", "hero": "C", "r": "C", "s": "C"}
    obs = [Observation(str(i), "train", "d", "C", votes) for i in range(40)]
    ex = fit(obs, AdaptiveConfig(use_domain=False, use_confidence=False)).weights("d", votes)
    assert ex.models["hero"].d > 0


# --- decision rule and explanation -----------------------------------------------------------------------------


def test_plurality_tie_is_deterministic():
    assert plurality({"m1": "C", "m2": "B"}) == "B"
    assert plurality({}) is None


def test_decide_without_votes_abstains():
    d = fit(simulate(40, SKILL, 14)).decide("math", {})
    assert d.key is None and d.explanation.fallbacks == ("no_votes",)


def test_decision_reports_domain_terms_and_fallbacks_as_plain_json():
    model = fit(simulate(120, SKILL, 15))
    d = model.decide("math", {"a": "A", "b": "B", "c": "A"})
    blob = json.dumps(d.explanation.to_dict())
    parsed = json.loads(blob)
    assert parsed["domain"] == "math" and set(parsed["models"]) == {"a", "b", "c"}
    assert {"r", "c", "d", "z", "weight", "fallbacks"} <= set(parsed["models"]["a"])
    assert parsed["config"]["alpha"] == 1.0
    assert d.key == "A" and d.confidence == pytest.approx(d.scores["A"] / sum(d.scores.values()))


# --- leakage guards --------------------------------------------------------------------------------------------


def test_fit_refuses_test_observations():
    bad = simulate(10, SKILL, 16, split="test")
    with pytest.raises(ValueError, match="leakage"):
        fit(bad)


def test_select_config_refuses_test_observations():
    ok, bad = simulate(30, SKILL, 17), simulate(10, SKILL, 18, split="test")
    with pytest.raises(ValueError, match="leakage"):
        select_config(ok, bad, AdaptiveConfig())


def test_select_config_prefers_the_simpler_setting_when_validation_cannot_tell():
    train, val = simulate(240, SKILL, 19), simulate(40, SKILL, 20, split="validation")
    chosen, info = select_config(train, val, AdaptiveConfig(use_confidence=False, use_complementarity=False))
    assert info["candidates"] > 1 and chosen.beta == 0.0 and chosen.gamma == 0.0
    again, _ = select_config(train, val, AdaptiveConfig(use_confidence=False, use_complementarity=False))
    assert again == chosen


def test_select_config_without_data_returns_base():
    base = AdaptiveConfig()
    assert select_config([], [], base)[0] == base


# --- domain classifier -----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,domain",
    [
        ("What is the derivative of x^3?", "mathematics"),
        ("Which SQL clause filters grouped rows after GROUP BY?", "database"),
        ("Which protocol translates domain names into IP addresses? DNS or DHCP", "networking"),
        ("What does 7 // 2 evaluate to in Python 3?", "programming"),
        ("What is the SI unit of force?", "general_knowledge"),
    ],
)
def test_classifier_finds_clear_domains(text, domain):
    assert classify_domain(text) == domain


def test_classifier_abstains_instead_of_guessing():
    assert classify_domain("Which one is the odd one out?") == UNKNOWN
    assert classify_domain("") == UNKNOWN
