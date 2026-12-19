"""Unit tests for LAT-5: domain-aware effort, latency-based ranking, and excluding Qwen3.8 27B from fast path."""

import time

from autoquiz.engine.routing import effort_for_question, rank_targets_by_latency
from autoquiz.pipeline import pick_targets

KEYS = {"groq": "k", "gemini": "k", "openrouter": "", "cohere": "", "ollama": ""}


def test_effort_for_question_uses_domain_and_complexity_cues():
    assert effort_for_question("What is the capital of France? A. Paris B. Berlin", "low") == "low"
    assert effort_for_question("Which HTTP port does TLS use? A. 80 B. 443", "low") == "low"
    assert effort_for_question("Solve the quadratic equation x^2 - 4 = 0", "low") == "high"
    assert effort_for_question("What is the output of this Python loop function?", "low") == "high"
    assert effort_for_question("Trace the flowchart shown below", "low") == "high"
    assert effort_for_question("Any text", None) is None


def test_rank_targets_by_latency_preserves_order_without_data():
    targets = [("groq", "openai/gpt-oss-20b", "text"), ("groq", "openai/gpt-oss-120b", "text")]
    assert rank_targets_by_latency(targets, None) == targets
    assert rank_targets_by_latency(targets, {}) == targets
    # Fewer than min_samples -> keep original order
    assert rank_targets_by_latency(targets, {"groq/openai/gpt-oss-20b": {"ok": 1, "seconds": 9.0}}) == targets


def test_rank_targets_by_latency_prefers_faster_and_drops_high_timeout():
    t_slow = ("groq", "openai/gpt-oss-20b", "text")
    t_fast = ("groq", "openai/gpt-oss-120b", "text")
    t_timeout = ("gemini", "gemini-3.5-flash-lite", "vision")
    metrics = {
        "groq/openai/gpt-oss-20b": {"ok": 4, "seconds": 8.0},  # 2.0s avg
        "groq/openai/gpt-oss-120b": {"ok": 4, "seconds": 1.6},  # 0.4s avg
        "gemini/gemini-3.5-flash-lite": {"ok": 1, "timeout": 3},  # 75% timeout rate
    }
    ranked = rank_targets_by_latency([t_slow, t_fast, t_timeout], metrics)
    assert ranked == [t_fast, t_slow]

    # When every target has high timeout rate, keep them rather than returning empty
    all_bad = {
        "groq/openai/gpt-oss-20b": {"ok": 0, "timeout": 4},
        "groq/openai/gpt-oss-120b": {"ok": 0, "timeout": 4},
    }
    assert len(rank_targets_by_latency([t_slow, t_fast], all_bad)) == 2


def test_pick_targets_excludes_qwen_by_default_and_respects_flag_and_cooldown(monkeypatch):
    monkeypatch.delenv("AUTOQUIZ_FAST_EXCLUDE_QWEN", raising=False)
    _fast, vision = pick_targets(KEYS)
    assert all(m != "qwen/qwen3.8-27b" for _p, m, _k in vision)
    assert any(m == "gemini-3.5-flash-lite" for _p, m, _k in vision)

    # Disabling the flag restores Qwen in the vision list
    monkeypatch.setenv("AUTOQUIZ_FAST_EXCLUDE_QWEN", "0")
    _fast, vision_with_qwen = pick_targets(KEYS)
    assert any(m == "qwen/qwen3.8-27b" for _p, m, _k in vision_with_qwen)

    # Cooldown still filters out rate-limited models even if they are fastest in metrics
    monkeypatch.delenv("AUTOQUIZ_FAST_EXCLUDE_QWEN", raising=False)
    metrics = {
        "groq/openai/gpt-oss-20b": {"ok": 5, "seconds": 0.5},
        "groq/openai/gpt-oss-120b": {"ok": 5, "seconds": 2.0},
    }
    fast, _v = pick_targets(KEYS, cooldown={"groq/openai/gpt-oss-20b": time.time() + 60}, metrics_data=metrics)
    assert [m for _p, m, _k in fast] == ["openai/gpt-oss-120b"]
