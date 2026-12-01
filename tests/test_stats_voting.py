from autoquiz.engine import stats, voting


def graded(n, correct=True):
    return [{"final": "1) a", "final_key": "1", "keys": {"p/good": "1", "p/bad": "2"},
             "answers": {"p/good": "1) a", "p/bad": "2) b", "p/x#verify": "1) a"}, "correct": correct}] * n


def test_weights_follow_graded_accuracy():
    try:
        stats.load_dynamic_weights(graded(10))
        assert voting.wt("p/good") > 1 > voting.wt("p/bad")
        assert "p/x#verify" not in voting.DYN_MULT
        stats.load_dynamic_weights(graded(10, correct=False))
        assert voting.wt("p/good") < 1
        stats.load_dynamic_weights(graded(3))
        assert voting.DYN_MULT == {}
    finally:
        voting.DYN_MULT.clear()


def test_stats_report():
    solved = {"final": "1) a", "answers": {"p/good": "1) a", "p/free": "Tokyo"}, "latency": {"p/good": 1.0}, "secs": 2}
    try:
        stats.load_dynamic_weights(graded(10))
        text = stats.stats_text([solved] + graded(10) + graded(1, correct=False))
    finally:
        voting.DYN_MULT.clear()
    assert "Questions solved: 1  (graded: 11)" in text and "REAL ACCURACY" in text and "auto-adjusted" in text
    assert "not credited" in text
    assert "Press" in stats.stats_text([solved]) and "No data" in stats.stats_text([])


def test_local_weight_override(monkeypatch):
    monkeypatch.setitem(voting.WEIGHTS_LOCAL, "p/m", 2.5)
    assert voting.wt("p/m") == 2.5


def test_early_stop_on_unbeatable_lead():
    answers = [("gemini/gemini-3.5-flash-lite", "1) a"), ("groq/openai/gpt-oss-20b", "1) a")]
    key, reason = voting.early_stop(answers, {}, set(), False)
    assert key == "1" and "leads" in reason
    assert voting.early_stop(answers[:1], {}, set(), False) is None
