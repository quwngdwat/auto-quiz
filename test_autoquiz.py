"""Offline tests (no API keys, no network).  Run:  py -m pytest test_autoquiz.py"""
import queue
import threading
import time
import unicodedata

import pytest
from PIL import Image

import autoquiz as aq


@pytest.mark.parametrize("ans", [
    "2) Khóa chính không thể nhận giá trị NULL",
    "3) A primary key cannot be NULL",
    "Không thể",
])
def test_real_answers_are_not_refusals(ans):
    assert aq.valid_answer(ans)


@pytest.mark.parametrize("ans", [
    "CANNOT", "I'm sorry, I can't see it.", "I cannot determine this.",
    "Xin lỗi, tôi không thể giúp.", "Please provide the question.", None, "",
])
def test_refusals(ans):
    assert not aq.valid_answer(ans)


@pytest.mark.parametrize("raw,want", [
    ("3.14", "3.14"), ("2.5 m/s", "2.5 m/s"), ("-5", "-5"), ("D-latch", "D-latch"),
    ("The answer is a primary key", "The answer is a primary key"),
    ("3) Tokyo", "3) Tokyo"), ("B. Paris", "2) Paris"), ("(c) x", "3) x"), ("**2) H₂O**", "2) H₂O"),
    ("Đáp án đúng là C.", "Option 3"), ("So the answer is 4.", "Option 4"),
    ("Answer: Tokyo", "Tokyo"), ("<think>x</think>", None),
])
def test_parse_answer(raw, want):
    assert aq.parse_answer(raw) == want


def test_different_answers_stay_different():
    for a, b in [("x ≤ 2", "x ≥ 2"), ("C++", "C#"), ("-5", "5")]:
        assert aq.answer_key(a) != aq.answer_key(b)
    for a, b in [("2.5", "3.5"), ("x^2+1", "x^3+1")]:
        assert not aq.same_answer(f"1) {a}", f"2) {b}")
        assert aq.resolve_answer(f"2) {b}", {1: a, 2: b}) == (2, b, False)
    assert aq.similarity_score("{SV01, SV02}", "{1, 2}") >= 0.9


def test_numbered_question_is_not_a_choice():
    tx = "3. Thủ đô của Nhật?\n1) Osaka\n2) Kyoto\n3) Tokyo\n4) Nara"
    assert aq.parse_options(tx) == {1: "Osaka", 2: "Kyoto", 3: "Tokyo", 4: "Nara"}
    tx = "Xét các mệnh đề:\n1) p\n2) q\nChọn:\n1) chỉ 1\n2) chỉ 2\n3) cả hai"
    assert aq.parse_options(tx)[3] == "cả hai"


def test_free_text_joins_the_matching_choice():
    assert aq.vote_key("Tokyo", {1: "Osaka", 2: "Tokyo"}) == "2"


def test_damaged_history_line_is_skipped(tmp_path, monkeypatch):
    p = tmp_path / "h.jsonl"
    p.write_text('{"final": "1) a", "answers": {}}\n{broken\n', encoding="utf-8")
    monkeypatch.setattr(aq, "HISTORY_FILE", str(p))
    assert len(aq.read_history()) == 1
    assert "Questions solved: 1" in aq.stats_text()


# ---------- end to end with fake providers ----------
TRANSCRIPT = "What is the capital of Japan?\n1) Osaka\n2) Kyoto\n3) Tokyo\n4) Nara"
KEYS = {"groq": "k", "gemini": "k", "openrouter": "", "cohere": "", "ollama": "local"}


def make_app(mode=1, keys=KEYS):
    app = aq.App.__new__(aq.App)
    app.q, app.cooldown, app._cache, app.last = queue.Queue(), {}, {}, None
    app.running = threading.Event()
    app.running.set()
    app.ollama_target = lambda: None
    app._hide_and_grab = lambda region=None: Image.new("RGB", (200, 100), "white")
    app.opts = {"keys": keys, "region": None, "model": "Auto (race all)",
                "mode": aq.MODES[mode], "sound": False}
    return app


def outputs(app):
    out = {}
    while not app.q.empty():
        kind, val = app.q.get()
        out[kind] = val
    return out


@pytest.fixture
def fake(monkeypatch, tmp_path):
    monkeypatch.setattr(aq, "HISTORY_FILE", str(tmp_path / "h.jsonl"))
    monkeypatch.setattr(aq, "HAS_OCR", False)
    behaviour = {"delay": {}, "answer": {}, "raise": {}}
    calls = []

    def call_llm(provider, key, model, messages, raw=False, min_timeout=0):
        name = f"{provider}/{model}"
        if raw:
            return name, TRANSCRIPT, 0.01
        calls.append(name)
        time.sleep(behaviour["delay"].get(name, 0.05))
        if name in behaviour["raise"]:
            raise behaviour["raise"][name]
        return name, behaviour["answer"].get(name, "3) Tokyo"), 0.05

    monkeypatch.setattr(aq, "call_llm", call_llm)
    behaviour["calls"] = calls
    return behaviour


def test_text_models_run_without_tesseract(fake):
    app = make_app()
    app.solve_once()
    assert outputs(app)["answer"] == "3) Tokyo"
    assert aq.STRONG in fake["calls"]


def test_early_stop_does_not_wait_for_a_hung_model(fake):
    fake["delay"]["groq/qwen/qwen3.8-27b"] = 4
    app = make_app()
    t = time.time()
    app.solve_once()
    assert time.time() - t < 2
    assert outputs(app)["answer"] == "3) Tokyo"


def test_stop_interrupts_a_running_solve(fake):
    for _p, model, _k in aq.ALL_TARGETS:
        for p in ("groq", "gemini"):
            fake["delay"][f"{p}/{model}"] = 3
    app = make_app()
    threading.Timer(0.3, app.running.clear).start()
    t = time.time()
    app.solve_once()
    assert time.time() - t < 1.5
    assert outputs(app)["status"] == "Stopped."
    assert app.last is None


def test_rate_limit_sets_cooldown_and_misnumbering_is_corrected(fake):
    name = "gemini/gemini-3.5-flash-lite"
    fake["raise"][name] = aq.RateLimited(name, 60)
    fake["answer"]["groq/qwen/qwen3.8-27b"] = "1) Tokyo"
    app = make_app(mode=2)
    app.solve_once()
    assert app.cooldown[name] > time.time()
    assert outputs(app)["answer"] == "3) Tokyo"
    assert app.last["keys"]["groq/qwen/qwen3.8-27b"] == "3"


def test_cache_hit_makes_no_calls(fake):
    app = make_app()
    app.solve_once()
    time.sleep(0.2)
    n = len(fake["calls"])
    app.solve_once()
    assert len(fake["calls"]) == n
    assert "from cache" in outputs(app)["status"]


def test_only_cohere_without_ocr_has_nothing_to_run(fake):
    app = make_app(keys={**KEYS, "groq": "", "gemini": "", "cohere": "k"})
    app.solve_once()
    assert outputs(app)["status"] == "No model is available right now."


# ---------- Unicode math / LaTeX ----------
@pytest.mark.parametrize("a,b", [
    (r"$\sigma_{age>20}(R)$", "σ_{age>20}(R)"), (r"\pi_{name}(R)", "π_name(R)"), (r"R \bowtie S", "R ⋈ S"),
    ("x^{2}", "x²"), ("x^{10}", "x¹⁰"), ("x^10", "x^{10}"), ("10^{-3}", "10⁻³"), ("x_{1}", "x₁"),
    (r"\frac{1}{2}", "1/2"), ("½", r"$\frac12$"), (r"\dfrac{a+b}{c}", "(a+b)/c"), (r"\frac{x^2}{2}", "x^2/2"),
    (r"\sqrt{x+1}", "√(x+1)"), (r"\sqrt{2}", "√2"), (r"\sqrt[3]{x}", "∛x"),
    (r"$$\sum_{i=1}^{n} i$$", "∑_{i=1}^{n} i"), (r"\(\forall x \in S\)", "∀x∈S"),
    (r"x \leq 5", "x <= 5"), ("a != b", "a ≠ b"), (r"p \Rightarrow q", "p ⇒ q"), (r"$90^\circ$", "90°"),
    (r"\bar{x}", "x̄"), (r"\mathbb{R}", "ℝ"), (r"\left( a \right)", "(a)"), ("−5", "-5"), ("𝑥+1", "x+1"),
    (r"\text{Tokyo}", "tokyo"), ("TOKYO", "Tokyo"), ("Hà Nội", "hà nội"),
    (unicodedata.normalize("NFD", "Khóa chính"), "Khóa chính"),
])
def test_same_formula_different_spelling(a, b):
    assert aq.answer_key(a) == aq.answer_key(b)


@pytest.mark.parametrize("a,b", [
    ("Σ", "σ"), ("Π", "π"), (r"\Delta x", r"\delta x"), ("Δx", "δx"), ("O(n)", "o(n)"), ("A*", "A"), ("$x", "x"),
    ("x²", "x2"), ("x_2", "x^2"), ("x^{2y}", "x^{2}y"), (r"\frac{1}{2x}", r"\frac{1}{2}x"), (r"\bar{x}", "x"),
    (r"\sqrt{2x}", r"\sqrt{2}x"), (r"2\frac{1}{3}", "21/3"), (r"\frac{a}{b}^2", r"\frac{a}{b^2}"),
    (r"\n", "n"), ("$a + $b", "a + b"), ("x**2", "x^2"), ("(0,1)", "[0,1]"), ("R − S", "S − R"),
])
def test_different_formulas_stay_different(a, b):
    assert aq.answer_key(a) != aq.answer_key(b)
    assert not aq.same_answer(f"1) {a}", f"2) {b}")


@pytest.mark.parametrize("raw,want", [
    ("$$\n\\frac{1}{2}\n$$", r"$$ \frac{1}{2} $$"), ("3) $$\nx^2+1\n$$", "3) $$ x^2+1 $$"),
    ("2)\n\\frac{a}{b}", r"2) \frac{a}{b}"), ("2) A*", "2) A*"), ("SELECT * FROM t", "SELECT * FROM t"),
    ("**kwargs", "**kwargs"), ("*", "*"), ("a - b", "a - b"), ("e - 1", "e - 1"), ("1 : 2", "1 : 2"),
    ("(a)^2", "(a)^2"), ("C(5,2)", "C(5,2)"), ("B - Paris", "2) Paris"), ("**3)** $x^2$", "3) $x^2$"),
    ("**Answer:** B", "Option 2"), ("**B**", "Option 2"), ("$B$", "Option 2"), (r"Đáp án: \(C\)", "Option 3"),
    (r"$\boxed{B}$", "Option 2"), (r"$$\boxed{\frac{1}{2}}$$", r"\frac{1}{2}"),
    (r"\boxed{\text{3) Tokyo}}", "3) Tokyo"), ("The answer is 2^{10}", "The answer is 2^{10}"),
    ("The result is:\n$x^2$", "$x^2$"),
])
def test_parse_keeps_math(raw, want):
    assert aq.parse_answer(raw) == want


def test_long_formula_is_not_cut():
    formula = r"\frac{" + "a+b+" * 45 + "c}{2}"
    assert aq.parse_answer(formula) == formula


def test_multiline_formula_choices():
    tx = "Q\n1) $$\nx^2\n$$\n2)\n\\[\nx^3\n\\]\n3) \\begin{pmatrix}\n1 & 0 \\\\\n0 & 1\n\\end{pmatrix}"
    opts = aq.parse_options(tx)
    assert opts[1] == "$$ x^2 $$" and opts[2] == r"\[ x^3 \]"
    assert opts[3].endswith(r"\end{pmatrix}")


def test_vote_moves_only_to_a_choice_with_the_same_symbols():
    ra = {1: r"$\pi_{a>1}(R)$", 2: r"$\sigma_{a>1}(R)$"}
    assert aq.resolve_answer("1) σ_a>1 (R)", ra) == (2, ra[2], True)
    poly = {1: "$x^2+3x+1$", 2: "$x^2+3x+2$"}
    assert aq.resolve_answer("2) x² + 3x + 3", poly)[0::2] == (2, False)
    roman = {1: "Chỉ I và II", 2: "Chỉ I và III"}
    assert aq.resolve_answer("2) Chỉ I, III", roman)[0] == 2
    prose = {1: "It stores data in tables", 2: "It encrypts the network"}
    assert aq.resolve_answer("2) It stores data in a table", prose)[0] == 1


def test_latex_transcript_and_unicode_votes_end_to_end(fake, monkeypatch):
    transcript = ("Biểu thức nào chọn các bộ có a>1?\n1) $$\n\\pi_{a>1}(R)\n$$\n"
                  "2) $$\n\\sigma_{a>1}(R)\n$$\n3) $$\nR \\bowtie S\n$$")
    fake_call = aq.call_llm
    monkeypatch.setattr(aq, "call_llm", lambda p, k, m, msgs, raw=False, min_timeout=0:
                        (f"{p}/{m}", transcript, 0.01) if raw else fake_call(p, k, m, msgs, min_timeout=min_timeout))
    for i, (p, m, _k) in enumerate(aq.ALL_TARGETS):
        fake["answer"][f"{p}/{m}"] = "2) σ_{a>1}(R)" if i % 2 else "1) σ_a>1(R)"
    app = make_app(mode=2)
    app.solve_once()
    out = outputs(app)
    assert out["answer"] == r"2) $$ \sigma_{a>1}(R) $$"  # shown exactly as written, not normalized
    assert "number corrected" in out["status"]
    assert set(app.last["keys"].values()) == {"2"}
