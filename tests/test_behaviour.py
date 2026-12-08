"""Offline tests (no API keys, no network).  Run:  py -m pytest test_autoquiz.py"""

import threading
import time
import unicodedata

import pytest
from helpers import aq, make_app, outputs  # noqa: F401
from PIL import Image


@pytest.mark.parametrize(
    "ans",
    [
        "2) Khóa chính không thể nhận giá trị NULL",
        "3) A primary key cannot be NULL",
        "Không thể",
    ],
)
def test_real_answers_are_not_refusals(ans):
    assert aq.valid_answer(ans)


@pytest.mark.parametrize(
    "ans",
    [
        "CANNOT",
        "I'm sorry, I can't see it.",
        "I cannot determine this.",
        "Xin lỗi, tôi không thể giúp.",
        "Please provide the question.",
        None,
        "",
    ],
)
def test_refusals(ans):
    assert not aq.valid_answer(ans)


@pytest.mark.parametrize(
    "raw,want",
    [
        ("3.14", "3.14"),
        ("2.5 m/s", "2.5 m/s"),
        ("-5", "-5"),
        ("D-latch", "D-latch"),
        ("The answer is a primary key", "The answer is a primary key"),
        ("3) Tokyo", "3) Tokyo"),
        ("B. Paris", "2) Paris"),
        ("(c) x", "3) x"),
        ("**2) H₂O**", "2) H₂O"),
        ("Đáp án đúng là C.", "Option 3"),
        ("So the answer is 4.", "Option 4"),
        ("Answer: Tokyo", "Tokyo"),
        ("ANSWER: 6", "6"),
        ("ANSWER: E. coli", "E. coli"),
        ("<think>x</think>", None),
    ],
)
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
    assert aq.parse_options("Capital?\nA. Osaka\nB. Kyoto\nC. Tokyo") == {1: "Osaka", 2: "Kyoto", 3: "Tokyo"}


def test_free_text_joins_the_matching_choice():
    assert aq.vote_key("Tokyo", {1: "Osaka", 2: "Tokyo"}) == "2"


def test_standalone_number_is_value_without_choices(fake, monkeypatch):
    assert aq.resolve_answer("6", {}) == (None, "6", False)
    assert aq.vote_key("6", {}) == "6"
    assert aq.resolve_answer("6", {1: "4", 2: "6", 3: "8"}) == (2, "6", False)

    open_tx = "How many faces does a cube have?"
    monkeypatch.setattr(
        aq,
        "call_llm",
        lambda p, k, m, msgs, raw=False, min_timeout=0, **_: (f"{p}/{m}", open_tx if raw else "6", 0.01),
    )
    app = make_app(mode=1)
    app.solve_once()
    out = outputs(app)
    assert out["answer"] == "6"
    assert "no transcript" not in out["status"]


def test_damaged_history_line_is_skipped(tmp_path):
    p = tmp_path / "h.jsonl"
    p.write_text('{"final": "1) a", "answers": {}}\n{broken\n', encoding="utf-8")
    rows = aq.HistoryStore(str(p)).read()
    assert len(rows) == 1
    assert "Questions solved: 1" in aq.stats_text(rows)


# ---------- end to end with fake providers ----------
TRANSCRIPT = "What is the capital of Japan?\n1) Osaka\n2) Kyoto\n3) Tokyo\n4) Nara"
KEYS = {"groq": "k", "gemini": "k", "openrouter": "", "cohere": "", "ollama": "local"}


@pytest.fixture
def fake(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    behaviour = {"delay": {}, "answer": {}, "raise": {}, "transcript": {}, "prompt": {}}
    calls = []

    def call_llm(provider, key, model, messages, raw=False, min_timeout=0, **_):
        name = f"{provider}/{model}"
        if raw:
            return name, behaviour["transcript"].get(name, TRANSCRIPT), 0.01
        calls.append(name)
        behaviour["prompt"][name] = messages[0]["content"]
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
@pytest.mark.parametrize(
    "a,b",
    [
        (r"$\sigma_{age>20}(R)$", "σ_{age>20}(R)"),
        (r"\pi_{name}(R)", "π_name(R)"),
        (r"R \bowtie S", "R ⋈ S"),
        ("x^{2}", "x²"),
        ("x^{10}", "x¹⁰"),
        ("x^10", "x^{10}"),
        ("10^{-3}", "10⁻³"),
        ("x_{1}", "x₁"),
        (r"\frac{1}{2}", "1/2"),
        ("½", r"$\frac12$"),
        (r"\dfrac{a+b}{c}", "(a+b)/c"),
        (r"\frac{x^2}{2}", "x^2/2"),
        (r"\sqrt{x+1}", "√(x+1)"),
        (r"\sqrt{2}", "√2"),
        (r"\sqrt[3]{x}", "∛x"),
        (r"$$\sum_{i=1}^{n} i$$", "∑_{i=1}^{n} i"),
        (r"\(\forall x \in S\)", "∀x∈S"),
        (r"x \leq 5", "x <= 5"),
        ("a != b", "a ≠ b"),
        (r"p \Rightarrow q", "p ⇒ q"),
        (r"$90^\circ$", "90°"),
        (r"\bar{x}", "x̄"),
        (r"\mathbb{R}", "ℝ"),
        (r"\left( a \right)", "(a)"),
        ("−5", "-5"),
        ("𝑥+1", "x+1"),
        (r"\text{Tokyo}", "tokyo"),
        ("TOKYO", "Tokyo"),
        ("Hà Nội", "hà nội"),
        (unicodedata.normalize("NFD", "Khóa chính"), "Khóa chính"),
    ],
)
def test_same_formula_different_spelling(a, b):
    assert aq.answer_key(a) == aq.answer_key(b)


@pytest.mark.parametrize(
    "a,b",
    [
        ("Σ", "σ"),
        ("Π", "π"),
        (r"\Delta x", r"\delta x"),
        ("Δx", "δx"),
        ("O(n)", "o(n)"),
        ("A*", "A"),
        ("$x", "x"),
        ("x²", "x2"),
        ("x_2", "x^2"),
        ("x^{2y}", "x^{2}y"),
        (r"\frac{1}{2x}", r"\frac{1}{2}x"),
        (r"\bar{x}", "x"),
        (r"\sqrt{2x}", r"\sqrt{2}x"),
        (r"2\frac{1}{3}", "21/3"),
        (r"\frac{a}{b}^2", r"\frac{a}{b^2}"),
        (r"\n", "n"),
        ("$a + $b", "a + b"),
        ("x**2", "x^2"),
        ("(0,1)", "[0,1]"),
        ("R − S", "S − R"),
    ],
)
def test_different_formulas_stay_different(a, b):
    assert aq.answer_key(a) != aq.answer_key(b)
    assert not aq.same_answer(f"1) {a}", f"2) {b}")


@pytest.mark.parametrize(
    "raw,want",
    [
        ("$$\n\\frac{1}{2}\n$$", r"$$ \frac{1}{2} $$"),
        ("3) $$\nx^2+1\n$$", "3) $$ x^2+1 $$"),
        ("2)\n\\frac{a}{b}", r"2) \frac{a}{b}"),
        ("2) A*", "2) A*"),
        ("SELECT * FROM t", "SELECT * FROM t"),
        ("**kwargs", "**kwargs"),
        ("*", "*"),
        ("a - b", "a - b"),
        ("e - 1", "e - 1"),
        ("1 : 2", "1 : 2"),
        ("(a)^2", "(a)^2"),
        ("C(5,2)", "C(5,2)"),
        ("B - Paris", "2) Paris"),
        ("**3)** $x^2$", "3) $x^2$"),
        ("**Answer:** B", "Option 2"),
        ("**B**", "Option 2"),
        ("$B$", "Option 2"),
        (r"Đáp án: \(C\)", "Option 3"),
        (r"$\boxed{B}$", "Option 2"),
        (r"$$\boxed{\frac{1}{2}}$$", r"\frac{1}{2}"),
        (r"\boxed{\text{3) Tokyo}}", "3) Tokyo"),
        ("The answer is 2^{10}", "The answer is 2^{10}"),
        ("The result is:\n$x^2$", "$x^2$"),
    ],
)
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
    transcript = "Biểu thức nào chọn các bộ có a>1?\n1) $$\n\\pi_{a>1}(R)\n$$\n2) $$\n\\sigma_{a>1}(R)\n$$\n3) $$\nR \\bowtie S\n$$"
    fake_call = aq.call_llm
    monkeypatch.setattr(
        aq,
        "call_llm",
        lambda p, k, m, msgs, raw=False, min_timeout=0, **_: (
            (f"{p}/{m}", transcript, 0.01) if raw else fake_call(p, k, m, msgs, min_timeout=min_timeout)
        ),
    )
    for i, (p, m, _k) in enumerate(aq.ALL_TARGETS):
        fake["answer"][f"{p}/{m}"] = "2) σ_{a>1}(R)" if i % 2 else "1) σ_a>1(R)"
    app = make_app(mode=2)
    app.solve_once()
    out = outputs(app)
    assert out["answer"] == r"2) $$ \sigma_{a>1}(R) $$"  # shown exactly as written, not normalized
    assert "number corrected" in out["status"]
    assert set(app.last["keys"].values()) == {"2"}


# ---------- reading the screen and the replies correctly ----------
import base64
import io

from PIL import ImageChops, ImageDraw

G31, G35, QWEN = "gemini/gemini-3.1-flash-lite", "gemini/gemini-3.5-flash-lite", "groq/qwen/qwen3.8-27b"


def logs(app):
    seen = []
    while not app.q.empty():
        seen.append(app.q.get())
    return seen


@pytest.mark.parametrize(
    "raw,want",
    [
        ("1) Osaka - sai\n2) Kyoto - sai\n3) Tokyo - đúng\nĐáp án: 3) Tokyo", "3) Tokyo"),
        ("1) Osaka is wrong.\n2) Kyoto is wrong.\n3) Tokyo is right.\nSo the answer is 3.", "Option 3"),
        ("1) Osaka\n2) Kyoto\n3) Tokyo\n4) Nara\n3) Tokyo", "3) Tokyo"),
        ("Checking:\n1) Osaka - wrong\n2) Kyoto - wrong\n3) Tokyo - right\n4) Nara - wrong", None),
        ("A. Osaka is wrong\nB. Kyoto is wrong\nANSWER: C", "Option 3"),
        ("1) Osaka\n2) Kyoto\n3) Tokyo\n1) no\n2) no\n3) yes\n4) no", None),
        ("3) Tokyo\nReason:\n1) capital\n2) largest city", "3) Tokyo"),
        ("ANSWER: 2) H₂O", "2) H₂O"),
        ("**Final answer:** 4) Nara", "4) Nara"),
        ("ANSWER: Red, Blue", "Red, Blue"),
        ("ANSWER:\n$x^2$", "$x^2$"),
        ("ANSWER: CANNOT", "CANNOT"),
        ("<think>1) Osaka", None),
    ],
)
def test_reply_is_not_misread(raw, want):
    assert aq.parse_answer(raw) == want


def test_auto_crop_keeps_muted_text():
    img = Image.new("RGB", (1920, 1080), (13, 17, 23))
    d = ImageDraw.Draw(img)
    d.rectangle((500, 200, 1340, 460), fill=(230, 237, 243))  # bright text block
    d.rectangle((500, 520, 1000, 545), fill=(139, 148, 158))  # muted last choice, darker than 160
    out = aq.crop_quiz_region(img)
    assert out.size == (840 + 1 + 56, 345 + 1 + 56)
    assert (139, 148, 158) in {c for _n, c in out.getcolors()}


def decode(url):
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB")


def test_screen_is_sent_without_loss():
    img = Image.new("RGB", (1600, 400), "white")
    ImageDraw.Draw(img).text((10, 10), "x^2 <= y_1", fill=(220, 0, 0))
    url = aq.to_data_url(img)
    assert url.startswith("data:image/png;base64,")
    assert ImageChops.difference(img, decode(url)).getbbox() is None


def test_oversized_image_is_still_accepted_by_the_apis():
    url = aq.to_data_url(Image.effect_noise((1600, 900), 90).convert("RGB"), limit=300_000)
    assert url.startswith("data:image/jpeg;base64,") and len(url) <= 300_000


def test_fast_jpeg_downscale_and_compression():
    img = Image.effect_noise((2000, 1000), 30).convert("RGB")
    png_url = aq.to_data_url(img)
    fast_url = aq.to_fast_data_url(img)
    assert fast_url.startswith("data:image/jpeg;base64,")
    decoded = decode(fast_url)
    assert max(decoded.size) <= 1024
    assert len(fast_url) < len(png_url) * 0.4
    capped = aq.to_fast_data_url(img, limit=25_000)
    assert len(capped) <= 25_000
    small = Image.new("RGBA", (640, 480), "white")
    assert decode(aq.to_fast_data_url(small)).size == (640, 480)


@pytest.mark.parametrize(
    "raw,want",
    [
        ('Sure, here is the answer: {"answer": "3) Tokyo", "confidence": 0.9}', "3) Tokyo"),
        ('Analysis {ignored} -> ```json\n{"choice": "B"}\n```', "Option 2"),
        ('{"option": 4, "text": "Nara"}', "4) Nara"),
        ('{"final_answer": "42"}', "42"),
    ],
)
def test_json_fallback_extracts_answer_from_conversational_output(raw, want):
    assert aq.parse_answer(raw) == want


QUESTION = (
    "Cho bảng SinhVien:\nMaSV | HoTen | Diem\nSV01 | An | 8.5\nSV02 | Bình | 7\n"
    "Truy vấn π_{HoTen}(σ_{Diem>8}(SinhVien)) trả về gì?\n1) {An}\n2) {Bình}\n3) {An, Bình}\n4) Rỗng"
)


@pytest.mark.parametrize(
    "other",
    [
        "**Câu 5 (1 điểm):** " + QUESTION.replace("MaSV | HoTen | Diem", "| MaSV | HoTen | Diem |\n|---|---|---|"),
        QUESTION.replace("π_{HoTen}(σ_{Diem>8}(SinhVien))", r"$\pi_{HoTen}(\sigma_{Diem > 8}(SinhVien))$"),
        QUESTION.replace("1) ", "1) A. ").replace("2) ", "2) B. ").replace("3) ", "3) C. ").replace("4) ", "4) D. "),
        "Table: SinhVien\n" + QUESTION,
    ],
)
def test_same_question_in_another_layout_agrees(other):
    assert aq.readings_agree(QUESTION, other)


@pytest.mark.parametrize(
    "old,new",
    [
        ("8.5", "6.5"),
        ("σ_", "π_"),
        ("Diem>8", "Diem≥8"),
        ("SV02 | Bình", "SV02 | Binh"),
        ("trả về", "không trả về"),
        ("1) {An}\n2) {Bình}", "1) {Bình}\n2) {An}"),
        ("\n4) Rỗng", ""),
        ("SV02 | Bình | 7\n", ""),
        ("trả về", "xóa đi"),
    ],
)
def test_a_misread_is_noticed(old, new):
    assert not aq.readings_agree(QUESTION, QUESTION.replace(old, new))


def test_one_wrong_copy_is_outvoted(fake):
    fake["transcript"][G31] = TRANSCRIPT.replace("capital", "largest port")  # the preferred reader is wrong
    app = make_app(mode=2)
    app.solve_once()
    assert "largest port" not in fake["prompt"][aq.STRONG]
    assert "capital of Japan" in fake["prompt"][aq.STRONG]
    seen = logs(app)
    assert any(k == "status" and "question read twice" in v for k, v in seen)
    assert any(k == "log" and v.startswith("What the AI read:") for k, v in seen)


def test_failed_reader_is_replaced(fake, monkeypatch):
    inner = aq.call_llm

    def call(p, k, m, msgs, raw=False, min_timeout=0, **_):
        if raw and f"{p}/{m}" == G31:
            raise RuntimeError("cut-off reply")
        return inner(p, k, m, msgs, raw=raw, min_timeout=min_timeout)

    monkeypatch.setattr(aq, "call_llm", call)
    r = aq.transcribe(
        KEYS,
        [("gemini", "gemini-3.1-flash-lite", "vision"), ("gemini", "gemini-3.5-flash-lite", "vision"), ("groq", "qwen/qwen3.8-27b", "vision")],
        "data:,",
        {},
        check=True,
        llm=aq.call_llm,
    )
    assert r.sure is True and r.text == TRANSCRIPT


def test_doubtful_copy_lets_the_image_readers_win(fake):
    for name, word in ((G31, "capital"), (G35, "port"), (QWEN, "island")):
        fake["transcript"][name] = TRANSCRIPT.replace("capital", word)
    fake["raise"][QWEN] = RuntimeError("down")  # vision 2.7 against text 3.35 at full weight
    for name in (aq.STRONG, "groq/openai/gpt-oss-20b", "cohere/command-r-plus-08-2024", "cohere/command-r-08-2024"):
        fake["answer"][name] = "1) Osaka"
    app = make_app(mode=2, keys={**KEYS, "cohere": "k"})
    app.solve_once()
    assert aq.STRONG + "#verify" not in app.last["answers"]  # a doubtful copy is not "verified" from the copy
    out = outputs(app)
    assert out["answer"].startswith("3)")
    assert "hard to read" in out["status"]
    assert len(app.cache) == 0


def test_early_stop_needs_a_model_that_saw_the_picture():
    text_only = [(aq.STRONG, "3) x"), ("groq/openai/gpt-oss-20b", "3) x"), ("openrouter/t", "3) x")]
    assert aq.early_stop(text_only, {}, {G31}, False, readers={G31, G35}) is None
    assert aq.early_stop(text_only + [(G31, "3) x")], {}, set(), False, readers={G31, G35})[0] == "3"


def reply(finish, text):
    class R:
        status_code = 200

        def json(self):
            return {"choices": [{"finish_reason": finish, "message": {"content": text}}]}

    return R()


@pytest.mark.parametrize("raw", [True, False])
def test_cut_off_reply_is_ignored(monkeypatch, raw):
    monkeypatch.setattr(aq.SESSION, "post", lambda *a, **k: reply("length", "What is it?\n1) Osaka\n2) Ky"))
    with pytest.raises(RuntimeError, match="cut-off"):
        aq.call_llm("groq", "k", "qwen/qwen3.8-27b", [{"role": "user", "content": "x"}], raw=raw)


def test_sampling_settings(monkeypatch):
    sent = []
    monkeypatch.setattr(aq.SESSION, "post", lambda url, headers, json, timeout: (sent.append(json), reply("stop", "3) x"))[1])
    for provider, model, raw in (("gemini", "g", False), ("gemini", "g", True), ("groq", "qwen/q", True), ("groq", "qwen/q", False)):
        aq.call_llm(provider, "k", model, [{"role": "user", "content": "x"}], raw=raw)
    assert "temperature" not in sent[0] and "temperature" not in sent[1]
    assert sent[2]["temperature"] == 0 and sent[3]["temperature"] == 0.6


def test_ollama_prefers_the_model_that_reads_best():
    app = make_app()
    del app.ollama_target
    app.preferred_local, app._ol_names = "", ["llava:latest", "llama3.2-vision", "qwen2.5vl:7b"]
    assert app.ollama_target()[1] == "qwen2.5vl:7b"
    app._ol_names = ["gemma3:1b", "llava:latest"]  # gemma3:1b cannot see images
    assert app.ollama_target()[1:] == ("llava:latest", "vision")
    app._ol_names = ["llava:latest", "llama3.2-vision", "qwen2.5vl:7b"]
    app.preferred_local = "llava:latest"  # a pinned model is still respected
    assert app.ollama_target()[1] == "llava:latest"
    assert aq.is_weak("ollama/llava:latest") and aq.wt("ollama/llava:latest") < aq.wt("ollama/qwen2.5vl:7b")


def test_slow_double_read_is_still_used(fake, monkeypatch):
    inner = aq.call_llm

    def call(p, k, m, msgs, raw=False, min_timeout=0, **_):
        if raw:
            time.sleep(3.5)  # the vision answers arrive long before this
        return inner(p, k, m, msgs, raw=raw, min_timeout=min_timeout)

    monkeypatch.setattr(aq, "call_llm", call)
    app = make_app(keys={**KEYS, "groq": ""})
    app.solve_once()
    assert "question read twice" in outputs(app)["status"]


LONG = (
    "Một công ty quản lý kho hàng bằng cơ sở dữ liệu quan hệ gồm các bảng mô tả nhân viên, mặt hàng, "
    "nhà cung cấp và phiếu nhập. Mỗi phiếu nhập do một nhân viên lập và có thể chứa nhiều mặt hàng. "
    "Giá của mặt hàng được lưu theo từng lần nhập để theo dõi biến động theo thời gian. "
    "Người quản trị muốn thiết kế lại lược đồ để tránh dư thừa dữ liệu khi cập nhật nhà cung cấp. "
    "Cách tổ chức nào phù hợp nhất với yêu cầu đã nêu ở trên?\n1) Tách bảng\n2) Gộp bảng"
)


def test_a_missing_sentence_in_a_long_question_is_noticed():
    assert not aq.readings_agree(LONG, LONG.replace("Mỗi phiếu nhập do một nhân viên lập và có thể chứa nhiều mặt hàng. ", ""))


def test_the_fuller_of_two_agreeing_copies_is_used(fake):
    shorter = LONG.replace("đã nêu ở trên", "đã nêu")
    fake["transcript"][G31], fake["transcript"][G35] = shorter, LONG  # the preferred model dropped two words
    readers = [("gemini", "gemini-3.1-flash-lite", "vision"), ("gemini", "gemini-3.5-flash-lite", "vision")]
    assert aq.transcribe(KEYS, readers, "data:,", {}, check=True, llm=aq.call_llm) == aq.Reading(LONG, True)


def test_transcribe_aborts_on_cancel():
    called = []

    def cancelled_llm(p, k, m, msgs, raw=False, **_):
        called.append(m)
        raise aq.Cancelled("stopped")

    readers = [("gemini", "gemini-3.1-flash-lite", "vision"), ("gemini", "gemini-3.5-flash-lite", "vision")]
    assert aq.transcribe(KEYS, readers, "data:,", {}, check=False, llm=cancelled_llm) is None
    assert len(called) == 1
