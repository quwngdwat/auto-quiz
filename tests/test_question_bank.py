"""Offline question bank: similar questions are answered locally, dangerous look-alikes never are."""

import threading
import time

from helpers import make_app, outputs
from PIL import Image

from autoquiz.storage.question_bank import QuestionBank

Q = "Which of the following is the capital of France?\nA. Berlin\nB. Paris\nC. Madrid\nD. Rome"


def test_lookup_tolerates_ocr_noise_but_not_changed_numbers_or_negations():
    bank = QuestionBank(":memory:")
    assert bank.add(Q, "B") is not None
    noisy = "Which of the foll0wing is the capital of France ?\nA Berlin\nB. Paris\nC. Madrid\nD. Rome"
    hit = bank.lookup(noisy)
    assert hit and hit[1] == "B" and hit[2] >= 0.95
    assert bank.lookup(Q.replace("France", "Spain")) is None

    bank.add("What is the value of 2 + 3 in this expression?\nA. 4\nB. 5\nC. 6\nD. 7", "B")
    assert bank.lookup("What is the value of 2 + 5 in this expression?\nA. 4\nB. 5\nC. 6\nD. 7") is None
    bank.add("Which of these numbers is a prime number in the list?\nA. 4\nB. 6\nC. 7\nD. 9", "C")
    assert bank.lookup("Which of these numbers is NOT a prime number in the list?\nA. 4\nB. 6\nC. 7\nD. 9") is None


def test_add_replaces_same_question_and_ignores_junk():
    bank = QuestionBank(":memory:")
    bank.add(Q, "A")
    bank.add(Q, "B")
    assert len(bank) == 1 and bank.lookup(Q)[1] == "B"
    assert bank.add("short", "A") is None and bank.add(Q, "  ") is None


def test_remove_clear_and_persistence(tmp_path):
    path = str(tmp_path / "bank.sqlite")
    bank = QuestionBank(path)
    entry = bank.add(Q, "B")
    bank.close()
    reopened = QuestionBank(path)
    assert len(reopened) == 1 and reopened.lookup(Q)[0] == entry
    reopened.remove(entry)
    assert len(reopened) == 0 and reopened.lookup(Q) is None
    reopened.add(Q, "B")
    reopened.clear()
    assert len(QuestionBank(path)) == 0


def test_lookup_is_fast_with_a_thousand_questions():
    bank = QuestionBank(":memory:")
    for i in range(1000):
        bank.add(f"Question number {i} about topic {i * 7} and subject {i % 13}? A. one B. two C. three D. four", "A")
    t = time.perf_counter()
    bank.lookup("Which of the following is the capital of France? A. Berlin B. Paris C. Madrid D. Rome")
    assert (time.perf_counter() - t) * 1000 < 50


def solver(bank, texts):
    app = make_app(mode=1)
    app.has_ocr = True
    app.bank = bank
    app.ocr_reader = lambda img: texts[0]
    return app


def test_solver_answers_from_bank_and_forgets_wrong_answers(monkeypatch):
    from helpers import aq

    def no_network(*a, **k):
        raise AssertionError("a bank hit must not call any model")

    monkeypatch.setattr(aq, "call_llm", no_network)
    bank = QuestionBank(":memory:")
    bank.add(Q, "B")
    app = solver(bank, [Q])
    app.solve_once()
    out = outputs(app)
    assert out["answer"] == "B" and "question bank" in out["status"]
    app.mark(False)  # the user says it was wrong: the entry is removed
    assert len(bank) == 0


def test_marking_correct_stores_the_question_in_the_background(monkeypatch):
    from helpers import aq

    monkeypatch.setattr(aq, "call_llm", lambda p, k, m, msgs, **kw: (f"{p}/{m}", "2) Paris", 0.01))
    bank = QuestionBank(":memory:")
    app = solver(bank, [Q])
    app.solve_once()
    app.mark(True)
    app.remember_thread.join(2)
    assert not app.remember_thread.is_alive() and bank.lookup(Q)[1] == "2) Paris"


def test_diagram_questions_are_never_stored_or_answered_from_the_bank():
    bank = QuestionBank(":memory:")
    figure = "What value does the flowchart print?\nA. 21\nB. 10\nC. 15\nD. 5"
    app = solver(bank, [figure])
    app._remember(Image.new("RGB", (10, 10)), "C")
    assert len(bank) == 0
    bank.add(figure, "C")  # even if it got in somehow, the lookup path refuses it
    assert app._answer_from_bank(Image.new("RGB", (10, 10)), app.opts) is False


def test_bank_is_thread_safe():
    bank = QuestionBank(":memory:")
    errors = []

    def work(n):
        try:
            for i in range(30):
                bank.add(f"Thread {n} question {i} with some more words to be long enough?", "A")
                bank.lookup(f"Thread {n} question {i} with some more words to be long enough?")
        except Exception as e:  # pragma: no cover
            errors.append(e)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors and len(bank) == 120
