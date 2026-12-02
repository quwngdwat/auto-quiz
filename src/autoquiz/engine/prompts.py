NOTATION_RULES = (
    "Math notation: never flatten or simplify a formula. Keep exponents and subscripts (x^2, a_1 or x², a₁), "
    "fractions with their grouping (\\frac{a+b}{c} or (a+b)/c), roots, bars, hats, vectors, primes, negations, "
    "and the case of every letter (Σ is not σ, O is not o). "
    "Write each formula or matrix on ONE line. "
)

READING_RULES = (
    "Read slowly and exactly before you answer. Use only the question, its tables, code, figures and choices; "
    "ignore browser bars, menus, the taskbar, ads, timers and other windows. "
    "If several questions are visible, take only the first one that is fully visible with all its choices. "
    "Choices are numbered row by row (left to right, then top to bottom). "
    "A choice that is already selected, ticked or highlighted is NOT a hint. "
    "Look twice at negations (NOT, EXCEPT, FALSE, KHÔNG, SAI, NGOẠI TRỪ) and at look-alike characters "
    "(0/O, 1/l/I, ≤/<, ∧/∨, ∪/∩, ⊂/⊆, σ/π, minus signs, decimal commas, exponents, subscripts, Vietnamese accents). "
)

VISION_PROMPT = (
    "There is a question on the screen. "
    + READING_RULES + NOTATION_RULES +
    "If there is a data table: check every row carefully before choosing. "
    "If there is a flowchart or algorithm diagram: perform a dry-run execution trace step by step along every arrow "
    "(Start/End nodes, processing boxes, and True/False or Yes/No branches/loops) before choosing. "
    "Reply with EXACTLY ONE LINE and nothing else.\n"
    "Multiple choice (numbers 1, 2, 3, 4... match A, B, C, D...): 'ANSWER: Number) Exact_text_of_the_choice', "
    "for example 'ANSWER: 3) Tokyo' or 'ANSWER: 2) H₂O'.\n"
    "Open or fill-in-the-blank question: 'ANSWER: your short answer'.\n"
    "KEEP all math symbols, LaTeX, formulas and codes unchanged, in the question's original language."
)

TEXT_PROMPT_HEAD = (
    "Solve the multiple-choice or open question below:\n"
    "- Look twice at negations (NOT, EXCEPT, FALSE, KHÔNG, SAI, NGOẠI TRỪ).\n"
    "- If there are choices 1, 2, 3, 4 (or A, B, C, D): pick the correct one by its position (1, 2, 3, 4) "
    "and reply with EXACTLY ONE LINE in the format: 'ANSWER: Number) Exact_text_of_the_answer'.\n"
    "- Keep symbols, formulas and codes exactly as written in the choices, in the question's original language, "
    "each formula on one line.\n"
    "- If it is a short-answer question: reply 'ANSWER: your short answer'.\n"
    "- For calculations: work carefully step by step before choosing.\n"
    "- For questions with data tables: check every row before choosing.\n"
    "- The text was copied from a screen: [?] marks an unreadable character, [FIGURE] a picture only described.\n"
    "- If there is no question, or it can only be answered by seeing an image: write only 'CANNOT'.\n"
    "Do not explain."
)

TRANSCRIBE_PROMPT = (
    "Transcribe EXACTLY the whole question on the screen as text, in its original language: "
    "the question, everything inside tables/figures/charts (one table row per line, columns separated by ' | ', "
    "including the table name), and the choices: ONE choice per line, "
    "numbered 1), 2), 3), 4) row by row (left to right, then top to bottom), "
    "even if the screen shows only radio buttons without numbers or letters. "
    "Copy character by character: never correct, translate, shorten or complete anything. "
    "If a character cannot be read, write [?] instead of guessing. "
    "Ignore browser bars, menus, the taskbar, ads, timers and other windows. "
    "If several questions are visible, transcribe only the first one that is fully visible with all its choices. "
    "Do not mark which choice is selected or highlighted. "
    "Keep every math symbol (σ, Π, ⋈, ∧, ≥, ∫, Σ, √, ∞, ≤, ≠, ∈, ⊂, ∀, ∃, α, β, γ, δ, ε, θ, λ, μ, π, ρ, φ, ω...), "
    "keep all LaTeX formulas (\\frac, \\sqrt, ^, _, \\cdot...), "
    "keep codes, source code and subscripts. "
    + NOTATION_RULES +
    "If the question depends on a picture, diagram or chart: put [FIGURE] on its own line and describe it. "
    "If there is code or SQL: copy it verbatim and keep line breaks. "
    "Only transcribe. Do not solve or comment."
)

FLOWCHART_VISION_PROMPT = """Role: Senior Computer Science & Logic Assessor.
Task: Analyze the flowchart/diagram question in the image and determine the correct answer.
Instructions:
 * Structural Parsing: Identify start/end nodes, decision diamonds (True/False or Yes/No branches), processing boxes, and arrow flow directions (including loops).
 * Dry-Run Execution Trace: Perform a step-by-step variable state trace following arrow connections from the Start node. Evaluate loop termination and branch conditions.
 * Option Selection: Match final variable state against options (A, B, C, D).
Output Format (STRICT JSON ONLY):
{"answer": "A/B/C/D", "explanation": "Trace summary under 25 words"}
If the question is not multiple choice, put the short answer in "answer". Keep math symbols and formulas unchanged."""

FAST_TEXT_PROMPT = """Solve the multiple-choice question below. Look twice at negations (NOT, EXCEPT, FALSE, KHÔNG, SAI).
The text was read from a screen by OCR and may contain small errors.
Output Format (STRICT JSON ONLY):
{"answer": "A/B/C/D", "explanation": "Reason under 25 words"}
If the question needs a picture, flowchart or diagram that is not in the text, answer {"answer": "CANNOT", "explanation": "needs image"}."""
