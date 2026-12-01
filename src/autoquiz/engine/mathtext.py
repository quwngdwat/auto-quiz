import functools
import re
import unicodedata

# ============================
# MATH TEXT (Unicode + LaTeX)
# math_key() and friends are used ONLY to compare texts. Displayed and copied answers are never rewritten.
# ============================
_LATEX_WORDS = (
    "alpha α beta β gamma γ delta δ epsilon ε varepsilon ε zeta ζ eta η theta θ vartheta θ iota ι kappa κ "
    "lambda λ mu μ nu ν xi ξ pi π rho ρ varrho ρ sigma σ tau τ upsilon υ phi φ varphi φ chi χ psi ψ omega ω "
    "Gamma Γ Delta Δ Theta Θ Lambda Λ Xi Ξ Pi Π Sigma Σ Upsilon Υ Phi Φ Psi Ψ Omega Ω "
    "le ≤ leq ≤ leqslant ≤ ge ≥ geq ≥ geqslant ≥ ne ≠ neq ≠ approx ≈ equiv ≡ sim ∼ "
    "times × cdot · div ÷ pm ± mp ∓ ast * star ⋆ circ ∘ bullet · oplus ⊕ otimes ⊗ "
    "infty ∞ sum Σ prod Π int ∫ oint ∮ partial ∂ nabla ∇ "
    "in ∈ notin ∉ ni ∋ subset ⊂ subseteq ⊆ supset ⊃ supseteq ⊇ cup ∪ cap ∩ setminus ∖ emptyset ∅ varnothing ∅ "
    "forall ∀ exists ∃ nexists ∄ neg ¬ lnot ¬ land ∧ wedge ∧ lor ∨ vee ∨ "
    "to → rightarrow → longrightarrow → leftarrow ← gets ← leftrightarrow ↔ mapsto ↦ "
    "Rightarrow ⇒ implies ⇒ Longrightarrow ⇒ Leftarrow ⇐ Leftrightarrow ⇔ iff ⇔ "
    "bowtie ⋈ Join ⋈ ltimes ⋉ rtimes ⋊ perp ⊥ bot ⊥ top ⊤ parallel ∥ mid | vert | Vert ‖ "
    "angle ∠ triangle △ ldots … cdots … dots … prime ' ell ℓ hbar ℏ degree °"
).split()

LATEX_SYMBOLS = dict(zip(_LATEX_WORDS[::2], _LATEX_WORDS[1::2], strict=True))

_LATEX_IGNORED = set("left right big Big bigg Bigg displaystyle textstyle limits nolimits quad qquad".split())

_LATEX_WRAPPERS = set(
    "text textrm textbf textit texttt mathrm mathbf mathit mathsf mathtt mathcal boldsymbol operatorname mbox boxed"
    .split()
)

_LATEX_FUNCS = set(
    "sin cos tan cot sec csc arcsin arccos arctan sinh cosh tanh log ln lg exp lim max min sup inf det dim ker "
    "gcd deg arg Pr mod".split()
)

_LATEX_ACCENTS = {
    "bar": "\u0304", "overline": "\u0304", "hat": "\u0302", "widehat": "\u0302", "tilde": "\u0303",
    "widetilde": "\u0303", "vec": "\u20d7", "overrightarrow": "\u20d7", "dot": "\u0307", "ddot": "\u0308",
}

_BLACKBOARD = {"R": "ℝ", "N": "ℕ", "Z": "ℤ", "Q": "ℚ", "C": "ℂ"}

_CHAR_MAP = str.maketrans({
    "−": "-", "‒": "-", "–": "-", "∗": "*", "⋅": "·", "∙": "·", "∑": "Σ", "∏": "Π", "ϵ": "ε", "ϕ": "φ",
    "ϑ": "θ", "µ": "μ", "⩽": "≤", "⩾": "≥", "′": "'", "’": "'", "‘": "'", "“": '"', "”": '"', "\u0305": "\u0304",
})

_SUP = "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ"

_SUB = "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₙᵢⱼₓₖₘ"

_SUP_MAP = str.maketrans(_SUP, "0123456789+-=()ni")

_SUB_MAP = str.maketrans(_SUB, "0123456789+-=()nijxkm")

_LATEX_CMD = re.compile(r"\\([A-Za-z]+)")

_LATEXY = re.compile(r"\\[A-Za-z]{2,}|\^|_\{|^[\^_]\w{1,3}$")

# what must match exactly before two texts can be "the same": numbers, operators, Greek, lone letters, accents
_SIGNIFICANT = re.compile(
    r"\d+(?:[.,]\d+)?|[Α-ω]|[\[\]{}⟨⟩]|(?<![^\W\d_])[IVX]{2,}(?![^\W\d_])|(?<![^\W\d_])[A-Za-z](?![^\W\d_])|[\u0300-\u036f\u20d7]|"
    r"[=<>≤≥≠≈≡∼+\-*/×÷·±∓^!~&|%°'√∛∜∫∮∂∇∞∈∉∋⊂⊆⊃⊇∪∩∖∅∀∃∄¬∧∨→←↔↦⇒⇐⇔⋈⋉⋊⊥⊤∥‖∘⊕⊗⋆ℝℕℤℚℂ]"
)

_TITLE_WORD = re.compile(r"(?<![\\\w])[A-Za-zÀ-ÖØ-öø-ɏḀ-ỿ]{2,}(?!\w)")

def clean_display_text(s):
    """Keep LaTeX/Unicode characters, only light cleanup."""
    s = (s or "").strip()
    return s

def strip_markdown(line):
    """Remove bold/italic/code wrappers without eating real symbols (A*, *p, x**2)."""
    line = (line or "").strip()
    line = re.sub(r"^\*\*([^*]{1,20}?)\*\*(?=\s|$)", r"\1", line)  # "**3)** x", "**Answer:** x"
    while True:
        m = re.fullmatch(
            r"\*\*(?=\S)((?:(?!\*\*).)+)(?<=\S)\*\*|`([^`]+)`|\*(?=[^\s*])([^*]+)(?<=[^\s*])\*", line
        )
        if not m:
            return line
        line = next(g for g in m.groups() if g is not None).strip()

def join_math_lines(text, max_lines=12):
    """Put each multi-line formula ($$, \\[ \\], \\begin..\\end), and a bare 'n)' with its formula, on ONE line."""
    def count(pattern, part):
        return len(re.findall(pattern, part))

    def still_open(part):
        return (
            count(r"(?<!\\)\$\$", part) % 2 == 1
            or count(r"(?<!\\)\\\[", part) > count(r"(?<!\\)\\\]", part)
            or count(r"\\begin\{", part) > count(r"\\end\{", part)
        )

    lines = (text or "").splitlines()
    out, i = [], 0
    while i < len(lines):
        cur = lines[i]
        i += 1
        if re.fullmatch(r"\s*(?:\*\*)?\(?[1-6A-F][\)\.:](?:\*\*)?\s*", cur):
            j = i
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and not re.match(r"\s*(?:\*\*)?\(?[1-6A-F][\)\.:](?:\s|\*|$)", lines[j]):
                cur, i = f"{cur.rstrip()} {lines[j].strip()}", j + 1
        if still_open(cur):
            joined, j = cur, i
            while j < len(lines) and j - i < max_lines and still_open(joined):
                joined = f"{joined} {lines[j].strip()}"
                j += 1
            if not still_open(joined):  # a stray "$$" that never closes is left alone
                cur, i = joined, j
        out.append(cur)
    return "\n".join(out)

def _read_arg(s, i):
    """LaTeX argument at s[i]: a {balanced group}, a \\command or one character -> (argument, next index)."""
    while i < len(s) and s[i] == " ":
        i += 1
    if i >= len(s):
        return "", i
    if s[i] == "{":
        depth = 0
        for j in range(i, len(s)):
            if s[j] in "{}" and s[j - 1:j] != "\\":
                depth += 1 if s[j] == "{" else -1
                if depth == 0:
                    return s[i + 1:j], j + 1
        return s[i + 1:], len(s)
    m = _LATEX_CMD.match(s, i)
    return (m.group(), m.end()) if m else (s[i], i + 1)

def _latex(s):
    """Rewrite LaTeX commands to one Unicode / plain spelling."""
    out, i = [], 0
    while i < len(s):
        c = s[i]
        if c in "^_" and s[i + 1:i + 2] == "{":
            arg, i = _read_arg(s, i + 1)
            a = _latex(arg).strip()
            out.append(c + (a if len(a) == 1 else f"({a})"))  # x^{2y} stays different from x^{2}y
            continue
        if c != "\\":
            out.append(c)
            i += 1
            continue
        m = _LATEX_CMD.match(s, i)
        if not m:
            nxt = s[i + 1:i + 2]
            if nxt and nxt in "{}%$#&_":
                out.append(nxt)
            elif nxt and nxt in ",;:! ":
                out.append(" ")
            else:
                out.append("\\" + nxt)
            i += 2
            continue
        name, i = m.group(1), m.end()
        if name in LATEX_SYMBOLS:
            out.append(LATEX_SYMBOLS[name])
        elif name in _LATEX_IGNORED:
            out.append(" ")
        elif name in _LATEX_FUNCS:
            out.append(name)
        elif name in _LATEX_WRAPPERS:
            arg, i = _read_arg(s, i)
            out.append(_latex(arg))
        elif name == "mathbb":
            arg, i = _read_arg(s, i)
            out.append(_BLACKBOARD.get(arg, arg))
        elif name in _LATEX_ACCENTS:
            arg, i = _read_arg(s, i)
            a = _latex(arg).strip()
            out.append(a + _LATEX_ACCENTS[name] if len(a) == 1 else f"{_LATEX_ACCENTS[name]}({a})")
        elif name in ("frac", "dfrac", "tfrac", "cfrac"):
            num, i = _read_arg(s, i)
            den, i = _read_arg(s, i)
            n, d = _latex(num).strip(), _latex(den).strip()
            n = n if re.fullmatch(r"-?[\w.^]+", n) else f"({n})"
            d = d if re.fullmatch(r"(?:\d+(?:\.\d+)?|[^\W\d_])(?:\^\w+)?", d) else f"({d})"
            frac = f"{n}/{d}"
            before = "".join(out)[-1:]
            if before.isalnum() or before == "/" or s[i:].lstrip().startswith("^"):
                frac = f"({frac})"  # mixed number 2\frac13 is not 21/3
            out.append(frac)
        elif name == "binom":
            top, i = _read_arg(s, i)
            low, i = _read_arg(s, i)
            out.append(f"binom({_latex(top)},{_latex(low)})")
        elif name == "sqrt":
            degree = None
            opt = re.match(r"\s*\[([^\]]*)\]", s[i:])
            if opt:
                degree, i = opt.group(1).strip(), i + opt.end()
            arg, i = _read_arg(s, i)
            a = _latex(arg).strip()
            a = a if re.fullmatch(r"\d+|\S", a) else f"({a})"
            out.append(({None: "√", "2": "√", "3": "∛", "4": "∜"}.get(degree) or f"root[{degree}]") + a)
        else:
            out.append("\\" + name)  # unknown (also "\n" in code): keep as written
    return "".join(out)

def _strip_math_delims(s):
    """Drop $..$, $$..$$, \\(..\\), \\[..\\] around formulas, but keep PHP/shell '$x' and regex '\\['."""
    s = re.sub(r"\$\$(.+?)\$\$", r"\1", s.strip(), flags=re.S)

    def bracketed(m):
        whole = m.start() == 0 and m.end() == len(m.string)
        return m.group(1) if whole or _LATEXY.search(m.group(1)) else m.group(0)

    s = re.sub(r"\\\((.+?)\\\)", bracketed, s, flags=re.S)
    s = re.sub(r"\\\[(.+?)\\\]", bracketed, s, flags=re.S)

    def inline(m):
        body = m.group(1)
        before = m.string[max(0, m.start() - 1):m.start()]
        after = m.string[m.end():m.end() + 1]
        tight = body == body.strip() and not (before.isalnum() or after.isalnum())
        return body if tight or _LATEXY.search(body) else m.group(0)

    return re.sub(r"(?<![\\$])\$(?!\$)([^$]+?)(?<![\\$])\$(?!\$)", inline, s)

def _compat_char(m):
    out = unicodedata.normalize("NFKC", m.group()).replace("⁄", "/")
    if "/" in out and m.string[max(0, m.start() - 1):m.start()].isdigit():
        return f"({out})"
    return out

@functools.lru_cache(maxsize=2048)
def math_key(s):
    """One canonical spelling, so "$\\frac{1}{2}$", "½" and "1/2" compare equal. Case is preserved."""
    s = unicodedata.normalize("NFC", s or "")  # composed vs decomposed Vietnamese
    s = _strip_math_delims(s)
    s = re.sub("[\U0001D400-\U0001D7FF¼-¾⅐-⅞]", _compat_char, s)  # 𝑥 -> x, ½ -> 1/2 (never touch ² here)
    s = s.translate(_CHAR_MAP)
    s = re.sub(f"[{_SUP}]+", lambda m: "^{" + m.group().translate(_SUP_MAP) + "}", s)
    s = re.sub(f"[{_SUB}]+", lambda m: "_{" + m.group().translate(_SUB_MAP) + "}", s)
    s = re.sub(r"\^\s*(?:\{\s*\\circ\s*\}|\\circ(?![A-Za-z]))", "°", s)
    s = s.replace("\\not\\in", "∉").replace("\\not=", "≠")
    s = _latex(s)
    for ascii_op, symbol in (("<=>", "⇔"), ("<->", "↔"), ("<=", "≤"), (">=", "≥"),
                             ("!=", "≠"), ("->", "→"), ("=>", "⇒")):
        s = s.replace(ascii_op, symbol)
    s = re.sub(r"([\^_])(-\d+|\d{2,})", r"\1(\2)", s)           # x^10 == x^{10}
    s = re.sub(r"([\^_])\((\w)\)", r"\1\2", s)                  # x^(2) == x^2
    s = re.sub(r"_\((\w+)\)", r"_\1", s)                         # σ_{age} == σ_age
    s = re.sub(r"([√∛∜])\((\d+|[^\W\d_])\)", r"\1\2", s)        # √(2) == √2
    s = re.sub(r"(?<![\w)\]}])\(([\w.^]+)\)/", r"\1/", s)       # (2x)/3 == 2x/3
    s = re.sub(r"/\((\d+|[^\W\d_](?:\^\w+)?)\)(?![\^!])", r"/\1", s)  # 1/(2) == 1/2
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s)).strip()

def _squash(s):
    return re.sub(r"\s+", "", s).rstrip(".;")

def norm_text(s):
    """Case-sensitive comparison form (Σ≠σ, O(n)≠o(n))."""
    return _squash(math_key(strip_markdown(clean_display_text(s))))

def signature(s):
    k = math_key(strip_markdown(s or "")).rstrip(".;")
    k = re.sub(r"(?<![\w\\])[Aa] (?=[a-zà-ỹ]{3,})", " ", k)  # the article in "a table" is not a variable
    k = re.sub(r"(?<=[^\W\d_]{2})[-'](?=[^\W\d_])", " ", k)  # hyphen / apostrophe inside a word
    return tuple(_SIGNIFICANT.findall(k))

def loose_key(s):
    """norm_text that also ignores letter case where case cannot change the meaning."""
    spaced = math_key(strip_markdown(clean_display_text(s)))
    if signature(s):
        spaced = _TITLE_WORD.sub(lambda m: m.group().lower() if m.group().istitle() else m.group(), spaced)
    else:
        spaced = spaced.casefold()
    return _squash(spaced)
