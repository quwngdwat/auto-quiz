import json
import re
from difflib import SequenceMatcher

from autoquiz.core.config import LETTER_TO_NUM
from autoquiz.engine.mathtext import (
    _read_arg,
    join_math_lines,
    loose_key,
    math_key,
    norm_text,
    signature,
    strip_markdown,
)

# Anchored at the START of a reply: a question or choice that merely contains "cannot" / "không thể" is not a refusal.
REFUSAL = re.compile(
    r"""^[\W_]*(?:
        cannot[\W_]*$ |
        (?:i['’]?m|i\s+am)\s+(?:sorry|unable|not\s+able) | sorry\b | unfortunately,?\s+i\b | as\s+an\s+ai\b |
        i\s+(?:cannot|can['’]t|can\s+not|don['’]t\s+see|do\s+not\s+see) |
        (?:unable|cannot|can['’]t)\s+(?:to\s+)?(?:determine|answer|see|read|view|solve|process|identify)\b |
        please\s+(?:provide|type|share|send|upload) |
        there\s+is\s+no\s+(?:question|image) | no\s+question\b |
        xin\s+lỗi | (?:tôi|mình)\s+không\s+(?:thể|thấy|xem|đọc) |
        không\s+thể\s+(?:xác\s+định|trả\s+lời|xem|đọc|giải) |
        vui\s+lòng\s+(?:cung\s+cấp|gửi|nhập) |
        không\s+(?:xem\s+được|có\s+nội\s+dung|có\s+câu\s+hỏi|thấy\s+câu\s+hỏi)
    )""",
    re.I | re.X,
)

# "3) x", "B. x", "(2) x" - but not "3.14", "-5", "D-latch" or "1 : 2"   (see match_head)
HEAD_RE = re.compile(
    r"^(?:[-•]\s+)?([\*\(\[#>\s]{0,3})([1-6A-Fa-f])(?:(\s*[\)\]]|\.(?=\s|$)|:(?=\s|$)|\s*-(?=\s))\s*(.*))?$"
)

# "Answer: B", "Đáp án đúng là 3" - uppercase only, and not the start of a formula such as 2^10 or C(5,2)
MARKED_RE = re.compile(
    r"(?i:đáp án|answer|option|choice|lựa chọn|position|number|vị trí)"
    r"(?i:\s+(?:đúng|chính xác|correct))?(?i:\s+(?:là|is))?(?i:\s+số)?"
    r"(?:\\\(|[\s:=\*\(\[\$\-]){0,4}([1-6A-F])"
    r"(?!\w|[.,]\d|[\(\[\^_!%°²³¹⁰⁴-⁹]|\s*[+*/=×·÷^<>≤≥]|\s*[-−]\s*[\d(])"
)

# a line that states the final answer: "ANSWER: 3) Tokyo", "Final answer: B", "Đáp án đúng là: C"
FINAL_RE = re.compile(
    r"^[>#\s\-•*]{0,4}(?:final\s+answer|answer|đáp\s+án(?:\s+(?:đúng|cuối\s+cùng))?)"
    r"(?:\s+(?:is|là))?\s*(?:\*\*)?\s*[:：]\s*(.*)$",
    re.I,
)

OPTION_RE = re.compile(r"^(?:Option\s*[1-6]|[1-6]\))")

ANS_SPLIT = re.compile(r"^(?:Option\s*)?([1-6])(?:\)\s*(.*))?$", re.S)

OPT_LINE = re.compile(r"^\s*([1-6])\s*(\)|[\.\:](?=\s))\s*(.+?)\s*$")
OPT_ALPHA_LINE = re.compile(r"^\s*([A-F])\s*(\)|[\.\:](?=\s))\s*(.+?)\s*$")

def is_refusal(text):
    return bool(REFUSAL.match((text or "").strip()))

def valid_answer(ans):
    return bool(ans) and not is_refusal((ans or "").strip())

def match_head(line):
    """HEAD_RE match, unless the line is really a formula ("a - b", "e - 1", "(a)^2")."""
    m = HEAD_RE.match(line)
    if not m or not m.group(3):
        return m
    sep, rest = m.group(3).strip(), m.group(4)
    if sep == "-" and not (rest[:1].isupper() and rest[1:2].isalpha()):
        return None
    if sep == "." and m.group(2).isalpha() and rest[:1].islower():
        return None
    after = line[m.end(3):m.end(3) + 1]
    if "(" in m.group(1) and sep == ")" and after and after in "^_+-*/=<>·×÷(":
        return None
    return m

def boxed_answer(text):
    """The content of the last \\boxed{...} that reasoning models like to end with."""
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    content = _read_arg(text, i + len("\\boxed"))[0].strip()
    content = re.sub(r"^\\(?:text|textbf|mathrm|mathbf)\{([^{}]*)\}$", r"\1", content)
    if re.fullmatch(r"\(?[A-F]\)?", content):
        return f"Option {LETTER_TO_NUM[content.strip('()')]}"
    m = match_head(content)
    if m and m.group(4):
        idx = m.group(2).upper()
        return f"{LETTER_TO_NUM.get(idx, idx)}) {m.group(4).strip()}"
    return content or None

def strip_thinking(text):
    """Drop reasoning blocks, also unclosed ones: reasoning is not the answer."""
    return re.sub(r"<think>.*?(?:</think>|\Z)", "", text or "", flags=re.S).split("</think>")[-1].strip()

JSON_ANSWER_KEYS = ("answer", "final_answer", "choice", "option", "selected", "result", "đáp án", "dap_an")
JSON_CHOICE_KEYS = ("choice", "option", "selected")
JSON_TEXT_KEYS = ("text", "option_text", "label", "content")


def extract_json_answer(text: str) -> str | None:
    """Regex-backed JSON fallback when an LLM wraps a JSON object in extra conversational text."""
    cleaned = strip_thinking(text)
    m = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not m:
        return None

    parsed_dicts: list[dict[object, object]] = []
    try:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict):
            parsed_dicts.append(obj)
    except ValueError:
        decoder = json.JSONDecoder()
        for start_m in re.finditer(r"\{", cleaned):
            try:
                obj, _ = decoder.raw_decode(cleaned, start_m.start())
                if isinstance(obj, dict):
                    parsed_dicts.append(obj)
            except ValueError:
                continue

    for obj in parsed_dicts:
        low = {str(k).strip().lower(): v for k, v in obj.items()}
        for key in JSON_ANSWER_KEYS:
            val = low.get(key)
            if val is None or isinstance(val, (bool, list, dict)):
                continue
            sval = str(int(val) if isinstance(val, float) and val.is_integer() else val).strip()
            if not sval:
                continue
            extra = next(
                (str(low[tk]).strip() for tk in JSON_TEXT_KEYS if low.get(tk) not in (None, "")),
                "",
            )
            if extra and re.fullmatch(r"[1-6A-Fa-f]", sval):
                idx = LETTER_TO_NUM.get(sval.upper(), sval)
                return f"{idx}) {extra}"
            if key in JSON_CHOICE_KEYS and re.fullmatch(r"[1-6A-Fa-f]", sval):
                return f"Option {LETTER_TO_NUM.get(sval.upper(), sval)}"
            return parse_answer(sval, _allow_json=False) or sval
    return None


def parse_answer(text, _allow_json: bool = True):
    t = join_math_lines(strip_thinking(text))
    lines = [strip_markdown(ln) for ln in t.splitlines() if not ln.strip().startswith("```")]
    lines = [ln for ln in lines if ln and ln not in ("**", "***", "---")]
    if not lines:
        return None
    # an explicit final-answer line wins over anything written before it
    finals = [(i, m.group(1)) for i, ln in enumerate(lines) if (m := FINAL_RE.match(ln))]
    if finals:
        i, stated = finals[-1]
        stated = strip_markdown(stated) or (lines[i + 1] if i + 1 < len(lines) else "")
        return parse_answer(stated, _allow_json=_allow_json) if stated else None
    if _allow_json:
        json_ans = extract_json_answer(t)
        if json_ans:
            return json_ans
    first = lines[0].strip()
    if len(lines) > 1 and re.search(r"(?i:answer|result|đáp án|kết quả|\bis|\blà)\s*:$", first):
        first = lines[1]  # "The result is:" followed by the formula
    if is_refusal(first):
        return first[:120]

    def numbered(m):
        idx = m.group(2).upper()
        if idx.isdigit() and not (m.group(3) or "").strip():
            return idx
        idx = LETTER_TO_NUM.get(idx, idx)
        rest = (m.group(4) or "").strip()
        return f"{idx}) {rest}" if rest else f"Option {idx}"

    # A reply that walks through the choices ("1) ... 2) ...") must not be read as "choice 1".
    heads = [(i, h) for i, ln in enumerate(lines) if (h := match_head(ln)) and h.group(4)]
    nums = [LETTER_TO_NUM.get(h.group(2).upper(), h.group(2)) for _i, h in heads]
    if nums[:2] == ["1", "2"]:  # the list starts the numbered lines, it does not follow an answer
        listed = [str(k) for k in range(1, len(nums))]
        if nums[:-1] == listed and nums[-1] in listed:  # one full list, then the chosen line again
            return numbered(heads[-1][1])
        for ln in reversed(lines[heads[0][0] + 1:]):
            said = None if match_head(ln) else MARKED_RE.search(ln)
            if said:
                return f"Option {LETTER_TO_NUM.get(said.group(1), said.group(1))}"
        return None  # it never says which one: no vote is better than a wrong vote

    m = match_head(first)
    if m:
        return numbered(m)
    lone = re.fullmatch(r"(?:\$|\\\()\s*([A-F])\s*(?:\$|\\\))\.?", first)  # "$B$"
    if lone:
        return f"Option {LETTER_TO_NUM[lone.group(1)]}"
    boxed = boxed_answer(t)
    if boxed:
        return boxed

    for ln in reversed(lines):
        m_line = match_head(ln)
        if m_line and m_line.group(4):
            return numbered(m_line)
        m2 = MARKED_RE.search(ln)
        if m2:
            idx = LETTER_TO_NUM.get(m2.group(1), m2.group(1))
            return f"Option {idx}"
    free = re.sub(r"^(?:answer|đáp án)\s*[:\-]\s*", "", first, flags=re.I)
    return free if len(free) <= 600 else free[:600] + "…"  # a cut formula is useless

def answer_key(ans):
    m = re.match(r"^(?:Option\s*)?([1-6])(?:\)|$)", ans or "")
    if m:
        return m.group(1)
    return loose_key(ans)

def parse_options(transcript):
    """Return the choices: the LAST consecutive 1, 2, 3... run, preferring the 'n)' style.
    Falls back to consecutive A, B, C... runs if no numeric run is found."""
    lines = join_math_lines(transcript).splitlines()

    def scan(pattern, to_num):
        runs, cur, sep = [], {}, ""

        def close():
            if len(cur) >= 2:
                runs.append((sep, cur))

        for line in lines:
            m = pattern.match(strip_markdown(line))
            if not m:
                continue
            n, text = to_num(m.group(1)), m.group(3).strip()
            if n == 1:
                close()
                cur, sep = {1: text}, m.group(2)
            elif cur and n == len(cur) + 1 and m.group(2) == sep:
                cur[n] = text
        close()
        return runs

    runs = scan(OPT_LINE, int) or scan(OPT_ALPHA_LINE, lambda c: int(LETTER_TO_NUM[c]))
    if not runs:
        return {}
    paren = [r for r in runs if r[0] == ")"]
    return (paren or runs)[-1][1]

def _list_ids(s):
    """'{SV01, SV02}' -> [1, 2]. Only for real lists of IDs, never for single values like 2.5 or x^2+1."""
    s = (s or "").strip()
    if s[:1] in ("(", "[") or s[-1:] in (")", "]"):  # (0,1) and [0,1] are intervals, not ID lists
        return None
    items = [x.strip() for x in re.split(r"[,;]", s.strip("{} ")) if x.strip()]
    if len(items) < 2:
        return None
    ms = [re.fullmatch(r"(?:[^\W\d_]+[_\-]?)?(\d+)", x) for x in items]
    return [int(m.group(1)) for m in ms] if all(ms) else None

def similarity_score(content, opt_text):
    t1, t2 = norm_text(content), norm_text(opt_text)
    if not t1 or not t2:
        return 0.0
    if t1 == t2:
        return 1.0
    f1, f2 = t1.casefold(), t2.casefold()
    ratio = 0.97 if f1 == f2 else SequenceMatcher(None, f1, f2).ratio()
    ids = _list_ids(math_key(content))
    if ids and ids == _list_ids(math_key(opt_text)):
        return max(ratio, 0.92)
    if signature(content) != signature(opt_text):
        return min(ratio, 0.89)  # looks alike but a number, operator or symbol differs
    return ratio

def resolve_answer(ans, opts):
    """-> (choice number or None, choice text, number_was_corrected)"""
    def matching(text):
        for key in (norm_text, loose_key):  # case-sensitive first
            want = key(text)
            hits = [i for i, t in (opts or {}).items() if want and key(t) == want]
            if hits:
                return hits
        return []

    m = ANS_SPLIT.match(ans or "")
    if not m:
        # free text ("Tokyo", "$\frac12$") that is literally one of the choices votes for that choice
        hits = matching(ans)
        if len(hits) == 1:
            return hits[0], opts[hits[0]], False
        return None, ans, False
    idx = int(m.group(1))
    content = (m.group(2) or "").strip()
    explicit = (ans or "").lstrip().startswith("Option") or ")" in (ans or "")[:6]
    if not opts:
        if not explicit:
            return None, ans, False
        return idx, content, False
    if not content:
        if not explicit and idx not in opts:
            hits = matching(ans)
            if len(hits) == 1:
                return hits[0], opts[hits[0]], False
            return None, ans, False
        return idx, opts.get(idx, ""), False
    exact = matching(content)
    if exact:
        pick = idx if idx in exact else exact[0]
        return pick, opts[pick], pick != idx
    # Fuzzy: never move a vote to a choice whose numbers/operators/symbols differ.
    sig, ids = signature(content), _list_ids(math_key(content))
    scores = {
        i: similarity_score(content, t) for i, t in opts.items()
        if signature(t) == sig or (ids and ids == _list_ids(math_key(t)))
    }
    best = max(scores.values(), default=0.0)
    if best < 0.72:
        return idx, content, False
    near = [i for i, v in scores.items() if v >= best - 0.02]
    pick = idx if idx in near else max(near, key=lambda i: scores[i])
    return pick, opts[pick], pick != idx

def vote_key(ans, opts):
    idx = resolve_answer(ans, opts)[0]
    return str(idx) if idx is not None else answer_key(ans)

def same_answer(a, b):
    if not a or not b:
        return False
    ma, mb = ANS_SPLIT.match(a), ANS_SPLIT.match(b)
    ca = (ma.group(2) or "").strip() if ma else ""
    cb = (mb.group(2) or "").strip() if mb else ""
    if ca and cb:
        if loose_key(ca) == loose_key(cb):
            return True
        ids = _list_ids(math_key(ca))
        if ids and ids == _list_ids(math_key(cb)):
            return True
        return signature(ca) == signature(cb) and similarity_score(ca, cb) >= 0.9
    return answer_key(a) == answer_key(b)
