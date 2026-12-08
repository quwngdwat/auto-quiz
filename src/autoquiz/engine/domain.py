"""Keyword domain classifier: cheap, offline, no model call. Returns UNKNOWN rather than guessing."""

import re

UNKNOWN = "unknown"

_KEYWORDS: dict[str, tuple[str, ...]] = {
    "mathematics": (
        r"derivative",
        r"integral",
        r"\bsolve\b",
        r"equation",
        r"probability",
        r"matrix",
        r"triangle",
        r"\bprime\b",
        r"\d\s*[×x*/+^-]\s*\d",
        r"\bx\^\d",
        r"logarithm",
        r"\blog\b",
        r"factorial",
        r"sqrt|square root",
        r"angle",
        r"đạo hàm",
        r"tích phân",
        r"xác suất",
        r"phương trình",
        r"ma trận",
    ),
    "database": (
        r"\bsql\b",
        r"\bselect\b",
        r"relational",
        r"normal form",
        r"\bjoin\b",
        r"primary key",
        r"foreign key",
        r"\btable\b",
        r"\bquery\b",
        r"\bindex\b",
        r"transaction",
        r"\bacid\b",
        r"group by",
        r"cơ sở dữ liệu",
        r"khóa chính",
    ),
    "networking": (
        r"\bhttp",
        r"\btcp\b",
        r"\budp\b",
        r"\bip\b",
        r"ipv[46]",
        r"\bdns\b",
        r"\bdhcp\b",
        r"protocol",
        r"\bport\b",
        r"router",
        r"subnet",
        r"\bssh\b",
        r"\btls\b",
        r"\bssl\b",
        r"\blan\b",
        r"\bwan\b",
        r"mạng",
        r"giao thức",
    ),
    "programming": (
        r"\bpython\b",
        r"\bjava\b",
        r"\bc\+\+",
        r"javascript",
        r"\bcode\b",
        r"algorithm",
        r"data structure",
        r"\bstack\b",
        r"\bqueue\b",
        r"complexity",
        r"\bloop\b",
        r"\bfunction\b",
        r"recursion",
        r"hexadecimal",
        r"\bbinary\b",
        r"operating system",
        r"compiler",
        r"lập trình",
        r"thuật toán",
        r"//|\blen\(|\bprint\(",
    ),
    "general_knowledge": (
        r"chemical",
        r"\bsi unit\b",
        r"capital of",
        r"\bplanet\b",
        r"\bwho\b",
        r"\batom",
        r"\bparticle\b",
        r"\bperiodic\b",
        r"\bwavelength\b",
        r"\bspeed of light\b",
        r"\bdna\b",
        r"\bcell\b",
    ),
}
_COMPILED = {d: [re.compile(p, re.IGNORECASE) for p in pats] for d, pats in _KEYWORDS.items()}


def classify_domain(text: str) -> str:
    """Domain with the most keyword hits; a tie for first place or no hit gives UNKNOWN (the caller falls back to global skill)."""
    scores = sorted(((sum(1 for rx in rxs if rx.search(text)), d) for d, rxs in _COMPILED.items()), reverse=True)
    if scores[0][0] == 0 or (len(scores) > 1 and scores[0][0] == scores[1][0]):
        return UNKNOWN
    return scores[0][1]
