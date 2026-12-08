"""Build the versioned Benchmark V2 dataset (migrated v1 + curated verified text + rendered images)."""

import json
import random
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from benchmarks.dataset import dataset_sha256, stratified_split, validate_dataset
from benchmarks.schemas.question import LETTER_KEYS, Question

OUT_DIR = Path("benchmarks/datasets/v2")

# Preserved 60 legacy Benchmark v1 questions (independent of legacy benchmarks/dataset.jsonl file)
_LEGACY_V1_ROWS: list[tuple[str, str, str, str, list[str], int]] = [
    ("q001", "validation", "math", "What is 17 × 6?", ["102", "96", "112", "108"], 1),
    ("q002", "test", "math", "What is the derivative of x^3?", ["x^4/4", "x^2", "3x", "3x^2"], 4),
    ("q003", "validation", "math", "What is √144?", ["12", "14", "11", "16"], 1),
    ("q004", "test", "math", "What is 2^10?", ["512", "1024", "2048", "1000"], 2),
    (
        "q005",
        "validation",
        "math",
        "How many degrees are the interior angles of a triangle in total (Euclidean plane)?",
        ["180", "360", "270", "90"],
        1,
    ),
    ("q006", "test", "math", "Solve 3x + 5 = 20.", ["x = 5", "x = 3", "x = 15", "x = 25/3"], 1),
    ("q007", "validation", "math", "What is the integral of 2x dx?", ["2x^2 + C", "2 + C", "x + C", "x^2 + C"], 4),
    ("q008", "test", "math", "Which of these numbers is prime?", ["97", "91", "57", "51"], 1),
    ("q009", "validation", "math", "What is 15% of 200?", ["300", "30", "15", "35"], 2),
    ("q010", "test", "math", "What is the value of log10(1000)?", ["100", "10", "3", "2"], 3),
    ("q011", "validation", "math", "What is 5! (5 factorial)?", ["120", "25", "720", "60"], 1),
    ("q012", "test", "math", "A fair six-sided die is rolled once. What is the probability of an even number?", ["1/3", "2/3", "1/6", "1/2"], 4),
    ("q013", "validation", "cs", "What is the decimal value of binary 1011?", ["7", "13", "9", "11"], 4),
    (
        "q014",
        "test",
        "cs",
        "Worst-case time complexity of binary search on a sorted array of n items?",
        ["O(n)", "O(1)", "O(log n)", "O(n log n)"],
        3,
    ),
    ("q015", "validation", "cs", "Which data structure is First-In, First-Out?", ["Set", "Stack", "Tree", "Queue"], 4),
    ("q016", "test", "cs", "Which HTTP status code means Not Found?", ["500", "404", "301", "200"], 2),
    ("q017", "validation", "cs", "Which SQL clause filters rows before grouping?", ["WHERE", "LIMIT", "ORDER BY", "HAVING"], 1),
    ("q018", "test", "cs", "In relational algebra, which operator performs selection?", ["σ", "∪", "⋈", "π"], 1),
    ("q019", "validation", "cs", "In relational algebra, which operator performs projection?", ["π", "σ", "⋈", "−"], 1),
    ("q020", "test", "cs", "Which of these is NOT an operating system?", ["macOS", "Python", "Linux", "Windows"], 2),
    ("q021", "validation", "cs", "How many bits are in one byte?", ["4", "8", "16", "32"], 2),
    (
        "q022",
        "test",
        "cs",
        "Which sorting algorithm has O(n log n) worst-case time?",
        ["Merge sort", "Insertion sort", "Bubble sort", "Quicksort"],
        1,
    ),
    ("q023", "validation", "cs", "What does 7 // 2 evaluate to in Python 3?", ["4", "1", "3.5", "3"], 4),
    ("q024", "test", "cs", "Which keyword defines a function in Python?", ["def", "lambda_def", "function", "func"], 1),
    ("q025", "validation", "science", "What is the chemical symbol for sodium?", ["Sd", "Na", "So", "S"], 2),
    ("q026", "test", "science", "What is the SI unit of force?", ["pascal", "newton", "watt", "joule"], 2),
    (
        "q027",
        "validation",
        "science",
        "Which gas do plants mainly absorb for photosynthesis?",
        ["Oxygen", "Nitrogen", "Carbon dioxide", "Hydrogen"],
        3,
    ),
    (
        "q028",
        "test",
        "science",
        "Which organelle is the main site of ATP production in animal cells?",
        ["Nucleus", "Ribosome", "Golgi apparatus", "Mitochondrion"],
        4,
    ),
    ("q029", "validation", "science", "What is the atomic number of carbon?", ["12", "6", "8", "14"], 2),
    ("q030", "test", "science", "What is the chemical formula of water?", ["H2O", "H2O2", "OH2O", "HO"], 1),
    ("q031", "validation", "science", "Which planet is closest to the Sun?", ["Mars", "Venus", "Earth", "Mercury"], 4),
    ("q032", "test", "science", "What is the SI unit of electrical resistance?", ["ohm", "coulomb", "ampere", "volt"], 1),
    ("q033", "validation", "science", "What is the pH of a neutral solution at 25 °C?", ["10", "0", "7", "14"], 3),
    ("q034", "test", "science", "Which particle carries a negative charge?", ["Proton", "Neutron", "Electron", "Photon"], 3),
    ("q035", "validation", "science", "A body moves 100 m in 20 s at constant speed. What is its speed?", ["2 m/s", "5 m/s", "4 m/s", "20 m/s"], 2),
    (
        "q036",
        "test",
        "science",
        "Which blood cells carry most of the oxygen?",
        ["Plasma cells", "White blood cells", "Platelets", "Red blood cells"],
        4,
    ),
    ("q037", "validation", "geography", "What is the capital of Japan?", ["Nara", "Osaka", "Tokyo", "Kyoto"], 3),
    ("q038", "test", "geography", "What is the capital of Australia?", ["Melbourne", "Perth", "Canberra", "Sydney"], 3),
    ("q039", "validation", "geography", "Which is the largest ocean?", ["Arctic", "Indian", "Pacific", "Atlantic"], 3),
    ("q040", "test", "geography", "On which continent is Egypt mostly located?", ["Asia", "Europe", "Africa", "South America"], 3),
    ("q041", "validation", "history", "In which year did the Second World War end?", ["1939", "1945", "1950", "1918"], 2),
    ("q042", "test", "history", "In which year did people first walk on the Moon?", ["1961", "1969", "1972", "1957"], 2),
    ("q043", "validation", "vietnamese", "Thủ đô của Việt Nam là thành phố nào?", ["Huế", "Đà Nẵng", "Hà Nội", "Cần Thơ"], 3),
    ("q044", "test", "vietnamese", "Số nào sau đây KHÔNG phải là số chẵn?", ["4", "10", "35", "28"], 3),
    ("q045", "validation", "vietnamese", "Một hình vuông cạnh 6 cm có diện tích bằng bao nhiêu?", ["12 cm²", "24 cm²", "36 cm²", "30 cm²"], 3),
    ("q046", "test", "vietnamese", "Nghiệm của phương trình x − 7 = 0 là gì?", ["x = −7", "x = 7", "x = 1/7", "x = 0"], 2),
    ("q047", "validation", "vietnamese", "Trong các số sau, số nào NHỎ nhất?", ["2", "−3", "0", "1"], 2),
    ("q048", "test", "vietnamese", "Một giờ có bao nhiêu giây?", ["3600", "60", "600", "360"], 1),
    (
        "q049",
        "validation",
        "logic",
        "If all A are B and all B are C, which statement must be true?",
        ["All C are A", "Some C are not B", "All A are C", "No A is C"],
        3,
    ),
    ("q050", "test", "logic", "What is the next number: 2, 4, 8, 16, ...?", ["24", "20", "18", "32"], 4),
    ("q051", "validation", "logic", "Which is the negation of 'p AND q'?", ["p OR q", "(NOT p) AND (NOT q)", "NOT p", "(NOT p) OR (NOT q)"], 4),
    ("q052", "test", "logic", "What is the next number: 1, 1, 2, 3, 5, ...?", ["6", "8", "9", "7"], 2),
    ("q053", "validation", "math", "What is the area of a circle with radius r?", ["4πr^2", "πr^2", "2πr", "πr"], 2),
    ("q054", "validation", "math", "What is the sum of the integers from 1 to 100?", ["5000", "5100", "5050", "10100"], 3),
    ("q055", "validation", "math", "What is the slope of the line y = −4x + 9?", ["9", "−9", "4", "−4"], 4),
    ("q056", "test", "math", "What is 3/4 + 1/8?", ["4/12", "5/8", "1/2", "7/8"], 4),
    ("q057", "validation", "cs", "Which protocol is commonly used to securely access a remote shell?", ["SSH", "SMTP", "Telnet", "FTP"], 1),
    (
        "q058",
        "test",
        "cs",
        "What does CPU stand for?",
        ["Central Program Utility", "Central Processing Unit", "Computer Power Unit", "Core Processing Usage"],
        2,
    ),
    ("q059", "validation", "cs", "Which normal form removes transitive dependencies on a key?", ["3NF", "None", "2NF", "1NF"], 1),
    ("q060", "test", "cs", "What is the hexadecimal form of decimal 255?", ["100", "EF", "F0", "FF"], 4),
]

# Map legacy v1 IDs to V2 categories accurately
_LEGACY_CS_CATEGORY = {
    "q013": ("programming", "easy", "1011 in binary is 8 + 0 + 2 + 1 = 11."),
    "q014": ("programming", "easy", "Binary search halves the remaining range each step: O(log n)."),
    "q015": ("programming", "easy", "A queue dequeues items in First-In, First-Out order."),
    "q016": ("networking", "easy", "HTTP 404 indicates the requested resource was not found."),
    "q017": ("database", "easy", "WHERE filters individual rows before GROUP BY aggregation."),
    "q018": ("database", "medium", "Sigma (σ) denotes selection in relational algebra."),
    "q019": ("database", "medium", "Pi (π) denotes projection in relational algebra."),
    "q020": ("programming", "easy", "Python is a programming language, not an operating system."),
    "q021": ("programming", "easy", "One byte consists of 8 bits."),
    "q022": ("programming", "medium", "Merge sort guarantees O(n log n) in the worst case; Quicksort is O(n^2)."),
    "q023": ("programming", "easy", "// performs floor integer division in Python 3: 7 // 2 == 3."),
    "q024": ("programming", "easy", "The def keyword defines a Python function."),
    "q057": ("networking", "easy", "SSH provides encrypted remote shell access."),
    "q058": ("programming", "easy", "CPU stands for Central Processing Unit."),
    "q059": ("database", "medium", "3NF eliminates transitive dependencies of non-key attributes on candidate keys."),
    "q060": ("programming", "easy", "255 = 15 * 16 + 15 = FF in hexadecimal."),
}


def _mc(
    qid: str,
    category: str,
    difficulty: str,
    question: str,
    opts: list[str],
    ans_idx: int,
    explanation: str,
    language: str = "en",
) -> Question:
    opt_map = {LETTER_KEYS[i]: val for i, val in enumerate(opts)}
    return Question(
        id=qid,
        category=category,
        difficulty=difficulty,
        question_type="multiple_choice",
        question=question,
        options=opt_map,
        correct_answer=LETTER_KEYS[ans_idx - 1],
        explanation=explanation,
        split="train",
        metadata={"language": language, "source": "curated_verified", "verified": True},
    )


def _open_q(
    qid: str,
    category: str,
    difficulty: str,
    question: str,
    answer: str,
    explanation: str,
) -> Question:
    return Question(
        id=qid,
        category=category,
        difficulty=difficulty,
        question_type="open",
        question=question,
        options=None,
        correct_answer=answer,
        explanation=explanation,
        split="train",
        metadata={"language": "en", "source": "curated_verified", "verified": True},
    )


def _migrate_v1() -> list[Question]:
    migrated: list[Question] = []
    for idx, (leg_id, leg_split, subj, qtext, opt_list, ans_num) in enumerate(_LEGACY_V1_ROWS, 1):
        qid = f"v1_{leg_id}"
        if subj == "math":
            cat, diff, exp = "mathematics", "easy" if idx <= 6 else "medium", "Migrated from Benchmark v1."
        elif subj == "cs":
            cat, diff, exp = _LEGACY_CS_CATEGORY[leg_id]
        else:
            cat, diff, exp = "general_knowledge", "easy", f"Migrated from Benchmark v1 ({subj})."
        opts = {LETTER_KEYS[i]: val for i, val in enumerate(opt_list)}
        migrated.append(
            Question(
                id=qid,
                category=cat,
                difficulty=diff,
                question_type="multiple_choice",
                question=qtext,
                options=opts,
                correct_answer=LETTER_KEYS[int(ans_num) - 1],
                explanation=exp,
                split="train",
                metadata={
                    "language": "vi" if subj == "vietnamese" else "en",
                    "source": "migrated_v1",
                    "legacy_id": leg_id,
                    "legacy_split": leg_split,
                    "verified": True,
                },
            )
        )
    return migrated


def _extra_text_questions() -> list[Question]:
    """Curated, independently verified questions across all 5 text categories."""
    items: list[Question] = [
        # --- Mathematics (22 more -> 36 total) ---
        _mc(
            "math_001",
            "mathematics",
            "easy",
            "What is the greatest common divisor (GCD) of 48 and 18?",
            ["3", "6", "12", "9"],
            2,
            "48 = 2*18 + 12, 18 = 1*12 + 6, 12 = 2*6 + 0.",
        ),
        _mc(
            "math_002",
            "mathematics",
            "easy",
            "What is the least common multiple (LCM) of 12 and 15?",
            ["30", "45", "60", "180"],
            3,
            "12 = 2^2*3 and 15 = 3*5, so LCM = 2^2*3*5 = 60.",
        ),
        _mc(
            "math_003",
            "mathematics",
            "medium",
            "What is the determinant of the 2x2 matrix [[4, 3], [2, 5]]?",
            ["14", "26", "10", "-14"],
            1,
            "det = 4*5 - 3*2 = 20 - 6 = 14.",
        ),
        _mc(
            "math_004",
            "mathematics",
            "medium",
            "How many subsets does a set with 5 elements have?",
            ["10", "25", "32", "64"],
            3,
            "A set of size n has 2^n subsets; 2^5 = 32.",
        ),
        _mc("math_005", "mathematics", "medium", "What is C(6, 2) (6 choose 2)?", ["12", "15", "30", "36"], 2, "6! / (2! * 4!) = (6 * 5) / 2 = 15."),
        _mc("math_006", "mathematics", "medium", "If log2(x) = 5, what is x?", ["10", "25", "32", "64"], 3, "2^5 = 32."),
        _mc(
            "math_007",
            "mathematics",
            "medium",
            "What is the sum of the geometric series 1 + 1/2 + 1/4 + 1/8 + ...?",
            ["1", "3/2", "2", "4"],
            3,
            "a / (1 - r) = 1 / (1 - 1/2) = 2.",
        ),
        _mc(
            "math_008",
            "mathematics",
            "medium",
            "What is the derivative of sin(3x) with respect to x?",
            ["cos(3x)", "3 cos(3x)", "-3 cos(3x)", "3 sin(3x)"],
            2,
            "By the chain rule, d/dx sin(3x) = 3 cos(3x).",
        ),
        _mc(
            "math_009",
            "mathematics",
            "hard",
            "What is the limit as x -> 0 of sin(x) / x?",
            ["0", "1", "Infinity", "Does not exist"],
            2,
            "Standard trigonometric limit: lim_{x->0} sin(x)/x = 1.",
        ),
        _mc(
            "math_010",
            "mathematics",
            "hard",
            "What are the eigenvalues of [[3, 0], [0, -2]]?",
            ["3 and 2", "3 and -2", "0 and 1", "-3 and 2"],
            2,
            "Eigenvalues of a diagonal matrix are its diagonal entries.",
        ),
        _mc(
            "math_011",
            "mathematics",
            "hard",
            "For independent events A and B with P(A)=0.4 and P(B)=0.5, what is P(A ∪ B)?",
            ["0.9", "0.2", "0.7", "0.6"],
            3,
            "P(A ∪ B) = 0.4 + 0.5 - 0.4*0.5 = 0.7.",
        ),
        _mc(
            "math_012",
            "mathematics",
            "hard",
            "What is the derivative of ln(x^2 + 1)?",
            ["1/(x^2 + 1)", "2x/(x^2 + 1)", "2x ln(x)", "x/(x^2 + 1)"],
            2,
            "Chain rule gives (2x)/(x^2 + 1).",
        ),
        _mc(
            "math_013",
            "mathematics",
            "easy",
            "What is the median of the sorted list [3, 7, 9, 14, 21]?",
            ["7", "9", "10.8", "14"],
            2,
            "The middle (3rd of 5) element is 9.",
        ),
        _mc("math_014", "mathematics", "easy", "What is 12^2 - 8^2?", ["16", "40", "80", "100"], 3, "(12 - 8)(12 + 8) = 4 * 20 = 80."),
        _mc(
            "math_015",
            "mathematics",
            "medium",
            "What is the distance between points (1, 2) and (4, 6)?",
            ["3", "4", "5", "7"],
            3,
            "sqrt((4-1)^2 + (6-2)^2) = sqrt(9 + 16) = 5.",
        ),
        _mc(
            "math_016",
            "mathematics",
            "hard",
            "In modulo 7 arithmetic, what is 5 * 3 mod 7?",
            ["1", "2", "4", "6"],
            1,
            "5 * 3 = 15 = 2 * 7 + 1, so 1 mod 7.",
        ),
        _mc(
            "math_017",
            "mathematics",
            "hard",
            "What is the variance of a constant random variable X = 5?",
            ["5", "25", "1", "0"],
            4,
            "E[(X - E[X])^2] = E[(5 - 5)^2] = 0.",
        ),
        _mc(
            "math_018",
            "mathematics",
            "medium",
            "What is the sum of interior angles of a regular hexagon?",
            ["540 degrees", "720 degrees", "900 degrees", "1080 degrees"],
            2,
            "(6 - 2) * 180 = 720 degrees.",
        ),
        _open_q("math_019", "mathematics", "easy", "Evaluate 8 * 9 - 12.", "60", "72 - 12 = 60."),
        _open_q("math_020", "mathematics", "medium", "What is the remainder when 100 is divided by 7?", "2", "100 = 14 * 7 + 2."),
        _open_q("math_021", "mathematics", "hard", "How many permutations can be formed from the 4 distinct letters A, B, C, D?", "24", "4! = 24."),
        _open_q(
            "math_022",
            "mathematics",
            "hard",
            "What is the trace of the matrix [[7, 2, 1], [0, 4, 5], [3, 1, -2]]?",
            "9",
            "Trace is the sum of diagonal entries: 7 + 4 + (-2) = 9.",
        ),
        # --- Programming (25 more -> 36 total) ---
        _mc(
            "prog_001",
            "programming",
            "easy",
            "What is the output of len({1, 2, 2, 3}) in Python?",
            ["4", "3", "2", "1"],
            2,
            "Sets deduplicate elements, leaving {1, 2, 3} of length 3.",
        ),
        _mc(
            "prog_002",
            "programming",
            "easy",
            "Which data structure uses Last-In, First-Out (LIFO) ordering?",
            ["Queue", "Stack", "Hash Table", "Heap"],
            2,
            "A stack pushes and pops from the top (LIFO).",
        ),
        _mc(
            "prog_003",
            "programming",
            "easy",
            "In Python, what is the type of [1, 2, 3]?",
            ["tuple", "set", "list", "dict"],
            3,
            "Square brackets create a list.",
        ),
        _mc(
            "prog_004",
            "programming",
            "easy",
            "What does '2' + '3' evaluate to in Python?",
            ["5", "'5'", "'23'", "TypeError"],
            3,
            "String concatenation joins '2' and '3' into '23'.",
        ),
        _mc(
            "prog_005",
            "programming",
            "medium",
            "What is the average-case lookup time complexity in a hash table?",
            ["O(1)", "O(log n)", "O(n)", "O(n log n)"],
            1,
            "Hash tables offer O(1) expected lookup.",
        ),
        _mc(
            "prog_006",
            "programming",
            "medium",
            "Which traversal of a Binary Search Tree yields keys in sorted ascending order?",
            ["Preorder", "Inorder", "Postorder", "Level-order"],
            2,
            "Inorder visits left subtree, root, then right subtree.",
        ),
        _mc(
            "prog_007",
            "programming",
            "medium",
            "What is the output of [x*x for x in range(4)] in Python?",
            ["[1, 4, 9, 16]", "[0, 1, 4, 9]", "[0, 1, 4]", "[0, 2, 4, 6]"],
            2,
            "range(4) yields 0, 1, 2, 3 whose squares are 0, 1, 4, 9.",
        ),
        _mc(
            "prog_008",
            "programming",
            "medium",
            "Which HTTP method is defined as idempotent and used to replace a resource?",
            ["POST", "PUT", "PATCH", "CONNECT"],
            2,
            "PUT replaces the target resource and is idempotent.",
        ),
        _mc(
            "prog_009",
            "programming",
            "medium",
            "In Git, which command creates and switches to a new branch named 'feat'?",
            ["git branch feat", "git checkout -b feat", "git merge feat", "git rebase feat"],
            2,
            "git checkout -b feat (or git switch -c feat) creates and checks out the branch.",
        ),
        _mc(
            "prog_010",
            "programming",
            "medium",
            "What does the Python expression bool([]) evaluate to?",
            ["True", "False", "None", "Raises ValueError"],
            2,
            "Empty containers are falsy in Python.",
        ),
        _mc(
            "prog_011",
            "programming",
            "medium",
            "Which algorithm finds shortest paths in a graph with non-negative edge weights?",
            ["Kruskal's algorithm", "Dijkstra's algorithm", "Prim's algorithm", "Topological sort"],
            2,
            "Dijkstra's algorithm computes shortest paths with non-negative weights.",
        ),
        _mc(
            "prog_012",
            "programming",
            "hard",
            "What is the space complexity of recursive DFS on a graph with V vertices (excluding input graph)?",
            ["O(1)", "O(V)", "O(V^2)", "O(log log V)"],
            2,
            "Visited set and recursion stack take O(V) space.",
        ),
        _mc(
            "prog_013",
            "programming",
            "hard",
            "In Python, why should mutable objects like [] not be used as default function arguments?",
            [
                "SyntaxError is raised",
                "Defaults are evaluated once at function definition and shared across calls",
                "Lists cannot be passed to functions",
                "Python copies them deeply on every call",
            ],
            2,
            "Default argument values are bound once when def executes.",
        ),
        _mc(
            "prog_014",
            "programming",
            "hard",
            "What is the worst-case time complexity of inserting an element into a balanced AVL tree of n nodes?",
            ["O(1)", "O(log n)", "O(n)", "O(n log n)"],
            2,
            "AVL trees keep height O(log n), bounding insertion and rotations.",
        ),
        _mc(
            "prog_015",
            "programming",
            "hard",
            "Which concurrency issue occurs when two threads wait indefinitely for locks held by each other?",
            ["Race condition", "Deadlock", "Livelock", "Starvation"],
            2,
            "Circular lock waiting is deadlock.",
        ),
        _mc(
            "prog_016",
            "programming",
            "hard",
            "In IEEE 754 floating point, why can 0.1 + 0.2 != 0.3?",
            ["Python bugs", "0.1 and 0.2 have non-terminating binary representations", "Addition overflows 64 bits", "Floats truncate decimals"],
            2,
            "1/10 and 1/5 cannot be represented exactly in base 2.",
        ),
        _mc(
            "prog_017",
            "programming",
            "easy",
            "What is the index of the first element in a Python list?",
            ["1", "0", "-1", "None"],
            2,
            "Python uses 0-based indexing.",
        ),
        _mc(
            "prog_018",
            "programming",
            "medium",
            "Which Python keyword is used to define an anonymous inline function?",
            ["def", "fn", "lambda", "func"],
            3,
            "lambda creates anonymous single-expression functions.",
        ),
        _mc(
            "prog_019",
            "programming",
            "hard",
            "What is the height of a complete binary tree with 15 nodes (root at height 0)?",
            ["2", "3", "4", "5"],
            2,
            "Levels 0, 1, 2, 3 hold 1 + 2 + 4 + 8 = 15 nodes, so height is 3.",
        ),
        _mc(
            "prog_020",
            "programming",
            "medium",
            "Which sorting algorithm is NOT comparison-based?",
            ["Heap sort", "Merge sort", "Counting sort", "Insertion sort"],
            3,
            "Counting sort counts key frequencies rather than comparing pairs.",
        ),
        _mc(
            "prog_021",
            "programming",
            "hard",
            "In Python, what does functools.lru_cache require of cached function arguments?",
            ["They must be mutable", "They must be hashable", "They must be strings", "They must be integers"],
            2,
            "Arguments form dictionary cache keys, so they must be hashable.",
        ),
        _open_q("prog_022", "programming", "easy", "What does 2 ** 5 evaluate to in Python?", "32", "2 raised to the 5th power is 32."),
        _open_q("prog_023", "programming", "medium", "What is the output of 'abc'[::-1] in Python?", "cba", "Step -1 reverses the string."),
        _open_q("prog_024", "programming", "medium", "What is the result of sum([2, 4, 6, 8]) in Python?", "20", "2 + 4 + 6 + 8 = 20."),
        _open_q(
            "prog_025",
            "programming",
            "hard",
            "How many comparisons are needed in the worst case to find the maximum of n = 10 distinct numbers?",
            "9",
            "Each comparison eliminates 1 element; 9 comparisons leave the maximum.",
        ),
        # --- Database / SQL (32 more -> 36 total) ---
        _mc(
            "db_001",
            "database",
            "easy",
            "Which SQL keyword removes duplicate rows from a SELECT result?",
            ["UNIQUE", "DISTINCT", "GROUP", "ONLY"],
            2,
            "SELECT DISTINCT eliminates duplicate result rows.",
        ),
        _mc(
            "db_002",
            "database",
            "easy",
            "Which SQL clause filters grouped rows after GROUP BY?",
            ["WHERE", "HAVING", "ORDER BY", "LIMIT"],
            2,
            "HAVING filters groups created by GROUP BY.",
        ),
        _mc(
            "db_003",
            "database",
            "easy",
            "Which SQL statement adds new rows to a table?",
            ["UPDATE", "INSERT INTO", "ALTER TABLE", "CREATE"],
            2,
            "INSERT INTO inserts new records.",
        ),
        _mc(
            "db_004",
            "database",
            "easy",
            "Which constraint guarantees that every value in a column is non-null and unique?",
            ["FOREIGN KEY", "CHECK", "PRIMARY KEY", "DEFAULT"],
            3,
            "A PRIMARY KEY enforces uniqueness and NOT NULL.",
        ),
        _mc(
            "db_005",
            "database",
            "easy",
            "Which SQL aggregate function returns the number of matching rows?",
            ["SUM()", "COUNT()", "TOTAL()", "LEN()"],
            2,
            "COUNT() counts rows or non-null values.",
        ),
        _mc(
            "db_006",
            "database",
            "easy",
            "Which SQL keyword sorts query results in descending order?",
            ["ASC", "DOWN", "DESC", "REVERSE"],
            3,
            "ORDER BY col DESC sorts descending.",
        ),
        _mc(
            "db_007",
            "database",
            "easy",
            "What does DDL stand for in SQL?",
            ["Data Definition Language", "Data Deletion Log", "Database Driver Layer", "Direct Data Link"],
            1,
            "DDL (CREATE, ALTER, DROP) defines schema structures.",
        ),
        _mc(
            "db_008",
            "database",
            "easy",
            "Which JOIN returns only rows with matching keys in both tables?",
            ["LEFT JOIN", "RIGHT JOIN", "INNER JOIN", "FULL OUTER JOIN"],
            3,
            "INNER JOIN keeps only matched pairs.",
        ),
        _mc(
            "db_009",
            "database",
            "medium",
            "In ACID transactions, what does 'A' (Atomicity) guarantee?",
            ["Fast execution", "All operations succeed together or none take effect", "Data is encrypted", "Multiple users share locks"],
            2,
            "Atomicity means all-or-nothing transaction execution.",
        ),
        _mc(
            "db_010",
            "database",
            "medium",
            "What does a FOREIGN KEY constraint enforce?",
            ["Column auto-increment", "Referential integrity between tables", "Full-text indexing", "Sorted disk storage"],
            2,
            "Foreign keys ensure referenced parent keys exist.",
        ),
        _mc(
            "db_011",
            "database",
            "medium",
            "Which SQL operator matches a pattern with '%' and '_' wildcards?",
            ["EQUALS", "MATCH", "LIKE", "IN"],
            3,
            "LIKE performs wildcard string matching.",
        ),
        _mc(
            "db_012",
            "database",
            "medium",
            "In SQL, what is the result of evaluating NULL = NULL?",
            ["TRUE", "FALSE", "UNKNOWN (NULL)", "0"],
            3,
            "Three-valued logic yields UNKNOWN when comparing NULL with '='.",
        ),
        _mc(
            "db_013",
            "database",
            "medium",
            "Which join returns all rows from the left table and matched rows from the right table?",
            ["INNER JOIN", "LEFT JOIN", "CROSS JOIN", "SELF JOIN"],
            2,
            "LEFT JOIN preserves unmatched left-table rows with NULLs on the right.",
        ),
        _mc(
            "db_014",
            "database",
            "medium",
            "What is the main purpose of a B-tree index on a table column?",
            ["Compress table rows", "Speed up lookups and range queries", "Prevent SQL injection", "Eliminate primary keys"],
            2,
            "B-tree indexes support O(log n) equality and range scans.",
        ),
        _mc(
            "db_015",
            "database",
            "medium",
            "Which SQL clause combines result sets of two queries and removes duplicates?",
            ["UNION", "UNION ALL", "INTERSECT ALL", "JOIN"],
            1,
            "UNION deduplicates combined rows whereas UNION ALL keeps duplicates.",
        ),
        _mc(
            "db_016",
            "database",
            "medium",
            "Which normal form requires atomic attribute values (no repeating groups)?",
            ["1NF", "2NF", "3NF", "BCNF"],
            1,
            "First Normal Form (1NF) requires atomic domain values.",
        ),
        _mc(
            "db_017",
            "database",
            "medium",
            "In relational algebra, which operation combines tuples from R and S matching a join condition?",
            ["Projection (π)", "Selection (σ)", "Join (⋈)", "Difference (−)"],
            3,
            "⋈ denotes relational join.",
        ),
        _mc(
            "db_018",
            "database",
            "medium",
            "Which SQL command removes a table and its schema permanently?",
            ["DELETE FROM t", "TRUNCATE TABLE t", "DROP TABLE t", "CLEAR TABLE t"],
            3,
            "DROP TABLE deletes both data and table definition.",
        ),
        _mc(
            "db_019",
            "database",
            "medium",
            "What is the difference between COUNT(*) and COUNT(col)?",
            ["No difference", "COUNT(col) ignores NULL values in col", "COUNT(*) ignores all NULL rows", "COUNT(col) counts distinct values"],
            2,
            "COUNT(col) skips rows where col IS NULL.",
        ),
        _mc(
            "db_020",
            "database",
            "hard",
            "Which normal form requires every non-trivial functional dependency X -> Y to have X as a superkey?",
            ["2NF", "3NF", "BCNF", "1NF"],
            3,
            "Boyce-Codd Normal Form (BCNF) requires every determinant to be a superkey.",
        ),
        _mc(
            "db_021",
            "database",
            "hard",
            "Which isolation anomaly occurs when a transaction reads uncommitted changes from another transaction that later rolls back?",
            ["Phantom read", "Dirty read", "Lost update", "Write skew"],
            2,
            "Reading uncommitted data that may roll back is a dirty read.",
        ),
        _mc(
            "db_022",
            "database",
            "hard",
            "Which SQL isolation level prevents dirty reads and non-repeatable reads, and also prevents phantom reads?",
            ["READ UNCOMMITTED", "READ COMMITTED", "REPEATABLE READ", "SERIALIZABLE"],
            4,
            "SERIALIZABLE is the strictest SQL isolation level.",
        ),
        _mc(
            "db_023",
            "database",
            "hard",
            "Given tables R(a, b) with 4 rows and S(c, d) with 5 rows, how many rows does R CROSS JOIN S return?",
            ["4", "5", "9", "20"],
            4,
            "Cartesian product returns |R| * |S| = 4 * 5 = 20 rows.",
        ),
        _mc(
            "db_024",
            "database",
            "hard",
            "What does EXPLAIN in SQL databases typically show?",
            ["Encrypted passwords", "The query execution plan chosen by the optimizer", "Table backups", "User permissions"],
            2,
            "EXPLAIN inspects scan/join methods and estimated costs.",
        ),
        _mc(
            "db_025",
            "database",
            "hard",
            "In relational schema design, what does a partial dependency violate?",
            ["1NF", "2NF", "4NF", "0NF"],
            2,
            "2NF eliminates partial dependencies on a proper subset of a composite candidate key.",
        ),
        _mc(
            "db_026",
            "database",
            "hard",
            "Which SQL window function assigns consecutive ranks without gaps when ties occur?",
            ["ROW_NUMBER()", "RANK()", "DENSE_RANK()", "NTILE(4)"],
            3,
            "DENSE_RANK() leaves no gaps after ties.",
        ),
        _mc(
            "db_027",
            "database",
            "easy",
            "Which SQL keyword checks whether a column value is NULL?",
            ["= NULL", "IS NULL", "== NULL", "IN NULL"],
            2,
            "IS NULL tests for nullness.",
        ),
        _mc(
            "db_028",
            "database",
            "medium",
            "Which transaction command makes all changes in the current transaction permanent?",
            ["ROLLBACK", "SAVEPOINT", "COMMIT", "BEGIN"],
            3,
            "COMMIT persists the transaction's modifications.",
        ),
        _mc(
            "db_029",
            "database",
            "hard",
            "Why should parameterized queries be used instead of string concatenation in SQL?",
            ["Faster disk writes", "Prevents SQL injection", "Avoids primary keys", "Enables triggers"],
            2,
            "Bound parameters separate SQL code from untrusted input.",
        ),
        _open_q(
            "db_030",
            "database",
            "easy",
            "In SQL, what keyword begins a query that retrieves columns from a table?",
            "SELECT",
            "SELECT starts a SQL retrieval query.",
        ),
        _open_q(
            "db_031", "database", "medium", "If table A has 3 rows and table B has 7 rows, how many rows are in A CROSS JOIN B?", "21", "3 * 7 = 21."
        ),
        _open_q(
            "db_032",
            "database",
            "hard",
            "What standard acronym describes the four database transaction properties Atomicity, Consistency, Isolation, and Durability?",
            "ACID",
            "ACID stands for Atomicity, Consistency, Isolation, Durability.",
        ),
        # --- Networking (34 more -> 36 total) ---
        _mc(
            "net_001",
            "networking",
            "easy",
            "Which transport-layer protocol is connection-oriented and guarantees in-order delivery?",
            ["UDP", "TCP", "ICMP", "ARP"],
            2,
            "TCP uses handshakes, sequence numbers, and acknowledgments.",
        ),
        _mc(
            "net_002",
            "networking",
            "easy",
            "What is the default well-known TCP port for HTTPS?",
            ["21", "80", "443", "8080"],
            3,
            "HTTPS runs over TLS on port 443.",
        ),
        _mc(
            "net_003",
            "networking",
            "easy",
            "What is the length in bits of an IPv4 address?",
            ["16", "32", "64", "128"],
            2,
            "IPv4 addresses are 32 bits (4 octets).",
        ),
        _mc(
            "net_004",
            "networking",
            "easy",
            "What is the length in bits of an IPv6 address?",
            ["32", "64", "96", "128"],
            4,
            "IPv6 addresses are 128 bits.",
        ),
        _mc(
            "net_005",
            "networking",
            "easy",
            "Which protocol translates human-readable domain names into IP addresses?",
            ["DHCP", "DNS", "ARP", "SNMP"],
            2,
            "DNS resolves domain names to IP addresses.",
        ),
        _mc(
            "net_006",
            "networking",
            "easy",
            "Which protocol automatically assigns IP addresses to hosts on a local network?",
            ["DNS", "DHCP", "ICMP", "BGP"],
            2,
            "DHCP dynamically allocates IP configuration.",
        ),
        _mc(
            "net_007",
            "networking",
            "easy",
            "Which loopback IPv4 address refers to the local host?",
            ["192.168.1.1", "10.0.0.1", "127.0.0.1", "255.255.255.255"],
            3,
            "127.0.0.1 is the standard IPv4 loopback address.",
        ),
        _mc(
            "net_008",
            "networking",
            "easy",
            "What is the default TCP port for HTTP?",
            ["22", "25", "80", "443"],
            3,
            "Plain HTTP defaults to TCP port 80.",
        ),
        _mc(
            "net_009",
            "networking",
            "easy",
            "Which OSI layer is responsible for IP routing across networks?",
            ["Data Link (Layer 2)", "Network (Layer 3)", "Transport (Layer 4)", "Session (Layer 5)"],
            2,
            "Routers and IP operate at Layer 3 (Network).",
        ),
        _mc(
            "net_010",
            "networking",
            "easy",
            "Which protocol does the 'ping' utility use?",
            ["TCP", "UDP", "ICMP", "SMTP"],
            3,
            "ping sends ICMP Echo Request and listens for Echo Reply.",
        ),
        _mc(
            "net_011",
            "networking",
            "medium",
            "Which three messages form the TCP three-way handshake?",
            ["SYN, ACK, FIN", "SYN, SYN-ACK, ACK", "ACK, SYN, RST", "HELLO, ACK, DONE"],
            2,
            "Client sends SYN, server replies SYN-ACK, client sends ACK.",
        ),
        _mc(
            "net_012",
            "networking",
            "medium",
            "How many usable host addresses are in a /24 IPv4 subnet?",
            ["256", "254", "255", "252"],
            2,
            "2^8 - 2 = 254 (excluding network and broadcast addresses).",
        ),
        _mc(
            "net_013",
            "networking",
            "medium",
            "Which protocol resolves an IPv4 address to a link-layer MAC address on a LAN?",
            ["RARP", "ARP", "NAT", "RIP"],
            2,
            "ARP maps IPv4 to MAC addresses.",
        ),
        _mc(
            "net_014",
            "networking",
            "medium",
            "Which HTTP status code indicates 'Too Many Requests' (rate limiting)?",
            ["401", "403", "429", "503"],
            3,
            "HTTP 429 Too Many Requests signals rate limiting.",
        ),
        _mc(
            "net_015",
            "networking",
            "medium",
            "Which HTTP status code indicates 'Unauthorized' (authentication required/rejected)?",
            ["400", "401", "404", "500"],
            2,
            "HTTP 401 means missing or invalid authentication credentials.",
        ),
        _mc(
            "net_016",
            "networking",
            "medium",
            "What is the subnet mask for a /26 IPv4 prefix?",
            ["255.255.255.0", "255.255.255.128", "255.255.255.192", "255.255.255.224"],
            3,
            "26 leading 1-bits -> last octet 11000000 = 192.",
        ),
        _mc(
            "net_017",
            "networking",
            "medium",
            "Which routing protocol exchanges reachability between Autonomous Systems on the Internet?",
            ["OSPF", "RIP", "BGP", "STP"],
            3,
            "BGP is the inter-AS path-vector routing protocol.",
        ),
        _mc(
            "net_018",
            "networking",
            "medium",
            "Which protocol secures HTTP traffic with encryption and server authentication?",
            ["SSH", "TLS", "FTP", "Telnet"],
            2,
            "HTTPS wraps HTTP in TLS.",
        ),
        _mc(
            "net_019",
            "networking",
            "medium",
            "Which DNS record type maps a domain name to an IPv4 address?",
            ["AAAA", "MX", "A", "CNAME"],
            3,
            "A records hold IPv4 addresses; AAAA holds IPv6.",
        ),
        _mc(
            "net_020",
            "networking",
            "medium",
            "Which IPv4 address block is reserved for private RFC 1918 networks?",
            ["8.8.8.0/24", "172.16.0.0/12", "1.1.1.0/24", "128.0.0.0/16"],
            2,
            "RFC 1918 defines 10/8, 172.16/12, and 192.168/16.",
        ),
        _mc(
            "net_021",
            "networking",
            "medium",
            "What is the primary purpose of the TTL field in an IPv4 header?",
            ["Encrypt packet payload", "Prevent packets from looping indefinitely", "Specify TCP window size", "Prioritize audio packets"],
            2,
            "Each router decrements TTL and drops the packet at 0.",
        ),
        _mc(
            "net_022",
            "networking",
            "hard",
            "How many bits are in an IEEE 802 MAC address?",
            ["32", "48", "64", "128"],
            2,
            "Standard Ethernet MAC addresses are 48 bits (6 octets).",
        ),
        _mc(
            "net_023",
            "networking",
            "hard",
            "During TCP congestion control, how does the congestion window grow per RTT in slow start?",
            ["Linearly (+1 MSS)", "Exponentially (doubles)", "Logarithmically", "Remains constant"],
            2,
            "Slow start increases cwnd by 1 MSS per ACK, roughly doubling per RTT.",
        ),
        _mc(
            "net_024",
            "networking",
            "hard",
            "Which HTTP status code is returned for a temporary server overload / service unavailability?",
            ["301", "404", "418", "503"],
            4,
            "HTTP 503 Service Unavailable indicates temporary overload or maintenance.",
        ),
        _mc(
            "net_025",
            "networking",
            "hard",
            "In a /28 IPv4 subnet, how many usable host addresses exist?",
            ["16", "14", "12", "30"],
            2,
            "2^(32-28) - 2 = 16 - 2 = 14.",
        ),
        _mc(
            "net_026",
            "networking",
            "hard",
            "Which mechanism prevents switching loops in Layer 2 Ethernet topologies?",
            ["BGP", "Spanning Tree Protocol (STP)", "NAT", "ICMP"],
            2,
            "STP blocks redundant links to form a loop-free spanning tree.",
        ),
        _mc(
            "net_027",
            "networking",
            "hard",
            "Which transport protocol is preferred for real-time VoIP/video where low latency matters more than retransmission?",
            ["TCP", "UDP", "SMTP", "FTP"],
            2,
            "UDP avoids handshake and head-of-line retransmission delays.",
        ),
        _mc(
            "net_028",
            "networking",
            "hard",
            "What does NAT (Network Address Translation) primarily allow?",
            [
                "Encrypting DNS queries",
                "Mapping private internal IPv4 addresses to public IPv4 addresses",
                "Compressing HTTP payloads",
                "Verifying SSL certificates",
            ],
            2,
            "NAT translates between private and public IP/port pairs.",
        ),
        _mc("net_029", "networking", "easy", "Which port number is standard for SSH?", ["21", "22", "23", "25"], 2, "SSH uses TCP port 22."),
        _mc(
            "net_030",
            "networking",
            "medium",
            "Which HTTP header tells a client how long to wait before retrying after a 429 response?",
            ["Content-Length", "Retry-After", "User-Agent", "Host"],
            2,
            "Retry-After specifies the cooldown duration.",
        ),
        _mc(
            "net_031",
            "networking",
            "hard",
            "In OSPF, what algorithm computes shortest paths from the link-state database?",
            ["Bellman-Ford", "Dijkstra's SPF", "Prim's", "Floyd-Warshall"],
            2,
            "OSPF is a link-state protocol using Dijkstra's algorithm.",
        ),
        _open_q("net_032", "networking", "easy", "What is the standard TCP port number for HTTPS?", "443", "HTTPS defaults to port 443."),
        _open_q("net_033", "networking", "medium", "How many usable host addresses are in a /29 IPv4 subnet?", "6", "2^3 - 2 = 6."),
        _open_q("net_034", "networking", "hard", "How many bits long is a standard IPv6 address?", "128", "IPv6 addresses are 128 bits."),
        # --- General Knowledge (8 more -> 36 total) ---
        _mc(
            "gk_001", "general_knowledge", "easy", "What is the chemical symbol for gold?", ["Gd", "Go", "Au", "Ag"], 3, "Au comes from Latin aurum."
        ),
        _mc(
            "gk_002",
            "general_knowledge",
            "easy",
            "How many continents are commonly recognized on Earth in the seven-continent model?",
            ["5", "6", "7", "8"],
            3,
            "Asia, Africa, North America, South America, Antarctica, Europe, Australia.",
        ),
        _mc(
            "gk_003",
            "general_knowledge",
            "medium",
            "At standard atmospheric pressure, at what temperature Celsius does pure water boil?",
            ["90 °C", "100 °C", "110 °C", "212 °C"],
            2,
            "100 °C at 1 atm (212 °F).",
        ),
        _mc(
            "gk_004",
            "general_knowledge",
            "medium",
            "Which scientist formulated the three laws of motion and universal gravitation?",
            ["Albert Einstein", "Isaac Newton", "Nikola Tesla", "Niels Bohr"],
            2,
            "Isaac Newton published them in Principia (1687).",
        ),
        _mc(
            "gk_005",
            "general_knowledge",
            "medium",
            "What is the approximate speed of light in vacuum?",
            ["3 × 10^6 m/s", "3 × 10^8 m/s", "3 × 10^10 m/s", "3 × 10^5 m/s"],
            2,
            "c ≈ 2.998 × 10^8 m/s.",
        ),
        _mc(
            "gk_006",
            "general_knowledge",
            "hard",
            "Which enzyme transcribes DNA into RNA?",
            ["DNA ligase", "RNA polymerase", "Helicase", "Amylase"],
            2,
            "RNA polymerase synthesizes RNA from a DNA template.",
        ),
        _open_q("gk_007", "general_knowledge", "easy", "What is the chemical symbol for iron?", "Fe", "Fe comes from Latin ferrum."),
        _open_q("gk_008", "general_knowledge", "medium", "How many protons does a neutral helium atom have?", "2", "Helium has atomic number 2."),
    ]
    return items


def _image_question_specs() -> list[tuple[str, str, str, str, list[str] | None, str, str, str]]:
    """(id, subtopic, difficulty, question, options_or_none, correct, explanation, theme)"""
    return [
        ("img_0001", "mathematics", "easy", "What is 14 × 12?", ["148", "168", "156", "172"], "B", "14 * 12 = 168.", "dark"),
        ("img_0002", "mathematics", "easy", "Evaluate √225.", ["13", "14", "15", "25"], "C", "15^2 = 225.", "light"),
        ("img_0003", "mathematics", "medium", "Solve 4x - 7 = 21.", ["x = 5", "x = 6", "x = 7", "x = 8"], "C", "4x = 28 -> x = 7.", "dark"),
        ("img_0004", "mathematics", "medium", "What is the derivative of 5x^2?", ["5x", "10x", "5x^3", "10"], "B", "d/dx (5x^2) = 10x.", "light"),
        ("img_0005", "mathematics", "hard", "What is 2^8 - 1?", ["254", "255", "256", "127"], "B", "256 - 1 = 255.", "dark"),
        ("img_0006", "mathematics", "hard", "Evaluate 3! + 4!.", None, "30", "6 + 24 = 30.", "light"),
        ("img_0007", "programming", "easy", "What does len('autoquiz') return in Python?", ["7", "8", "9", "6"], "B", "8 characters.", "dark"),
        ("img_0008", "programming", "easy", "What is 15 % 4 in Python?", ["1", "2", "3", "4"], "C", "15 = 3*4 + 3.", "light"),
        (
            "img_0009",
            "programming",
            "medium",
            "Worst-case complexity of heap sort?",
            ["O(n)", "O(log n)", "O(n log n)", "O(n^2)"],
            "C",
            "Heap sort is O(n log n) worst case.",
            "dark",
        ),
        (
            "img_0010",
            "programming",
            "medium",
            "What is [1, 2, 3][-1] in Python?",
            ["1", "2", "3", "IndexError"],
            "C",
            "Index -1 returns last item 3.",
            "light",
        ),
        ("img_0011", "programming", "hard", "What does 1 << 6 equal in Python?", ["32", "64", "128", "12"], "B", "2^6 = 64.", "dark"),
        ("img_0012", "programming", "hard", "Evaluate len(set('banana')) in Python.", None, "3", "Unique letters: b, a, n.", "light"),
        (
            "img_0013",
            "database",
            "easy",
            "Which SQL clause filters groups?",
            ["WHERE", "HAVING", "ORDER BY", "LIMIT"],
            "B",
            "HAVING filters grouped rows.",
            "dark",
        ),
        (
            "img_0014",
            "database",
            "easy",
            "Which key uniquely identifies each row?",
            ["FOREIGN KEY", "PRIMARY KEY", "CHECK", "DEFAULT"],
            "B",
            "PRIMARY KEY.",
            "light",
        ),
        (
            "img_0015",
            "database",
            "medium",
            "Which operator selects rows in relational algebra?",
            ["π", "σ", "⋈", "∪"],
            "B",
            "Selection is σ.",
            "dark",
        ),
        (
            "img_0016",
            "database",
            "medium",
            "Which SQL command deletes a table completely?",
            ["DELETE", "TRUNCATE", "DROP TABLE", "REMOVE"],
            "C",
            "DROP TABLE removes schema and rows.",
            "light",
        ),
        ("img_0017", "database", "hard", "Rows in R(3 rows) CROSS JOIN S(6 rows)?", ["3", "6", "9", "18"], "D", "3 * 6 = 18.", "dark"),
        ("img_0018", "database", "hard", "What SQL keyword removes duplicates in SELECT?", None, "DISTINCT", "SELECT DISTINCT.", "light"),
        ("img_0019", "networking", "easy", "Default TCP port for HTTP?", ["22", "80", "443", "53"], "B", "HTTP uses port 80.", "dark"),
        ("img_0020", "networking", "easy", "Protocol used by ping?", ["TCP", "UDP", "ICMP", "ARP"], "C", "ping uses ICMP.", "light"),
        ("img_0021", "networking", "medium", "Usable host IPs in a /25 IPv4 subnet?", ["128", "126", "254", "62"], "B", "2^7 - 2 = 126.", "dark"),
        ("img_0022", "networking", "medium", "HTTP code for rate limiting?", ["401", "404", "429", "500"], "C", "HTTP 429.", "light"),
        ("img_0023", "networking", "hard", "Length in bits of an IPv4 address?", None, "32", "32 bits.", "dark"),
        ("img_0024", "networking", "hard", "Which DNS record maps a name to IPv6?", ["A", "AAAA", "MX", "TXT"], "B", "AAAA stores IPv6.", "light"),
        ("img_0025", "general_knowledge", "easy", "Chemical symbol for potassium?", ["P", "Po", "K", "Pt"], "C", "K from kalium.", "dark"),
        ("img_0026", "general_knowledge", "easy", "Capital city of Canada?", ["Toronto", "Vancouver", "Ottawa", "Montreal"], "C", "Ottawa.", "light"),
        ("img_0027", "general_knowledge", "medium", "SI unit of electric current?", ["volt", "ohm", "watt", "ampere"], "D", "Ampere.", "dark"),
        (
            "img_0028",
            "general_knowledge",
            "medium",
            "Largest planet in the Solar System?",
            ["Saturn", "Jupiter", "Neptune", "Earth"],
            "B",
            "Jupiter.",
            "light",
        ),
        ("img_0029", "general_knowledge", "hard", "Atomic number of oxygen?", None, "8", "Oxygen has 8 protons.", "dark"),
        (
            "img_0030",
            "general_knowledge",
            "hard",
            "In which year was the World Wide Web proposed by Tim Berners-Lee?",
            ["1981", "1989", "1995", "1974"],
            "B",
            "1989 at CERN.",
            "light",
        ),
    ]


def _render_quiz_image(path: Path, question_text: str, opts: list[str] | None, theme: str) -> str:
    bg = (18, 22, 36) if theme == "dark" else (246, 248, 252)
    fg = (232, 238, 248) if theme == "dark" else (20, 26, 38)
    accent = (0, 220, 255) if theme == "dark" else (30, 80, 190)
    card = (28, 34, 56) if theme == "dark" else (255, 255, 255)

    img = Image.new("RGB", (900, 420), bg)
    draw = ImageDraw.Draw(img)
    draw.rectangle((40, 36, 860, 384), fill=card, outline=accent, width=2)

    y = 64
    draw.text((70, y), question_text, fill=fg)
    lines = [question_text]
    if opts:
        y += 56
        for i, opt in enumerate(opts, 1):
            line = f"{i}) {opt}"
            draw.text((86, y), line, fill=fg)
            lines.append(line)
            y += 44
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return "\n".join(lines)


def _balance_mc_options(questions: list[Question], seed: int) -> list[Question]:
    """Permute options per MC question so correct_answer letters (A/B/C/D) are balanced within each split."""
    mc_by_split: dict[str, list[int]] = {"train": [], "validation": [], "test": []}
    for i, q in enumerate(questions):
        if q.is_multiple_choice and q.options:
            mc_by_split[q.split].append(i)

    updated = list(questions)
    for split, idxs in mc_by_split.items():
        rng = random.Random(f"{seed}:balance:{split}")  # nosec B311 - deterministic dataset balancing
        order = list(idxs)
        rng.shuffle(order)
        for pos, idx in enumerate(order):
            q = updated[idx]
            assert q.options is not None
            n_opts = len(q.options)
            target_pos = pos % n_opts
            correct_text = q.options[q.correct_answer]
            distractors = [v for k, v in q.options.items() if k != q.correct_answer]
            random.Random(f"{seed}:{q.id}:opt").shuffle(distractors)  # nosec B311
            new_list = distractors[:target_pos] + [correct_text] + distractors[target_pos:]
            new_opts = {LETTER_KEYS[j]: val for j, val in enumerate(new_list)}
            updated[idx] = Question(
                **{
                    **q.to_dict(),
                    "options": new_opts,
                    "correct_answer": LETTER_KEYS[target_pos],
                }
            )
    return updated


def build(out_dir: Path = OUT_DIR, seed: int = 42) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    text_questions = _balance_mc_options(stratified_split(_migrate_v1() + _extra_text_questions(), seed=seed), seed)
    validate_dataset(text_questions, base_dir=out_dir)

    raw_images: list[Question] = []
    specs_by_id = {s[0]: s for s in _image_question_specs()}
    for qid, subtopic, diff, qtext, opts, ans, exp, theme in _image_question_specs():
        rel_img = f"images/{qid}.png"
        opt_map = {LETTER_KEYS[i]: v for i, v in enumerate(opts)} if opts else None
        qtype = "image_multiple_choice" if opts else "image_open"
        raw_images.append(
            Question(
                id=qid,
                category="image_based",
                difficulty=diff,
                question_type=qtype,
                question=qtext,
                options=opt_map,
                correct_answer=ans,
                explanation=exp,
                image=rel_img,
                split="train",
                metadata={
                    "language": "en",
                    "source": "synthetic_rendered_pillow",
                    "subtopic": subtopic,
                    "theme": theme,
                    "expected_transcript": "",
                    "verified": True,
                },
            )
        )
    balanced_images = _balance_mc_options(stratified_split(raw_images, seed=seed), seed)
    image_questions: list[Question] = []
    for q in balanced_images:
        theme = str(specs_by_id[q.id][7])
        opt_vals = list(q.options.values()) if q.options else None
        transcript = _render_quiz_image(out_dir / (q.image or ""), q.question, opt_vals, theme)
        meta = {**q.metadata, "expected_transcript": transcript}
        image_questions.append(Question(**{**q.to_dict(), "metadata": meta}))
    validate_dataset(image_questions, base_dir=out_dir)

    text_path = out_dir / "questions.jsonl"
    image_path = out_dir / "image_questions.jsonl"
    with open(text_path, "w", encoding="utf-8", newline="\n") as f:
        for q in text_questions:
            f.write(json.dumps(q.to_dict(), ensure_ascii=False) + "\n")
    with open(image_path, "w", encoding="utf-8", newline="\n") as f:
        for q in image_questions:
            f.write(json.dumps(q.to_dict(), ensure_ascii=False) + "\n")

    checksum = dataset_sha256([text_path, image_path])
    manifest = {
        "version": "2.0.0",
        "seed": seed,
        "text_file": "questions.jsonl",
        "image_file": "image_questions.jsonl",
        "sha256": checksum,
        "text_count": len(text_questions),
        "image_count": len(image_questions),
        "total_count": len(text_questions) + len(image_questions),
        "target_note": (
            f"{len(text_questions) + len(image_questions)} verified questions "
            f"({len(text_questions)} text + {len(image_questions)} rendered image); "
            "scaled schema supports >=500 without fabricating unverified labels."
        ),
        "splits": {s: sum(1 for q in text_questions if q.split == s) for s in ("train", "validation", "test")},
        "image_splits": {s: sum(1 for q in image_questions if q.split == s) for s in ("train", "validation", "test")},
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
