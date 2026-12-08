"""Ground truth records: where each correct answer came from, how it was checked, and by whom.

A label is only as good as the check behind it, so the status says exactly what is known and nothing more. `metadata.verified: true` on a
question row is a claim; the record here is the evidence. A model's answer, or the agreement of several models, is never a ground truth:
no method here accepts one, so a majority vote cannot be used to make or confirm a label.

    python -m benchmarks.ground_truth init  --dataset benchmarks/datasets/v2   # create the file; never overwrites a reviewed record
    python -m benchmarks.ground_truth check --dataset benchmarks/datasets/v2   # exit 1 on any problem
    python -m benchmarks.ground_truth summary --dataset benchmarks/datasets/v2

`independently_verified` is a claim that needs evidence: a review entry in `ground_truth_reviews.jsonl` (written with `python -m benchmarks.review`)
that names the reviewer and their role, the method, the evidence, the time, who affirms they did not write the question, and the hash of the
question and answer as they were reviewed. A record without matching evidence is reported as a problem and is not counted as verified. If the
question or its answer changes later, the old review no longer matches and the record needs a new one.
"""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from benchmarks.dataset import dataset_sha256
from benchmarks.schemas.question import Question

GT_NAME = "ground_truth.jsonl"
REVIEWS_NAME = "ground_truth_reviews.jsonl"
REVIEW_SCHEMA = 1
REVIEW_ACTIONS = ("review", "answer_proposal", "note")
REVIEW_METHODS = ("independent_human_review", "official_source_lookup")
MODEL_IDENTITY = re.compile(
    r"\b(llm|gpt|chatgpt|claude|gemini|groq|cohere|ollama|llama|mistral|qwen|ensemble|majority|vote|voting|consensus)\b", re.IGNORECASE
)
HEX64 = re.compile(r"^[0-9a-f]{64}$")
ISO_TIME = re.compile(r"^\d{4}-\d{2}-\d{2}(T\d{2}:\d{2}(:\d{2})?(\.\d+)?(Z|[+-]\d{2}:\d{2})?)?$")
FIELDS = (
    "question_id",
    "question",
    "correct_answer",
    "domain",
    "language",
    "question_type",
    "source",
    "source_detail",
    "verification_method",
    "verification_status",
    "reviewer",
    "reviewed_at",
    "notes",
)
STATUSES = ("independently_verified", "programmatically_verified", "author_asserted", "unverified")
METHODS = ("independent_human_review", "official_source_lookup", "programmatic_check", "author_assertion", "none")
METHODS_FOR = {
    "independently_verified": {"independent_human_review", "official_source_lookup"},
    "programmatically_verified": {"programmatic_check"},
    "author_asserted": {"author_assertion"},
    "unverified": {"none"},
}
MODEL_WORDS = re.compile(r"vote|majority|consensus|llm|model|ensemble|gpt|gemini|groq|cohere|ollama|agree", re.IGNORECASE)
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
SOURCE_DETAIL = {
    "curated_verified": "written for this repository by its author; no record of who checked the answer or how",
    "migrated_v1": "migrated from Benchmark v1 (legacy_id in the question metadata); no record of who checked the answer or how",
    "synthetic_rendered_pillow": "question and answer written by the dataset author; only the picture is generated (rendered with Pillow); "
    "the label is not computed from the picture",
}


def initial_record(q: Question) -> dict[str, Any]:
    """The most that is known about a row that has no review record. Nothing is upgraded: an unknown source stays unverified."""
    source = str(q.metadata.get("source") or "")
    known = source in SOURCE_DETAIL
    return {
        "question_id": q.id,
        "question": q.question,
        "correct_answer": q.correct_answer,
        "domain": q.category,
        "language": str(q.metadata.get("language") or "unknown"),
        "question_type": q.question_type,
        "source": source or "unknown",
        "source_detail": SOURCE_DETAIL.get(source, "source not recorded"),
        "verification_method": "author_assertion" if known else "none",
        "verification_status": "author_asserted" if known else "unverified",
        "reviewer": None,
        "reviewed_at": None,
        "notes": "",
    }


def read_ground_truth(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError as e:
                raise ValueError(f"{path.name} line {n} is not valid JSON: {e}") from None
    return out


def record_problems(rec: dict[str, Any]) -> list[str]:
    """Everything wrong with one record on its own, whatever the question file says."""
    bad: list[str] = []
    if set(rec) != set(FIELDS):
        bad.append(f"fields must be exactly {list(FIELDS)}")
        return bad
    status, method = rec["verification_status"], rec["verification_method"]
    if status not in STATUSES:
        bad.append(f"verification_status {status!r} is not one of {list(STATUSES)}")
    if method not in METHODS:
        reason = " (a label cannot come from model output or from models agreeing)" if MODEL_WORDS.search(str(method)) else ""
        bad.append(f"verification_method {method!r} is not one of {list(METHODS)}{reason}")
    elif status in METHODS_FOR and method not in METHODS_FOR[status]:
        bad.append(f"status {status!r} cannot rest on method {method!r}")
    if status == "independently_verified" and not (rec["reviewer"] and DATE.match(str(rec["reviewed_at"] or ""))):
        bad.append("independently_verified needs a reviewer and a reviewed_at date (YYYY-MM-DD)")
    if status == "programmatically_verified" and not DATE.match(str(rec["reviewed_at"] or "")):
        bad.append("programmatically_verified needs a reviewed_at date (YYYY-MM-DD)")
    if status in ("author_asserted", "unverified") and rec["reviewer"]:
        bad.append(f"a record with a reviewer is not {status!r}: either the review counts or the reviewer is dropped")
    for key in ("question_id", "question", "correct_answer", "domain", "language", "question_type", "source"):
        if not str(rec[key] or "").strip():
            bad.append(f"{key} is empty")
    return bad


def question_version_hash(q: Question, root: Path | None) -> str:
    """The question and answer as they are now: text, options, correct answer, type and (for an image question) the image bytes."""
    image = hashlib.sha256((root / q.image).read_bytes()).hexdigest() if q.image and root is not None and (root / q.image).is_file() else None
    body = {
        "id": q.id,
        "question": q.question,
        "options": q.options or None,
        "correct_answer": q.correct_answer,
        "question_type": q.question_type,
        "image_sha256": image,
    }
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def read_reviews(path: Path) -> list[dict[str, Any]]:
    """The annotation log, oldest first. A missing file is an empty log; a line that is not JSON is an error (evidence is not silently skipped)."""
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                row = json.loads(line)
            except ValueError as e:
                raise ValueError(f"{path.name} line {n} is not valid JSON: {e}") from None
            if not isinstance(row, dict):
                raise ValueError(f"{path.name} line {n} is not an object")
            out.append(row)
    return out


def review_problems(entry: dict[str, Any]) -> list[str]:
    """Everything wrong with one annotation on its own."""
    bad: list[str] = []
    if entry.get("schema") != REVIEW_SCHEMA:
        bad.append(f"schema must be {REVIEW_SCHEMA}")
    action = entry.get("action")
    if action not in REVIEW_ACTIONS:
        return [*bad, f"action {action!r} is not one of {list(REVIEW_ACTIONS)}"]
    required = ["review_id", "question_id", "reviewer", "reviewer_role", "reviewed_at", "recorded_utc"]
    if action == "review":
        required += ["method", "evidence", "decision", "reviewer_answer"]
    elif action == "answer_proposal":
        required += ["evidence", "proposed_answer", "reason"]
    else:
        required += ["reason"]
    bad += [f"{k} is missing or empty" for k in required if not str(entry.get(k) or "").strip()]
    for k in ("question_sha256",):
        if not HEX64.match(str(entry.get(k) or "")):
            bad.append(f"{k} must be the sha256 of the question and answer that were reviewed")
    for k in ("reviewer", "reviewer_role"):
        if MODEL_IDENTITY.search(str(entry.get(k) or "")):
            bad.append(f"{k} {entry.get(k)!r} names a model: a label cannot be reviewed by a model or by models agreeing")
    if MODEL_IDENTITY.search(str(entry.get("evidence") or "")):
        bad.append("evidence cites a model or a vote: model output is not evidence for a label")
    if not ISO_TIME.match(str(entry.get("reviewed_at") or "")):
        bad.append("reviewed_at must be an ISO date or time")
    if action == "review":
        if entry.get("method") not in REVIEW_METHODS:
            bad.append(f"method {entry.get('method')!r} is not one of {list(REVIEW_METHODS)}")
        if entry.get("decision") not in ("confirms", "disputes"):
            bad.append("decision must be confirms or disputes")
        if entry.get("independent_of_author") is not True and entry.get("decision") == "confirms":
            bad.append("a confirming review must state independent_of_author: true (the reviewer did not write the question)")
    return bad


def review_state(q: Question, root: Path | None, reviews: list[dict[str, Any]]) -> str:
    """not_reviewed | reviewed (the latest review of THIS version of the question confirms it) | disputed | stale (reviews exist, but of an
    earlier version of the question or answer)."""
    mine = [r for r in reviews if r.get("question_id") == q.id and r.get("action") == "review"]
    if not mine:
        return "not_reviewed"
    now = question_version_hash(q, root)
    current = [r for r in mine if r.get("question_sha256") == now]
    if not current:
        return "stale"
    return "reviewed" if current[-1].get("decision") == "confirms" and not review_problems(current[-1]) else "disputed"


def evidence_problems(questions: list[Question], records: list[dict[str, Any]], reviews: list[dict[str, Any]], root: Path | None) -> list[str]:
    """Every annotation must be well formed and about a real question, and every independently_verified record must have evidence that
    matches the question and answer as they are now."""
    bad: list[str] = []
    by_id = {q.id: q for q in questions}
    for r in reviews:
        bad += [f"review {r.get('review_id')}: {p}" for p in review_problems(r)]
        if r.get("question_id") not in by_id:
            bad.append(f"review {r.get('review_id')}: question {r.get('question_id')!r} does not exist")
    for rec in records:
        if rec.get("verification_status") != "independently_verified" or rec.get("question_id") not in by_id:
            continue
        q = by_id[str(rec["question_id"])]
        ok = [
            r
            for r in reviews
            if r.get("question_id") == q.id
            and r.get("action") == "review"
            and r.get("decision") == "confirms"
            and r.get("question_sha256") == question_version_hash(q, root)
            and r.get("method") == rec.get("verification_method")
            and r.get("reviewer") == rec.get("reviewer")
            and str(r.get("reviewed_at", ""))[:10] == rec.get("reviewed_at")
            and not review_problems(r)
        ]
        if not ok:
            bad.append(f"{q.id}: independently_verified, but no review evidence matches this question and answer, reviewer, method and date")
        elif review_state(q, root, reviews) != "reviewed":
            bad.append(f"{q.id}: independently_verified, but the latest review of this version disputes it")
    return bad


def check_ground_truth(
    questions: list[Question], records: list[dict[str, Any]], reviews: list[dict[str, Any]] | None = None, root: Path | None = None
) -> list[str]:
    """Problems of the whole file against the question rows. Empty list = consistent."""
    bad: list[str] = evidence_problems(questions, records, reviews or [], root)
    ids = [str(r.get("question_id")) for r in records]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        bad.append(f"duplicate records for {dup[:5]}")
    by_id = {str(r.get("question_id")): r for r in records}
    for q in questions:
        rec = by_id.get(q.id)
        if rec is None:
            bad.append(f"{q.id}: no ground truth record")
            continue
        for p in record_problems(rec):
            bad.append(f"{q.id}: {p}")
        if set(rec) != set(FIELDS):
            continue
        for key, want in (
            ("question", q.question),
            ("correct_answer", q.correct_answer),
            ("domain", q.category),
            ("question_type", q.question_type),
            ("language", str(q.metadata.get("language") or "unknown")),
            ("source", str(q.metadata.get("source") or "unknown")),
        ):
            if rec[key] != want:
                bad.append(f"{q.id}: {key} differs from the question file ({rec[key]!r} vs {want!r})")
        flag = q.metadata.get("verified") is True
        if rec["verification_status"] == "unverified" and flag:
            bad.append(f"{q.id}: the question says verified but its record says unverified")
        if rec["verification_status"] != "unverified" and not flag:
            bad.append(f"{q.id}: the record says {rec['verification_status']} but the question is not marked verified")
    known = {q.id for q in questions}
    bad += [f"{i}: record for a question that does not exist" for i in sorted(set(ids) - known)[:5]]
    return bad


def split_by_verification(questions: list[Question], records: list[dict[str, Any]]) -> tuple[list[Question], list[Question]]:
    """-> (scored, unverified). Unverified rows are kept apart: never split, prompted, scored or counted."""
    status = {str(r["question_id"]): r["verification_status"] for r in records}
    scored = [q for q in questions if status.get(q.id) != "unverified"]
    return scored, [q for q in questions if status.get(q.id) == "unverified"]


def breakdown(records: list[dict[str, Any]], ids: set[str]) -> dict[str, int]:
    return dict(sorted(Counter(r["verification_status"] for r in records if r["question_id"] in ids).items()))


def init_dataset(root: Path) -> dict[str, Any]:
    """Create ground_truth.jsonl for a dataset that has none, add records for new questions, and point the manifest at it.
    A record that already exists is kept as it is, so a review is never undone by running this again."""
    from benchmarks.loader import read_jsonl_questions  # local: loader imports this module

    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    text_file = root / manifest.get("text_file", "questions.jsonl")
    image_file = root / manifest["image_file"] if manifest.get("image_file") and (root / manifest["image_file"]).is_file() else None
    questions = read_jsonl_questions(text_file) + (read_jsonl_questions(image_file) if image_file else [])
    path = root / GT_NAME
    kept = {str(r["question_id"]): r for r in (read_ground_truth(path) if path.is_file() else [])}
    records = [kept.get(q.id) or initial_record(q) for q in questions]
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps({k: r[k] for k in FIELDS}, ensure_ascii=False) + "\n")
    manifest["ground_truth_file"] = GT_NAME
    manifest["verification_summary"] = breakdown(records, {q.id for q in questions})
    manifest["sha256"] = dataset_sha256([text_file, path] + ([image_file] if image_file else []))
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    from benchmarks.loader import load_dataset

    p = argparse.ArgumentParser(prog="benchmarks.ground_truth", description=__doc__.split("\n\n")[0] if __doc__ else "")
    p.add_argument("command", choices=("init", "check", "summary"))
    p.add_argument("--dataset", default="benchmarks/datasets/v2")
    args = p.parse_args(argv)
    root = Path(args.dataset)
    try:
        if args.command == "init":
            m = init_dataset(root)
            print(f"Wrote {root / GT_NAME}: {m['verification_summary']}")
            return 0
        ds = load_dataset(root)
    except (ValueError, FileNotFoundError, OSError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    scored = {q.id for q in ds.questions + ds.image_questions}
    print(f"verification of the {len(scored)} scored questions: {breakdown(list(ds.ground_truth.values()), scored)}")
    print(f"unverified, kept out of every split and every score: {len(ds.unverified)}")
    if not any(r["verification_status"] == "independently_verified" for r in ds.ground_truth.values()):
        print("note: no question is independently verified; accuracy figures rest on the author's own labels")
    return 0


if __name__ == "__main__":
    sys.exit(main())
