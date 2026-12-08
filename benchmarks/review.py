"""Review workflow for ground-truth labels. A label becomes `independently_verified` only through a person's recorded review, never by a script.

    python -m benchmarks.review list    [--status S] [--split S] [--reviewed | --not-reviewed]   what is reviewed, disputed, stale or not reviewed
    python -m benchmarks.review export  --out review_list.jsonl [--blind] [--not-reviewed]        a sheet for a reviewer to fill in
    python -m benchmarks.review record  --question-id ID --reviewer NAME --role ROLE --method M --evidence TEXT --reviewer-answer X
                                        [--independent-of-author] [--reason TEXT] [--reviewed-at DATE]
    python -m benchmarks.review import  FILE.jsonl --reviewer NAME --role ROLE ...                 many reviews from a filled-in export
    python -m benchmarks.review propose --question-id ID --answer X --reviewer NAME --role ROLE --evidence TEXT --reason TEXT
    python -m benchmarks.review history --question-id ID
    python -m benchmarks.review apply   [--dry-run]                                               promote confirmed records

Every action is appended to `ground_truth_reviews.jsonl` (append-only; nothing is edited or deleted). Each entry carries the hash of the question
and answer as they were reviewed, so a later edit makes the review `stale` instead of silently keeping it. `record` compares the reviewer's own
answer with the label: the same answer confirms, a different one disputes; it never changes an answer. `propose` only logs a proposed answer: a
changed answer is made by editing the question file under a new dataset version (and, for a test question, a deliberate re-lock), after which the
question needs a new review. `apply` is the one step that touches ground_truth.jsonl, and only for records whose latest review of the current
version confirms them, names a reviewer who is not a model and not the author, a method and evidence. The review log is not part of the dataset
checksum, so adding reviews does not invalidate earlier runs; `apply` changes the labels' records, so it refreshes the manifest and split
manifest and the next `testlock lock` records it as a metadata change."""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from autoquiz.core.atomic import append_line, atomic_write_text
from benchmarks.ground_truth import (
    FIELDS,
    GT_NAME,
    REVIEW_METHODS,
    REVIEW_SCHEMA,
    REVIEWS_NAME,
    init_dataset,
    question_version_hash,
    read_ground_truth,
    read_reviews,
    review_problems,
    review_state,
)
from benchmarks.schemas.question import Question


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def load_all(root: Path) -> tuple[list[Question], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Every question (scored or not), the ground-truth records by id and the annotation log. Reads the files directly: a dataset that fails its
    own checks can still be reviewed."""
    from benchmarks.loader import read_jsonl_questions

    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    questions = read_jsonl_questions(root / manifest.get("text_file", "questions.jsonl"))
    img = manifest.get("image_file")
    if img and (root / img).is_file():
        questions += read_jsonl_questions(root / img)
    records = {str(r["question_id"]): r for r in read_ground_truth(root / manifest.get("ground_truth_file", GT_NAME))}
    return questions, records, read_reviews(root / REVIEWS_NAME)


def _entry(root: Path, q: Question, reviews: list[dict[str, Any]], action: str, **fields: Any) -> dict[str, Any]:
    seq = max((int(str(r.get("review_id", "r0"))[1:] or 0) for r in reviews if str(r.get("review_id", "")).startswith("r")), default=0) + 1
    return {
        "schema": REVIEW_SCHEMA,
        "review_id": f"r{seq:05d}",
        "question_id": q.id,
        "action": action,
        "question_sha256": question_version_hash(q, root),
        "recorded_utc": _now(),
        **fields,
    }


def _append(root: Path, entry: dict[str, Any]) -> None:
    problems = review_problems(entry)
    if problems:
        raise ValueError("; ".join(problems))
    append_line(root / REVIEWS_NAME, json.dumps(entry, ensure_ascii=False))


def record_review(
    root: Path,
    question_id: str,
    *,
    reviewer: str,
    role: str,
    method: str,
    evidence: str,
    reviewer_answer: str,
    independent_of_author: bool = False,
    reason: str = "",
    reviewed_at: str = "",
) -> dict[str, Any]:
    questions, _records, reviews = load_all(root)
    q = next((x for x in questions if x.id == question_id), None)
    if q is None:
        raise ValueError(f"no question {question_id!r}")
    decision = "confirms" if reviewer_answer.strip() == str(q.correct_answer).strip() else "disputes"
    entry = _entry(
        root,
        q,
        reviews,
        "review",
        reviewer=reviewer.strip(),
        reviewer_role=role.strip(),
        reviewed_at=reviewed_at or _now(),
        method=method,
        evidence=evidence.strip(),
        decision=decision,
        reviewer_answer=reviewer_answer.strip(),
        reason=reason.strip(),
        independent_of_author=bool(independent_of_author),
        label_at_review=q.correct_answer,
    )
    _append(root, entry)
    return entry


def propose_answer(root: Path, question_id: str, *, answer: str, reviewer: str, role: str, evidence: str, reason: str) -> dict[str, Any]:
    questions, _records, reviews = load_all(root)
    q = next((x for x in questions if x.id == question_id), None)
    if q is None:
        raise ValueError(f"no question {question_id!r}")
    entry = _entry(
        root,
        q,
        reviews,
        "answer_proposal",
        reviewer=reviewer.strip(),
        reviewer_role=role.strip(),
        reviewed_at=_now(),
        evidence=evidence.strip(),
        proposed_answer=answer.strip(),
        reason=reason.strip(),
        current_answer=q.correct_answer,
    )
    _append(root, entry)
    return entry


def apply_reviews(root: Path, dry_run: bool = False) -> list[str]:
    """Promote the records whose latest review of the current version confirms them. -> the question ids promoted. Changes nothing else."""
    questions, records, reviews = load_all(root)
    promoted: list[str] = []
    for q in questions:
        rec = records[q.id]
        if rec["verification_status"] == "independently_verified" or review_state(q, root, reviews) != "reviewed":
            continue
        latest = [
            r for r in reviews if r["question_id"] == q.id and r["action"] == "review" and r["question_sha256"] == question_version_hash(q, root)
        ][-1]
        rec.update(
            verification_status="independently_verified",
            verification_method=latest["method"],
            reviewer=latest["reviewer"],
            reviewed_at=str(latest["reviewed_at"])[:10],
        )
        promoted.append(q.id)
    if promoted and not dry_run:
        atomic_write_text(root / GT_NAME, "".join(json.dumps({k: r[k] for k in FIELDS}, ensure_ascii=False) + "\n" for r in records.values()))
        init_dataset(root)  # refreshes the manifest summary and checksum; keeps every record as it is
        from benchmarks.splits import write_split_manifest

        write_split_manifest(root)
    return promoted


def _rows(root: Path, args: argparse.Namespace) -> list[dict[str, Any]]:
    questions, records, reviews = load_all(root)
    rows = []
    for q in questions:
        state = review_state(q, root, reviews)
        row = {"question_id": q.id, "split": q.split, "status": records[q.id]["verification_status"], "review": state}
        if getattr(args, "status", "all") not in ("all", row["status"]):
            continue
        if getattr(args, "split", None) and q.split != args.split:
            continue
        if getattr(args, "reviewed", False) and state != "reviewed":
            continue
        if getattr(args, "not_reviewed", False) and state == "reviewed":
            continue
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="benchmarks.review", description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("command", choices=("list", "export", "record", "import", "propose", "history", "apply"))
    p.add_argument("file", nargs="?")
    p.add_argument("--dataset", default="benchmarks/datasets/v2")
    p.add_argument("--status", default="all", choices=("all", "independently_verified", "programmatically_verified", "author_asserted", "unverified"))
    p.add_argument("--split")
    p.add_argument("--reviewed", action="store_true")
    p.add_argument("--not-reviewed", action="store_true")
    p.add_argument("--out")
    p.add_argument("--blind", action="store_true", help="export without the current answer: the reviewer answers first")
    p.add_argument("--question-id")
    p.add_argument("--reviewer")
    p.add_argument("--role")
    p.add_argument("--method", choices=REVIEW_METHODS)
    p.add_argument("--evidence")
    p.add_argument("--reviewer-answer")
    p.add_argument("--answer")
    p.add_argument("--reason", default="")
    p.add_argument("--reviewed-at", default="")
    p.add_argument("--independent-of-author", action="store_true", help="the reviewer affirms they did not write this question")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    root = Path(args.dataset)
    try:
        if args.command == "list":
            rows = _rows(root, args)
            for r in rows:
                print(f"{r['question_id']:<14}{r['split']:<12}{r['status']:<26}{r['review']}")
            counts: dict[str, int] = {}
            for r in rows:
                counts[r["review"]] = counts.get(r["review"], 0) + 1
            print(f"{len(rows)} questions: {dict(sorted(counts.items()))}")
        elif args.command == "export":
            if not args.out:
                raise ValueError("--out is required")
            questions, records, _ = load_all(root)
            wanted = {r["question_id"] for r in _rows(root, args)}
            lines = []
            for q in questions:
                if q.id in wanted:
                    row: dict[str, Any] = {
                        "question_id": q.id,
                        "split": q.split,
                        "question": q.question,
                        "options": q.options or None,
                        "status": records[q.id]["verification_status"],
                        "question_sha256": question_version_hash(q, root),
                        "reviewer_answer": "",
                        "method": "",
                        "evidence": "",
                        "reviewer": "",
                        "role": "",
                        "independent_of_author": False,
                    }
                    if not args.blind:
                        row["current_answer"] = q.correct_answer
                    lines.append(json.dumps(row, ensure_ascii=False))
            atomic_write_text(Path(args.out), "\n".join(lines) + ("\n" if lines else ""))
            print(f"Exported {len(lines)} questions to {args.out}{' (blind)' if args.blind else ''}. Nothing was changed in the dataset.")
        elif args.command == "record":
            for k in ("question_id", "reviewer", "role", "method", "evidence", "reviewer_answer"):
                if not getattr(args, k):
                    raise ValueError(f"--{k.replace('_', '-')} is required")
            e = record_review(
                root,
                args.question_id,
                reviewer=args.reviewer,
                role=args.role,
                method=args.method,
                evidence=args.evidence,
                reviewer_answer=args.reviewer_answer,
                independent_of_author=args.independent_of_author,
                reason=args.reason,
                reviewed_at=args.reviewed_at,
            )
            print(
                f"Recorded {e['review_id']}: {e['decision']} for {e['question_id']}. The label was not changed; `apply` promotes confirmed records."
            )
        elif args.command == "import":
            if not args.file:
                raise ValueError("the filled-in export file is required")
            done = skipped = 0
            for n, line in enumerate(Path(args.file).read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not str(row.get("reviewer_answer", "")).strip():
                    skipped += 1  # not filled in: not reviewed
                    continue
                try:
                    record_review(
                        root,
                        row["question_id"],
                        reviewer=row.get("reviewer") or args.reviewer or "",
                        role=row.get("role") or args.role or "",
                        method=row.get("method") or args.method or "",
                        evidence=row.get("evidence") or args.evidence or "",
                        reviewer_answer=row["reviewer_answer"],
                        independent_of_author=bool(row.get("independent_of_author") or args.independent_of_author),
                        reason=row.get("reason", ""),
                        reviewed_at=row.get("reviewed_at", ""),
                    )
                except ValueError as e:
                    raise ValueError(f"{args.file} line {n}: {e}") from None
                done += 1
            print(f"Imported {done} reviews; {skipped} rows were left blank and count as not reviewed.")
        elif args.command == "propose":
            for k in ("question_id", "answer", "reviewer", "role", "evidence", "reason"):
                if not getattr(args, k):
                    raise ValueError(f"--{k.replace('_', '-')} is required")
            entry = propose_answer(
                root, args.question_id, answer=args.answer, reviewer=args.reviewer, role=args.role, evidence=args.evidence, reason=args.reason
            )
            print(f"Logged {entry['review_id']}: a proposed answer for {entry['question_id']}. Nothing in the dataset changed.")
        elif args.command == "history":
            if not args.question_id:
                raise ValueError("--question-id is required")
            _, _, reviews = load_all(root)
            mine = [r for r in reviews if r.get("question_id") == args.question_id]
            for r in mine:
                print(json.dumps(r, ensure_ascii=False))
            print(f"{len(mine)} entries for {args.question_id}")
        else:
            promoted = apply_reviews(root, args.dry_run)
            print(f"{'Would promote' if args.dry_run else 'Promoted'} {len(promoted)} records to independently_verified: {promoted[:10]}")
            if promoted and not args.dry_run:
                print("The labels' records changed: run `python -m benchmarks.testlock lock` to record it (a metadata change, not a test change).")
    except (ValueError, FileNotFoundError, OSError, KeyError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
