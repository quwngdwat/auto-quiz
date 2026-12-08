"""Checks one experiment directory against its dataset and recomputes every number from the raw predictions.

It trusts none of the runner's computed fields (correct, accuracy, intervals, p-values, evidence status). It does not import the runner.
What it can and cannot show is stated in `LIMITS` and is repeated in every report."""

import csv
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from evaluation import EVALUATOR_VERSION
from evaluation import statistics as stats

LETTERS = "ABCDEFGH"
EVIDENCE_COLUMNS = [
    "experiment_id",
    "strategy",
    "question_id",
    "provider",
    "model",
    "attempt",
    "local_correlation_id",
    "request_id",
    "request_id_source",
    "response_id",
    "timestamp_utc",
    "input_tokens",
    "output_tokens",
    "cost_usd",
    "latency_ms",
    "http_status",
    "retry_reason",
    "error",
    "verification_status",
    "phase",
    "call_seq",
    "call_final_state",
]
EVIDENCE_LEVEL_COLUMN = "evidence_level"  # added later; an older artifact without it is verified with a warning
EVIDENCE_LEVELS = {  # re-stated here on purpose: the evaluator does not import the code it checks
    "unavailable": "not_verified",
    "locally recorded only": "recorded_by_application",
    "provider metadata recorded": "provider_id_available",
}
GT_FIELDS = {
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
}
GT_METHODS_FOR = {
    "independently_verified": {"independent_human_review", "official_source_lookup"},
    "programmatically_verified": {"programmatic_check"},
    "author_asserted": {"author_assertion"},
    "unverified": {"none"},
}
LEDGER_NAME = "provider_attempt_ledger.jsonl"
LOCK_NAME = "test_lock.json"
FINAL_STATES = {"succeeded", "rate_limited", "timeout", "cancelled", "failed"}
PHASES = {"prepare", "validation", "test", "image", ""}
TRANSIENT = {500, 502, 503, 504}
ARTIFACT_STATUSES = {"locally recorded only", "provider metadata recorded", "unavailable"}  # the only ones a file alone can support
EXTERNAL_STATUSES = {"dashboard matched", "independently confirmed"}
MOCK_NOTICE = "MOCK / NOT REAL PROVIDER EVIDENCE"
SUMMARY_KEYS = ("coverage", "accuracy_all", "accuracy_answered", "precision", "recall", "macro_f1", "micro_f1")
LIMITS = (
    "Hashes show that a file was not changed after the manifest was written. They do not show that the inputs were true.",
    "Provider request IDs are checked for consistency only. No ID was matched against any provider's own records here.",
    "The ground truth is checked against the dataset file, not against the world: a wrong label in the dataset stays wrong.",
    "The test lock detects a changed test set; it does not prevent one. Whoever can edit the repository can edit the set and its lock together.",
    "The fitted-state fingerprint covers what each strategy reports as learned. It cannot see state a strategy does not report.",
    "The percentile-bootstrap intervals are recomputed with the documented method and seed; a different method would differ.",
)


@dataclass
class Check:
    name: str
    status: str  # PASS | FAIL | WARN | INFO
    detail: str = ""


@dataclass
class Verification:
    experiment: str
    experiment_id: str = ""
    execution_mode: str = ""
    checks: list[Check] = field(default_factory=list)
    recomputed: dict[str, Any] = field(default_factory=dict)

    @property
    def verdict(self) -> str:
        if any(c.status == "FAIL" for c in self.checks):
            return "FAILED"
        return "PASSED WITH WARNINGS" if any(c.status == "WARN" for c in self.checks) else "PASSED"

    def to_dict(self) -> dict[str, Any]:
        return {
            "evaluator_version": EVALUATOR_VERSION,
            "verdict": self.verdict,
            "experiment": self.experiment,
            "experiment_id": self.experiment_id,
            "execution_mode": self.execution_mode,
            "banner": MOCK_NOTICE if self.execution_mode == "mock" else "",
            "limits": list(LIMITS),
            "checks": [c.__dict__ for c in self.checks],
            "recomputed": self.recomputed,
        }


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def dataset_hash(files: list[Path]) -> str:
    """Documented rule: files sorted by name; for each, its name then its bytes with CRLF turned into LF."""
    h = hashlib.sha256()
    for p in sorted(files, key=lambda x: x.name):
        h.update(p.name.encode("utf-8"))
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def _norm_text(text: Any) -> str:
    return re.sub(r"[\W_]+", " ", str(text).casefold()).strip()


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class Verifier:
    def __init__(self, experiment: Path, dataset: Path | None = None) -> None:
        self.exp = experiment
        self.dataset_arg = dataset
        self.out = Verification(str(experiment))
        self.results: dict[str, Any] = {}
        self.meta: dict[str, Any] = {}
        self.manifest: dict[str, Any] = {}
        self.truth: dict[str, dict[str, Any]] = {}
        self.test_ids: list[str] = []
        self.rows: dict[str, dict[str, dict[str, Any]]] = {}  # strategy -> question_id -> recomputed row

    # ---- bookkeeping ----
    def add(self, status: str, name: str, detail: str = "") -> bool:
        self.out.checks.append(Check(name, status, detail))
        return status != "FAIL"

    def expect(self, cond: bool, name: str, ok: str = "", bad: str = "", severity: str = "FAIL") -> bool:
        self.add("PASS" if cond else severity, name, ok if cond else bad)
        return cond

    def same(self, name: str, got: Any, want: Any, what: str) -> None:
        close = abs(got - want) < 1e-9 if isinstance(got, int | float) and isinstance(want, int | float) else got == want
        self.expect(close, f"{what}: {name}", bad=f"recomputed {got!r}, report says {want!r}")

    # ---- entry point ----
    def run(self) -> Verification:
        if not self.load():
            return self.out
        self.files()
        self.config_checks()
        self.completeness()
        if self.load_dataset():
            self.evaluations()
            self.metrics()
            self.paired()
        self.evidence()
        self.live_plan_checks()
        self.fairness()
        self.reports()
        return self.out

    def load(self) -> bool:
        try:
            self.results = json.loads((self.exp / "benchmark_results.json").read_text(encoding="utf-8"))
            self.manifest = json.loads((self.exp / "experiment_manifest.json").read_text(encoding="utf-8"))
            self.meta = self.results["metadata"]
        except (OSError, ValueError, KeyError) as e:
            self.add("FAIL", "artifacts readable", f"benchmark_results.json / experiment_manifest.json: {type(e).__name__}: {e}")
            return False
        self.out.experiment_id = str(self.manifest.get("experiment_id", ""))
        self.out.execution_mode = str(self.meta.get("execution_mode", ""))
        return self.add("PASS", "artifacts readable", "benchmark_results.json, experiment_manifest.json")

    # ---- manifest and hashes ----
    def files(self) -> None:
        m = self.manifest
        for name, digest in (m.get("files") or {}).items():
            p = self.exp / name
            self.expect(p.is_file() and sha256_file(p) == digest, f"sha256 of {name}", bad="file missing or changed after the manifest was written")
        for must in ("benchmark_results.json", "benchmark_metadata.json", LEDGER_NAME):
            self.expect(must in (m.get("files") or {}), f"manifest lists {must}", bad="not covered by the manifest")
        self.expect(
            m.get("predictions_hash") == canonical_hash(self.results.get("evaluations")), "predictions_hash", bad="evaluations differ from the hash"
        )
        self.expect(
            m.get("configuration_hash") == canonical_hash(m.get("configuration")), "configuration_hash", bad="configuration differs from its hash"
        )
        self.expect(
            m.get("seed") == self.meta.get("seed"), "seed equal in manifest and metadata", bad=f"{m.get('seed')!r} vs {self.meta.get('seed')!r}"
        )
        self.expect(
            bool(self.out.experiment_id) and self.out.experiment_id == self.meta.get("experiment_id"),
            "experiment_id present and equal",
            bad=f"manifest {self.out.experiment_id!r}, metadata {self.meta.get('experiment_id')!r}",
        )
        expected_class = "mock" if self.out.execution_mode == "mock" else "live"
        self.expect(
            m.get("evidence_class") == expected_class,
            "evidence_class matches execution_mode",
            bad=f"{m.get('evidence_class')!r} for a {self.out.execution_mode!r} run",
        )
        self.expect(
            m.get("notice") == MOCK_NOTICE if expected_class == "mock" else "notice" not in m,
            "mock label",
            bad="mock artifact must carry the notice; live must not",
        )
        if m.get("evaluator_version") != EVALUATOR_VERSION:
            self.add("WARN", "evaluator version", f"artifact prepared for {m.get('evaluator_version')}, verified with {EVALUATOR_VERSION}")

    # ---- run configuration ----
    def config_checks(self) -> None:
        """The configuration snapshot in the results must match its fingerprint, the manifest and the numbers the run reports."""
        snap, fp = self.meta.get("config"), self.meta.get("config_fingerprint")
        mcfg = self.manifest.get("configuration") or {}
        if not snap and not fp and not mcfg.get("config_fingerprint") and not mcfg.get("config_snapshot"):
            self.add(
                "WARN",
                "run configuration snapshot",
                "legacy artifact: no configuration snapshot or fingerprint, so strategy and settings are unverified",
            )
            return
        if not isinstance(snap, dict) or not fp:  # half of it removed: not a legacy artifact, an edited one
            self.add("FAIL", "run configuration snapshot", "the snapshot or its fingerprint was removed from the results")
            return
        self.expect(
            canonical_hash(snap) == fp, "config_fingerprint equals the hash of the configuration snapshot", bad="snapshot edited after the run"
        )
        self.expect(
            mcfg.get("config_fingerprint") == fp and mcfg.get("config_snapshot") == snap,
            "manifest and results carry the same configuration",
            bad="manifest and results disagree about the configuration",
        )
        ds = snap.get("dataset") or {}
        for name, got, want in (
            ("execution_mode", snap.get("execution_mode"), self.meta.get("execution_mode")),
            ("seed", snap.get("seed"), self.meta.get("seed")),
            ("dataset checksum", ds.get("checksum"), self.meta.get("dataset_checksum")),
            ("dataset version", ds.get("version"), self.meta.get("dataset_version")),
            ("test fingerprint", ds.get("test_fingerprint"), self.meta.get("test_fingerprint")),
            ("strategies", snap.get("strategies"), self.meta.get("strategies_requested")),
            ("include_image", snap.get("include_image"), mcfg.get("include_image")),
        ):
            self.expect(got == want, f"configuration snapshot agrees on {name}", bad=f"snapshot {got!r}, run says {want!r}")

    # ---- completeness ----
    def completeness(self) -> None:
        """Every artifact must hold what a reader needs. A field that is missing is reported, never filled in."""
        m, meta, evs = self.manifest, self.meta, self.results.get("evaluations") or {}
        live, listed = self.out.execution_mode != "mock", m.get("files") or {}
        needs = {
            "dataset manifest": bool((m.get("dataset") or {}).get("version") and m.get("dataset_hash")),
            "test fingerprint": bool(meta.get("test_fingerprint")),
            "ground truth reference": bool((m.get("dataset") or {}).get("verification_breakdown")),
            "raw predictions": bool(evs) and all(e.get("model_responses") is not None for v in evs.values() for e in v),
            "usage and cost evidence": bool(evs) and all("input_tokens" in e and "cost_usd" in e for v in evs.values() for e in v),
            "evaluation report": "benchmark_summary.md" in listed and (self.exp / "benchmark_summary.md").is_file(),
            "evaluator version": bool(m.get("evaluator_version")),
        }
        if live:
            needs["attempt ledger"] = LEDGER_NAME in listed and (self.exp / LEDGER_NAME).is_file()
            needs["provider evidence CSV"] = "provider_request_evidence.csv" in listed
        for name, ok in needs.items():
            self.expect(ok, f"artifact has {name}", bad="missing, not filled in")
        missing = ["no provider-side reconciliation: nothing here was matched against a dashboard or invoice"] if live else []
        if (m.get("dataset") or {}).get("verification_breakdown", {}).get("independently_verified", 0) == 0:
            missing.append("no ground-truth label is independently verified")
        self.out.recomputed["missing_evidence"] = missing

    # ---- dataset ----
    def load_dataset(self) -> bool:
        shown = (self.manifest.get("dataset") or {}).get("path", "")
        candidates = [self.dataset_arg] if self.dataset_arg else [Path(shown), Path(__file__).resolve().parent.parent / shown]
        root = next((c for c in candidates if c and (c / "manifest.json").is_file()), None)
        if root is None:
            return self.add("FAIL", "dataset found", f"no dataset manifest at {[str(c) for c in candidates]}; pass --dataset")
        try:
            dman = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            text_file = root / dman.get("text_file", "questions.jsonl")
            text_rows = _jsonl(text_file)
            image_file = root / dman["image_file"] if dman.get("image_file") else None
            image_rows = _jsonl(image_file) if image_file and image_file.is_file() else []
            gt_file = root / dman["ground_truth_file"] if dman.get("ground_truth_file") else None
            gt_rows = _jsonl(gt_file) if gt_file and gt_file.is_file() else []
        except (OSError, ValueError) as e:
            return self.add("FAIL", "dataset readable", f"{type(e).__name__}: {e}")
        if not gt_file or not gt_rows:
            return self.add("FAIL", "ground truth file present", "the dataset has no ground_truth.jsonl: nothing says where the labels came from")
        tracked = [text_file, gt_file] + ([image_file] if image_rows and image_file else [])
        digest = dataset_hash(tracked)
        self.expect(
            digest == self.manifest.get("dataset_hash") == self.meta.get("dataset_checksum"),
            "dataset hash recomputed from the files",
            ok=digest[:16],
            bad=f"recomputed {digest[:16]}, manifest {str(self.manifest.get('dataset_hash'))[:16]}, "
            f"metadata {str(self.meta.get('dataset_checksum'))[:16]}",
        )
        if dman.get("sha256"):
            self.expect(digest == dman["sha256"], "dataset hash equals the dataset's own manifest", bad="dataset manifest sha256 differs")
        self.ground_truth_checks(text_rows + image_rows, gt_rows)
        self.split_checks(root, dman, digest, text_rows, image_rows, gt_rows)
        self.test_lock_checks(root, text_rows, image_rows, gt_rows)
        status = {r.get("question_id"): r.get("verification_status") for r in gt_rows}
        text_rows = [r for r in text_rows if status.get(r.get("id")) != "unverified"]  # unverified rows are never scored
        image_rows = [r for r in image_rows if status.get(r.get("id")) != "unverified"]
        ids = [r.get("id") for r in text_rows + image_rows]
        self.expect(len(ids) == len(set(ids)) and all(ids), "question ids unique", bad="duplicate or empty ids")
        need = ("id", "question", "correct_answer", "split", "category", "question_type")
        broken = [r.get("id") for r in text_rows + image_rows if any(not r.get(k) for k in need) or r["split"] not in ("train", "validation", "test")]
        self.expect(
            not broken,
            "ground truth fields present",
            bad=f"rows missing id/question/correct_answer/split/category/question_type or with an invalid split: {broken[:5]}",
        )
        counts = {s: sum(r.get("split") == s for r in text_rows) for s in ("train", "validation", "test")}
        want = self.meta.get("dataset_counts") or {}
        self.expect(all(counts[s] == want.get(s) for s in counts), "split counts equal the dataset files", bad=f"files {counts}, report {want}")
        self.expect(
            len(image_rows) == want.get("image_total", len(image_rows)),
            "image question count",
            bad=f"files {len(image_rows)}, report {want.get('image_total')}",
        )
        scored = {r["id"] for r in text_rows + image_rows}
        breakdown: dict[str, int] = {}
        for r in gt_rows:
            if r.get("question_id") in scored:
                breakdown[r["verification_status"]] = breakdown.get(r["verification_status"], 0) + 1
        breakdown = dict(sorted(breakdown.items()))
        self.out.recomputed["verification_breakdown"] = breakdown
        self.expect(
            breakdown == self.meta.get("verification_breakdown"),
            "verification breakdown equals the ground truth file",
            bad=f"file {breakdown}, report {self.meta.get('verification_breakdown')}",
        )
        if not breakdown.get("independently_verified"):
            self.add(
                "INFO",
                "label verification",
                f"no scored question is independently verified: {breakdown}. Accuracy rests on labels nobody else checked",
            )
        seen: dict[str, str] = {}
        leaks = []
        for r in text_rows:
            key = _norm_text(r["question"])
            if key in seen and seen[key] != r["split"]:
                leaks.append(r["id"])
            seen.setdefault(key, r["split"])
        self.expect(
            not leaks,
            "no identical question text across splits",
            bad=f"{leaks[:5]} (exact duplicates only; near-duplicates are the leakage tool's job)",
        )
        self.truth = {r["id"]: r for r in text_rows}
        self.test_ids = [r["id"] for r in text_rows if r.get("split") == "test"]
        return True

    def split_checks(
        self,
        root: Path,
        dman: dict[str, Any],
        digest: str,
        text_rows: list[dict[str, Any]],
        image_rows: list[dict[str, Any]],
        gt_rows: list[dict[str, Any]],
    ) -> None:
        """The split manifest against the question files, recomputed here: ids per split, hash per split, and what the experiment recorded."""
        name = dman.get("split_manifest_file")
        if not name or not (root / name).is_file():
            self.add("FAIL", "split manifest present", "the dataset has no split_manifest.json")
            return
        recorded = json.loads((root / name).read_text(encoding="utf-8"))
        unverified = {r["question_id"] for r in gt_rows if r.get("verification_status") == "unverified"}
        mine: dict[str, str] = {}
        bad: list[str] = []
        for kind, rows in (("splits", text_rows), ("image_splits", image_rows)):
            for split in ("train", "validation", "test"):
                ids = sorted(r["id"] for r in rows if r["split"] == split and r["id"] not in unverified)
                mine[f"{kind}:{split}"] = hashlib.sha256(json.dumps(ids, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()
                have = (recorded.get(kind) or {}).get(split) or {}
                if have.get("ids") != ids or have.get("sha256") != mine[f"{kind}:{split}"] or have.get("count") != len(ids):
                    bad.append(f"{kind}.{split}")
        if recorded.get("dataset_sha256") != digest:
            bad.append("dataset_sha256")
        self.expect(not bad, "split manifest equals the splits in the question files", ok="ids and hashes recomputed", bad=f"differs in {bad}")
        ids_all = [r["id"] for r in text_rows + image_rows if r["id"] not in unverified]
        self.expect(len(ids_all) == len(set(ids_all)), "every question is in exactly one split", bad="a question id appears twice")
        recorded_hashes = (self.manifest.get("dataset") or {}).get("split_hashes")
        self.expect(
            recorded_hashes == mine,
            "the experiment ran on the recorded splits",
            bad="split hashes in the experiment manifest differ from the dataset",
        )
        self.out.recomputed["split_hashes"] = mine

    def test_lock_checks(self, root: Path, text_rows: list[dict[str, Any]], image_rows: list[dict[str, Any]], gt_rows: list[dict[str, Any]]) -> None:
        """The test set the experiment used, the test set in the dataset and the locked one must be the same, recomputed here."""
        unverified = {r["question_id"] for r in gt_rows if r.get("verification_status") == "unverified"}
        entries = []
        for r in sorted(
            (r for r in text_rows + image_rows if r.get("split") == "test" and r.get("id") not in unverified), key=lambda r: str(r["id"])
        ):
            image = None
            if r.get("image"):
                path = root / str(r["image"])
                image = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "missing"
            entries.append(
                {
                    "id": str(r["id"]),
                    "question": str(r["question"]),
                    "options": (dict(r["options"]) if r.get("options") is not None else None) or None,
                    "correct_answer": str(r["correct_answer"]),
                    "question_type": str(r["question_type"]),
                    "category": str(r["category"]),
                    "difficulty": str(r["difficulty"]),
                    "image_sha256": image,
                }
            )
        mine = hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()
        self.out.recomputed["test_fingerprint"] = mine
        self.expect(
            self.meta.get("test_fingerprint") == mine,
            "the experiment ran on this test set",
            bad="the test fingerprint in the results differs from the dataset's",
        )
        lock_path = root / LOCK_NAME
        if not lock_path.is_file():
            self.add("FAIL", "test set locked", f"the dataset has no {LOCK_NAME}")
            return
        try:
            lock = json.loads(lock_path.read_text(encoding="utf-8"))
            history = lock["history"]
        except (OSError, ValueError, KeyError) as e:
            self.add("FAIL", "test set locked", f"{LOCK_NAME} unreadable: {type(e).__name__}: {e}")
            return
        earlier = [h.get("test_fingerprint") for h in history[:-1]]
        self.expect(
            lock.get("test_fingerprint") == mine,
            "the test set is the locked one",
            ok=mine[:16],
            bad=(
                "this experiment's test set is from an earlier dataset version in the lock history; do not compare it with the current one"
                if self.meta.get("test_fingerprint") in earlier
                else "the dataset's test questions or answers differ from the locked ones"
            ),
        )
        chain: list[str] = []
        for i, h in enumerate(history):
            if h.get("previous_fingerprint") != (history[i - 1].get("test_fingerprint") if i else None):
                chain.append(f"entry {i} does not name its predecessor")
            if not str(h.get("reason", "")).strip():
                chain.append(f"entry {i} has no reason")
            if not i:
                continue
            kind = h.get("kind", "test_changed")  # a version-1 lock has no kinds: every later entry was a test change
            before = history[i - 1]
            if kind == "test_changed":
                if h.get("dataset_version") == before.get("dataset_version"):
                    chain.append(f"entry {i} changed the test set under the same dataset version")
                if h.get("test_fingerprint") == before.get("test_fingerprint"):
                    chain.append(f"entry {i} repeats the previous fingerprint")
            elif kind in ("version_only", "train_validation_changed", "metadata_changed"):
                if h.get("test_fingerprint") != before.get("test_fingerprint"):
                    chain.append(f"entry {i} is a {kind} entry but the test fingerprint changed")
            else:
                chain.append(f"entry {i} has an unknown kind {kind!r}")
        if not history or lock.get("test_fingerprint") != history[-1].get("test_fingerprint"):
            chain.append("the lock's current fingerprint is not its last history entry")
        self.expect(not chain, "test lock history is coherent", ok=f"{len(history)} entr{'y' if len(history) == 1 else 'ies'}", bad="; ".join(chain))
        recorded = self.manifest.get("test_lock") or {}
        self.expect(
            recorded.get("test_fingerprint") == mine
            and recorded.get("history") == [{k: h.get(k) for k in ("dataset_version", "test_fingerprint", "locked_utc", "reason")} for h in history],
            "the experiment manifest records this lock",
            bad="test_lock in experiment_manifest.json differs from the dataset's lock",
        )
        self.frozen_state_checks()
        rows = (self.results.get("image_benchmark") or {}).get("rows") or []
        test_images = {r["id"] for r in image_rows if r.get("split") == "test"}
        stray = sorted({str(r.get("question_id")) for r in rows if r.get("question_id") not in test_images})
        self.expect(not stray, "image benchmark used test images only", bad=f"scored non-test images: {stray[:5]}")

    def frozen_state_checks(self) -> None:
        """What each strategy fitted must be identical before the validation pass, after it and after the test pass."""
        frozen = self.meta.get("frozen_state") or {}
        missing, changed = [], []
        for name in self.meta.get("strategies_completed") or []:
            e = frozen.get(name) or {}
            stages = [e.get(k) for k in ("after_prepare", "after_validation", "after_test")]
            if not all(isinstance(x, str) and len(x) == 64 for x in stages):
                missing.append(name)
            elif len(set(stages)) != 1 or e.get("unchanged") is not True:
                changed.append(name)
        self.expect(
            not missing and not changed,
            "fitted state unchanged by validation and test scoring",
            ok=f"{len(self.meta.get('strategies_completed') or [])} strateg{'y' if len(self.meta.get('strategies_completed') or []) == 1 else 'ies'}",
            bad=f"no fingerprint for {missing}; state changed while scoring for {changed}",
        )

    def ground_truth_checks(self, rows: list[dict[str, Any]], gt_rows: list[dict[str, Any]]) -> None:
        """The ground truth file against the question rows, from the documented rules alone."""
        by_id = {r.get("question_id"): r for r in gt_rows}
        bad: list[str] = []
        if len(by_id) != len(gt_rows):
            bad.append("duplicate record ids")
        for q in rows:
            rec = by_id.get(q["id"])
            if rec is None:
                bad.append(f"{q['id']}: no record")
                continue
            if set(rec) != GT_FIELDS:
                bad.append(f"{q['id']}: wrong fields")
                continue
            status, method = rec["verification_status"], rec["verification_method"]
            if method not in GT_METHODS_FOR.get(status, set()):
                bad.append(f"{q['id']}: status {status!r} cannot rest on method {method!r}")
            if status == "independently_verified" and not (rec["reviewer"] and rec["reviewed_at"]):
                bad.append(f"{q['id']}: independently_verified without reviewer and date")
            if status in ("author_asserted", "unverified") and rec["reviewer"]:
                bad.append(f"{q['id']}: {status} with a reviewer")
            meta = q.get("metadata") or {}
            same = (rec["question"], rec["correct_answer"], rec["domain"], rec["question_type"], rec["language"], rec["source"]) == (
                q["question"],
                q["correct_answer"],
                q["category"],
                q["question_type"],
                meta.get("language") or "unknown",
                meta.get("source") or "unknown",
            )
            if not same:
                bad.append(f"{q['id']}: differs from the question file")
            if (status == "unverified") == (meta.get("verified") is True):
                bad.append(f"{q['id']}: question's verified flag contradicts status {status}")
        bad += [f"{i}: record without a question" for i in sorted(set(by_id) - {q["id"] for q in rows}, key=str)[:3]]
        self.expect(not bad, "ground truth records match the questions and use only allowed methods", ok=f"{len(gt_rows)} records", bad=f"{bad[:3]}")

    # ---- predictions against ground truth ----
    def evaluations(self) -> None:
        interrupted = bool(self.meta.get("interrupted"))
        for strat, evs in self.results.get("evaluations", {}).items():
            ids = [e["question_id"] for e in evs]
            dup = sorted({i for i in ids if ids.count(i) > 1})
            self.expect(not dup, f"{strat}: no duplicated predictions", bad=f"{dup[:5]}")
            extra = [i for i in ids if i not in self.truth or self.truth[i]["split"] != "test"]
            self.expect(not extra, f"{strat}: only test-split questions", bad=f"{extra[:5]} are not in the test split (invalid split assignment)")
            missing = sorted(set(self.test_ids) - set(ids))
            self.expect(
                not missing,
                f"{strat}: every test question has a prediction",
                bad=f"{len(missing)} missing, e.g. {missing[:3]}",
                severity="WARN" if interrupted else "FAIL",
            )
            rows: dict[str, dict[str, Any]] = {}
            open_mismatch = 0
            wrong_truth = []
            wrong_split = [
                e["question_id"] for e in evs if e["question_id"] in self.truth and e.get("split") != self.truth[e["question_id"]]["split"]
            ]
            self.expect(not wrong_split, f"{strat}: split of each prediction equals the dataset's", bad=f"{wrong_split[:5]}")
            for e in evs:
                t = self.truth.get(e["question_id"])
                if not t or t["split"] != "test" or e["question_id"] in rows:
                    continue
                if e.get("ground_truth") != t["correct_answer"] or e.get("category") != t["category"]:
                    wrong_truth.append(e["question_id"])
                answered, pred = bool(e.get("answered")), e.get("predicted_label")
                if t["question_type"] in ("multiple_choice", "image_multiple_choice"):
                    correct = answered and pred == t["correct_answer"]
                else:
                    simple = answered and pred is not None and _norm_text(pred) == _norm_text(t["correct_answer"])
                    open_mismatch += simple != bool(e.get("correct"))
                    correct = bool(e.get("correct"))  # an open answer's equivalence is the benchmark's judgement; flagged below
                rows[e["question_id"]] = {
                    "truth": t["correct_answer"],
                    "pred": pred,
                    "answered": answered,
                    "correct": correct,
                    "category": t["category"],
                    "reported_correct": bool(e.get("correct")),
                    "ev": e,
                }
            self.expect(not wrong_truth, f"{strat}: ground truth and category equal the dataset", bad=f"{wrong_truth[:5]}")
            flipped = [q for q, r in rows.items() if r["correct"] != r["reported_correct"]]
            self.expect(
                not flipped,
                f"{strat}: 'correct' recomputed from the label and the dataset answer",
                ok=f"{len(rows)} multiple-choice/open rows agree",
                bad=f"{len(flipped)} rows differ, e.g. {flipped[:3]}",
            )
            if open_mismatch:
                self.add(
                    "WARN",
                    f"{strat}: open answers",
                    f"{open_mismatch} open-answer verdicts differ from a plain text comparison; they depend on the benchmark's own matching rule",
                )
            self.rows[strat] = rows

    # ---- metrics ----
    def metrics(self) -> None:
        seed = int(self.meta.get("seed", 42))
        for strat, rows in self.rows.items():
            summ = (self.results.get("summaries") or {}).get(strat)
            if not rows or not summ:
                continue
            evs = [r["ev"] for r in rows.values()]
            cls = stats.classification(list(rows.values()))
            got = {"evaluated_n": len(rows), **{k: cls[k] for k in SUMMARY_KEYS}}
            self.out.recomputed.setdefault(strat, {}).update(got)
            self.same("evaluated_n", len(rows), summ["evaluated_n"], strat)
            for k in SUMMARY_KEYS:
                self.same(k, cls[k], summ["classification"][k], strat)
            ci = stats.bootstrap_accuracy_ci([r["correct"] for r in rows.values()], seed)
            self.out.recomputed[strat]["accuracy_ci_95"] = ci
            self.same("accuracy_ci_95", ci, summ["classification"].get("accuracy_ci_95"), strat)
            lat = stats.latency_summary([e["latency_s"] for e in evs])
            for k, v in lat.items():
                self.same(k, v, summ["latency"][k], strat)
            reqs = sum(e["requests_count"] for e in evs)
            self.same("requests_per_question", round(reqs / len(evs), 3), summ["latency"]["requests_per_question"], strat)
            self.same("timeout_rate", round(sum(e["timeout_count"] for e in evs) / reqs, 4) if reqs else 0.0, summ["latency"]["timeout_rate"], strat)
            self.same("error_rate", round(sum(e["error_count"] for e in evs) / reqs, 4) if reqs else 0.0, summ["latency"]["error_rate"], strat)
            self.tokens_and_cost(strat, evs, summ["cost"], rows)
            conf = [
                (float(e["confidence"]), r["correct"])
                for r in rows.values()
                for e in [r["ev"]]
                if e.get("answered") and e.get("confidence") is not None
            ]
            if conf:
                cal = summ["calibration"]
                brier, ece = stats.brier_ece([min(1.0, max(0.0, c)) for c, _ in conf], [ok for _, ok in conf])
                self.same("brier", round(brier, 4), cal["brier"], strat)
                self.same("ece", round(ece, 4), cal["ece"], strat)
        self.csv_copy()
        self.model_accuracy()

    def tokens_and_cost(self, strat: str, evs: list[dict[str, Any]], cost: dict[str, Any], rows: dict[str, dict[str, Any]]) -> None:
        n = len(evs)
        for field_, key in (("input_tokens", "input_tokens"), ("output_tokens", "output_tokens")):
            known = [e[field_] for e in evs if e[field_] is not None]
            self.expect(all(v >= 0 for v in known), f"{strat}: {field_} not negative", bad="negative token count")
            self.same(key, sum(known) if len(known) == n else None, cost[key], strat)  # unknown stays None, never 0
        known_cost = [e["cost_usd"] for e in evs if e["cost_usd"] is not None]
        self.expect(all(c >= 0 for c in known_cost), f"{strat}: cost not negative", bad="negative cost")
        self.same("unknown_cost_questions", n - len(known_cost), cost["unknown_cost_questions"], strat)
        full = round(sum(known_cost), 8) if known_cost and len(known_cost) == n else None
        self.same("total_cost_usd", full, cost["total_cost_usd"], strat)
        correct = sum(r["correct"] for r in rows.values())
        self.same(
            "cost_per_correct_answer_usd",
            round(full / correct, 8) if full is not None and correct else None,
            cost["cost_per_correct_answer_usd"],
            strat,
        )

    def csv_copy(self) -> None:
        path = self.exp / "benchmark_comparison.csv"
        if not path.is_file():
            return
        for row in csv.DictReader(path.read_text(encoding="utf-8").splitlines()):
            mine = self.out.recomputed.get(row["strategy"])
            if mine and row["accuracy_all"] not in ("N/A", ""):
                self.same("accuracy_all in benchmark_comparison.csv", mine["accuracy_all"], float(row["accuracy_all"]), row["strategy"])

    def model_accuracy(self) -> None:
        """Informational: accuracy of each model on the test split, from the raw normalised key of its first reply."""
        per: dict[str, list[bool]] = {}
        seen: set[tuple[str, str]] = set()
        for rows in self.rows.values():
            for qid, r in rows.items():
                t = self.truth[qid]
                if t["question_type"] not in ("multiple_choice", "image_multiple_choice"):
                    continue
                for rec in r["ev"].get("model_responses", []):
                    key = rec.get("normalized_key")
                    if (qid, rec["model"]) in seen or not (isinstance(key, str) and key.isdigit() and 1 <= int(key) <= len(LETTERS)):
                        continue
                    seen.add((qid, rec["model"]))
                    per.setdefault(rec["model"], []).append(LETTERS[int(key) - 1] == t["correct_answer"])
        if per:
            self.out.recomputed["per_model_accuracy_valid_answers_only"] = {
                m: {"n": len(v), "accuracy": round(stats.accuracy(v), 4)} for m, v in sorted(per.items())
            }
            self.add("INFO", "per-model accuracy recomputed", "only replies that gave a valid option; failed calls are not counted here")

    # ---- paired comparisons ----
    def paired(self) -> None:
        seed = int(self.meta.get("seed", 42))
        pairs = dict(self.results.get("paired_comparisons") or {})
        for strat, summ in (self.results.get("summaries") or {}).items():
            if summ.get("baseline_comparison"):
                pairs[f"{strat} vs single"] = summ["baseline_comparison"]
        for key, rep in pairs.items():
            target, _, base = key.partition(" vs ")
            a, b = self.rows.get(base), self.rows.get(target)
            if not a or not b or set(a) != set(b):
                self.add("WARN", f"paired {key}", "cannot recompute: strategies do not cover the same questions")
                continue
            ids = sorted(a)
            mine = stats.paired_comparison([a[i]["correct"] for i in ids], [b[i]["correct"] for i in ids], seed)
            for k in ("paired_n", "accuracy_delta", "ci_95", "mcnemar_p"):
                self.same(k, mine[k], rep[k], f"paired {key}")
            for cat, row in (rep.get("by_category") or {}).items():
                in_cat = [i for i in ids if a[i]["category"] == cat]
                ok = (len(in_cat), sum(a[i]["correct"] for i in in_cat), sum(b[i]["correct"] for i in in_cat))
                self.same(f"category {cat}", ok, (row["n"], row["base_correct"], row["target_correct"]), f"paired {key}")
            self.out.recomputed.setdefault("paired", {})[key] = mine

    # ---- provider evidence ----
    def read_ledger(self) -> list[dict[str, Any]] | None:
        path = self.exp / LEDGER_NAME
        if not path.is_file():
            self.add("FAIL", f"{LEDGER_NAME} present", "missing: the record of every provider call")
            return None
        entries: list[dict[str, Any]] = []
        header = False
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            try:
                d = json.loads(line)
            except ValueError:
                self.add("FAIL", "ledger lines are JSON", f"line {n} is not valid JSON")
                return None
            if "_ledger" in d:
                header = header or n == 1
            else:
                entries.append(d)
        self.expect(header, "ledger starts with its header line", bad="no header line: cannot tell which experiment it belongs to")
        return entries

    def ledger_entry_problems(self, e: dict[str, Any]) -> list[str]:
        """Every way one call's record can contradict itself. Nothing here needs the runner."""
        bad: list[str] = []
        att = e.get("attempts") or []
        state, last = e.get("final_state"), (att[-1] if att else {})
        if state not in FINAL_STATES or e.get("phase") not in PHASES:
            bad.append("unknown final_state or phase")
        if [a.get("attempt") for a in att] != list(range(1, len(att) + 1)):
            bad.append("attempt numbers are not 1..n")
        if any(not a.get("retry_reason") for a in att[:-1]):
            bad.append("an attempt that was followed by another has no retry_reason")
        if att and last.get("retry_reason") and state != "cancelled":
            bad.append("last attempt names a retry that never happened, but the call was not cancelled")
        if state == "succeeded":
            if not att or last.get("status") != 200 or last.get("error") or e.get("error") or e.get("exception"):
                bad.append("succeeded without a final HTTP 200 or with an error")
        else:
            if not e.get("error") or not e.get("exception"):
                bad.append("a failed call must name its exception and error")
            if any(e.get(k) is not None for k in ("request_id", "response_id", "input_tokens", "output_tokens", "provider_cost_usd")):
                bad.append("a failed call carries provider ids or usage of a success")
        if state == "rate_limited" and e.get("exception") != "RateLimited":
            bad.append("rate_limited without a RateLimited exception")
        if state == "timeout" and last.get("error") != "read_timeout":
            bad.append("timeout without a read_timeout on the last attempt")
        if e.get("retries_exhausted") and not (len(att) > 1 and (last.get("status") is None or last.get("status") in TRANSIENT)):
            bad.append("retries_exhausted but the last attempt was not a transient failure after retries")
        if any(isinstance(e.get(k), int | float) and e[k] < 0 for k in ("input_tokens", "output_tokens", "provider_cost_usd")):
            bad.append("negative tokens or cost")
        return bad

    attempts_in_ledger: int | None = None

    def live_plan_checks(self) -> None:
        """A live experiment must carry the plan its user confirmed before any request was sent, and the plan must belong to this run."""
        if self.out.execution_mode == "mock":
            return
        cfg = self.manifest.get("configuration") or {}
        plan = cfg.get("live_plan")
        if not isinstance(plan, dict):
            self.add("FAIL", "live run records the plan that was confirmed", "no live_plan in the manifest configuration")
            return
        body = {k: v for k, v in plan.items() if k != "plan_id"}
        again = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()[:12]
        run = plan.get("run") or {}
        problems = []
        if again != plan.get("plan_id"):
            problems.append("the plan id does not match the plan")
        if cfg.get("live_confirmation") not in ("interactive", "confirm-plan"):
            problems.append("no confirmation is recorded")
        if (plan.get("dataset") or {}).get("sha256") != self.manifest.get("dataset_hash"):
            problems.append("the plan is for a different dataset")
        if run.get("strategies") != cfg.get("strategies") or run.get("seed") != cfg.get("seed"):
            problems.append("the plan's strategies or seed differ from the run's")
        self.expect(not problems, "live run records the plan that was confirmed", ok=f"plan {plan.get('plan_id')}", bad="; ".join(problems))
        worst, cap = plan.get("worst_case_http_requests"), run.get("max_http_requests")
        if plan.get("plan_version", 1) >= 2:  # a live run needs a proven maximum or an enforced cap (older plans had neither field)
            self.expect(
                isinstance(worst, int) or isinstance(cap, int),
                "live run had a proven request maximum or an enforced cap",
                ok=f"maximum {worst}" if isinstance(worst, int) else f"cap {cap}",
                bad="the plan has neither a provable maximum nor --max-http-requests",
            )
        if not isinstance(worst, int):
            worst = cap  # an unprovable plan is bounded by its enforced cap
        if self.attempts_in_ledger is not None and isinstance(worst, int):
            self.expect(
                self.attempts_in_ledger <= worst,
                "HTTP requests stayed within the plan's worst case",
                ok=f"{self.attempts_in_ledger} of at most {worst}",
                bad=f"{self.attempts_in_ledger} attempts recorded, the confirmed worst case was {worst} (a resume repeats the interrupted question)",
                severity="WARN",
            )

    def evidence(self) -> None:
        mock = self.out.execution_mode == "mock"
        records = [
            (s, e["question_id"], r) for s, evs in self.results.get("evaluations", {}).items() for e in evs for r in e.get("model_responses", [])
        ]
        real = [(s, q, r) for s, q, r in records if not r.get("cache_hit")]
        entries = self.read_ledger()
        rows: list[dict[str, str]] = []
        path = self.exp / "provider_request_evidence.csv"
        if not path.is_file():
            self.add("FAIL", "provider_request_evidence.csv present", "missing")
        else:
            reader = csv.DictReader(path.read_text(encoding="utf-8").splitlines())
            rows = list(reader)
            names = list(reader.fieldnames or [])
            if names == EVIDENCE_COLUMNS:
                self.add("WARN", "evidence_level column", "artifact predates evidence levels; levels are derived from verification_status")
            else:
                self.expect(names == [*EVIDENCE_COLUMNS, EVIDENCE_LEVEL_COLUMN], "evidence columns", bad=f"{reader.fieldnames}")
        statuses = {row["verification_status"] for row in rows}
        self.expect(
            statuses <= ARTIFACT_STATUSES,
            "verification_status limited to what the artifact can show",
            bad=f"{sorted(statuses - ARTIFACT_STATUSES)}: {sorted(statuses & EXTERNAL_STATUSES)} needs a match against provider records",
        )
        if rows and EVIDENCE_LEVEL_COLUMN in rows[0]:
            wrong = [r["call_seq"] for r in rows if r[EVIDENCE_LEVEL_COLUMN] != EVIDENCE_LEVELS.get(r["verification_status"])]
            self.expect(not wrong, "evidence_level follows verification_status", bad=f"calls {wrong[:5]}")
        no_id = [
            r["call_seq"] for r in rows if r["verification_status"] == "provider metadata recorded" and not (r["request_id"] or r["response_id"])
        ]
        self.expect(not no_id, "provider_id_available rows carry a provider id", bad=f"calls {no_id[:5]}")
        counts: dict[str, int] = {}
        for r in rows:
            level = EVIDENCE_LEVELS.get(r["verification_status"], "not_verified")
            counts[level] = counts.get(level, 0) + 1
        self.out.recomputed["evidence_levels"] = counts | {"externally_reconciled": 0}
        provider_ids = [r for _s, _q, r in records if r.get("request_id") or r.get("response_id")]
        if mock:
            self.expect(
                not rows and not provider_ids and not entries,
                "mock run carries no provider evidence",
                bad=f"{len(rows)} evidence rows, {len(provider_ids)} records with provider ids, {len(entries or [])} ledger calls in a mock run",
            )
        if entries is None:
            return
        n_attempts = sum(len(e.get("attempts") or []) for e in entries)
        self.attempts_in_ledger = n_attempts
        self.expect(
            len(rows) == n_attempts,
            "one evidence row per real HTTP attempt (cache hits excluded)",
            ok=f"{len(rows)} rows",
            bad=f"{len(rows)} rows, {n_attempts} attempts in the ledger",
        )
        self.expect(
            [e.get("seq") for e in entries] == list(range(1, len(entries) + 1)),
            "ledger calls numbered 1..n without gaps",
            bad="calls missing or reordered",
        )
        sessions = [e.get("session", 0) for e in entries]
        self.expect(
            sessions == sorted(sessions) and all(isinstance(x, int) and x >= 1 for x in sessions),
            "ledger sessions never go backwards",
            bad=f"{sessions[:10]}",
        )
        found = {e.get("seq"): self.ledger_entry_problems(e) for e in entries}
        found = {k: v for k, v in found.items() if v}
        self.expect(not found, "every ledger call is internally consistent", ok=f"{len(entries)} calls", bad=f"{dict(list(found.items())[:3])}")
        self.csv_matches_ledger(entries, rows)
        by_id: dict[tuple[str, str], set[Any]] = {}
        for e in entries:
            for k in ("request_id", "response_id"):
                if e.get(k):
                    by_id.setdefault((k, e[k]), set()).add(e.get("local_correlation_id"))
        reused = [k for k, v in by_id.items() if len(v) > 1]
        self.expect(not reused, "no provider id shared by two different calls", bad=f"{reused[:3]}")
        originals = {(q, r["model"]) for _s, q, r in real}
        orphans = [(s, q) for s, q, r in records if r.get("cache_hit") and (q, r["model"]) not in originals]
        self.expect(not orphans, "every cache hit has an original call in this experiment", bad=f"{orphans[:3]}")
        if not mock:
            self.predictions_match_ledger(entries, real)
            self.interruption_matches_ledger(entries)
            states: dict[str, int] = {}
            for e in entries:
                states[e["final_state"]] = states.get(e["final_state"], 0) + 1
            summary = {"calls": len(entries), "attempts": n_attempts, "by_final_state": states, "sessions": max(sessions, default=0)}
            self.out.recomputed["provider_calls"] = summary
            self.add("INFO", "provider calls in the ledger", str(summary))

    @staticmethod
    def attempt_ids(e: dict[str, Any], i: int, a: dict[str, Any]) -> tuple[str, str, str, str]:
        """The four ids of one CSV row. Only the last attempt of a successful call carries the call's own ids; an earlier one keeps what it got."""
        final_ok = i == len(e.get("attempts") or []) - 1 and e["final_state"] == "succeeded"
        return (
            e.get("local_correlation_id") or "",
            (e.get("request_id") if final_ok else a.get("request_id")) or "",
            (e.get("request_id_source") if final_ok else "") or "",
            (e.get("response_id") if final_ok else "") or "",
        )

    def csv_matches_ledger(self, entries: list[dict[str, Any]], rows: list[dict[str, str]]) -> None:
        want = [
            (
                e["seq"],
                a["attempt"],
                a["started_utc"],
                str(a["status"] if a["status"] is not None else ""),
                a.get("retry_reason", ""),
                e["phase"],
                e["strategy"],
                e["question_id"],
                e["provider"],
                e["model"],
                e["final_state"],
                *self.attempt_ids(e, i, a),
            )
            for e in entries
            for i, a in enumerate(e.get("attempts") or [])
        ]
        try:
            got = [
                (
                    int(r["call_seq"] or 0),
                    int(r["attempt"] or 0),
                    r["timestamp_utc"],
                    r["http_status"],
                    r["retry_reason"],
                    r["phase"],
                    r["strategy"],
                    r["question_id"],
                    r["provider"],
                    r["model"],
                    r["call_final_state"],
                    r["local_correlation_id"],
                    r["request_id"],
                    r["request_id_source"],
                    r["response_id"],
                )
                for r in rows
            ]
        except ValueError:
            got = []
        self.expect(got == want, "evidence CSV rows equal the ledger's attempts, in order", bad="the CSV and the ledger describe different attempts")

    def predictions_match_ledger(self, entries: list[dict[str, Any]], real: list[tuple[str, str, dict[str, Any]]]) -> None:
        sent: dict[tuple[str, str, str], set[str]] = {}
        last_state: dict[tuple[str, str, str], str] = {}
        for e in entries:
            if e["phase"] != "test":
                continue
            key = (e["strategy"], e["question_id"], f"{e['provider']}/{e['model']}")
            sent.setdefault(key, set()).update(a["started_utc"] for a in e.get("attempts") or [])
            last_state[key] = e["final_state"]
        missing = [
            (s, q, r["model"]) for s, q, r in real for a in r.get("attempts") or [] if a["started_utc"] not in sent.get((s, q, r["model"]), set())
        ]
        self.expect(not missing, "every attempt in the predictions is in the ledger", bad=f"{len(missing)} attempts, e.g. {missing[:2]}")
        hidden = []
        for (strat, qid, model), state in last_state.items():
            ev = next((e for e in self.results.get("evaluations", {}).get(strat, []) if e["question_id"] == qid), None)
            if ev is None or state == "succeeded":
                continue
            rec = [r for r in ev.get("model_responses", []) if r["model"] == model and not r.get("cache_hit")]
            if rec and not any(r.get("error") for r in rec):
                hidden.append((strat, qid, model))
        ids = {
            (
                e["strategy"],
                e["question_id"],
                f"{e['provider']}/{e['model']}",
                e.get("local_correlation_id"),
                e.get("request_id"),
                e.get("response_id"),
            )
            for e in entries
            if e["phase"] == "test" and e["final_state"] == "succeeded"
        }
        forged = [
            (s, q, r["model"])
            for s, q, r in real
            if (r.get("request_id") or r.get("response_id"))
            and (s, q, r["model"], r.get("local_correlation_id"), r.get("request_id"), r.get("response_id")) not in ids
        ]
        self.expect(not forged, "provider ids in the predictions are the ledger's ids", bad=f"{len(forged)} records, e.g. {forged[:2]}")
        self.expect(not hidden, "a call that failed last is recorded as a failure in its prediction", bad=f"{hidden[:3]} show no error")

    def interruption_matches_ledger(self, entries: list[dict[str, Any]]) -> None:
        if not self.meta.get("interrupted"):
            return
        at = self.meta.get("interruption") or {}
        self.expect(bool(at.get("kind") and at.get("strategy") and at.get("phase")), "an interrupted run says where and why", bad=f"{at}")
        if at.get("phase") == "test":
            done = {e["question_id"] for e in self.results.get("evaluations", {}).get(at.get("strategy"), [])}
            self.expect(
                at.get("question_id") not in done,
                "the interrupted question is not counted as a prediction",
                bad=f"{at.get('question_id')} is in the results",
            )
        if at.get("kind") == "RateLimited":
            where = (at.get("strategy"), at.get("phase"), at.get("question_id"))
            hit = [e for e in entries if e["exception"] == "RateLimited" and (e["strategy"], e["phase"], e["question_id"]) == where]
            self.expect(bool(hit), "a RateLimited interruption is backed by a RateLimited call in the ledger", bad="no such call recorded")

    # ---- fair comparison ----
    def fairness(self) -> None:
        groups: dict[tuple[str, str], set[tuple[Any, Any]]] = {}
        for evs in self.results.get("evaluations", {}).values():
            for e in evs:
                for r in e.get("model_responses", []):
                    if not r.get("error"):
                        groups.setdefault((e["question_id"], r["model"]), set()).add((r.get("raw_answer"), r.get("normalized_key")))
        differing = [k for k, v in groups.items() if len(v) > 1]
        shared = bool((self.manifest.get("configuration") or {}).get("shared_responses"))
        if shared:
            self.expect(
                not differing,
                "strategies read the same model outputs (shared responses)",
                bad=f"{len(differing)} (question, model) pairs differ, e.g. {differing[:2]}",
            )
        else:
            self.expect(
                not differing,
                "strategies read the same model outputs",
                bad=f"{len(differing)} (question, model) pairs got different replies per strategy: paired comparisons are not like for like",
                severity="WARN",
            )

    # ---- written reports ----
    def reports(self) -> None:
        md = self.exp / "benchmark_summary.md"
        if md.is_file():
            has_mock = "MOCK SIMULATION" in md.read_text(encoding="utf-8")
            self.expect(
                has_mock == (self.out.execution_mode == "mock"),
                "summary header matches execution mode",
                bad=f"mode {self.out.execution_mode!r}, mock label present: {has_mock}",
            )
