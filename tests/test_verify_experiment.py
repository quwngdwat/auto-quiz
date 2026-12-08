"""The independent evaluator must catch every way an experiment folder can be changed after the runner wrote it,
including a careful forger who also fixes the hashes: the recomputation from raw predictions is what has to fail then."""

import ast
import copy
import csv
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from benchmarks import runner
from evaluation import statistics as stats
from evaluation import verify_experiment
from evaluation.evaluator import EVIDENCE_COLUMNS, MOCK_NOTICE, Verifier, canonical_hash

REPO = Path(__file__).resolve().parent.parent
V2_DIR = REPO / "benchmarks" / "datasets" / "v2"


@pytest.fixture(scope="module")
def pristine(tmp_path_factory):
    out = tmp_path_factory.mktemp("exp") / "mock"
    assert runner.main(["--dataset", str(V2_DIR), "--strategy", "single,majority,weighted", "--seed", "42", "--mock", "--out-dir", str(out)]) == 0
    return out


@pytest.fixture
def exp(pristine, tmp_path):
    return Path(shutil.copytree(pristine, tmp_path / "exp"))


def load(exp):
    return json.loads((exp / "benchmark_results.json").read_text(encoding="utf-8"))


def save(exp, results, rehash=True):
    """Write the results back. rehash=True plays a forger who also updates the manifest, so only recomputation can notice."""
    (exp / "benchmark_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    if rehash:
        man = json.loads((exp / "experiment_manifest.json").read_text(encoding="utf-8"))
        man["files"] = {n: hashlib.sha256((exp / n).read_bytes()).hexdigest() for n in man["files"]}
        man["predictions_hash"] = canonical_hash(results["evaluations"])
        (exp / "experiment_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")


def failed(exp):
    r = Verifier(exp).run()
    return r, [c.name for c in r.checks if c.status == "FAIL"]


def test_untouched_mock_experiment_passes_and_is_labelled_mock(exp, capsys):
    result = Verifier(exp).run()
    assert result.verdict == "PASSED", [c for c in result.checks if c.status in ("FAIL", "WARN")]
    assert result.to_dict()["banner"] == MOCK_NOTICE
    assert verify_experiment.main(["--experiment", str(exp), "--out", str(exp / "v")]) == 0
    assert MOCK_NOTICE in capsys.readouterr().out
    report = (exp / "v" / "verification_report.md").read_text(encoding="utf-8")
    assert MOCK_NOTICE in report and "do not show that the inputs were true" in report
    assert json.loads((exp / "v" / "verification_report.json").read_text(encoding="utf-8"))["verdict"] == "PASSED"


def test_changed_file_is_caught_by_its_hash(exp):
    (exp / "benchmark_summary.md").write_text("MOCK SIMULATION edited", encoding="utf-8")
    _, bad = failed(exp)
    assert "sha256 of benchmark_summary.md" in bad


def test_forged_accuracy_is_caught_even_when_the_manifest_is_rehashed(exp):
    res = load(exp)
    res["summaries"]["single"]["classification"]["accuracy_all"] = 0.99
    save(exp, res)
    _, bad = failed(exp)
    assert "single: accuracy_all" in bad
    assert not any(n.startswith("sha256 of") for n in bad)  # the hashes were fixed; recomputation is what caught it


def test_flipped_correct_flag_is_caught(exp):
    res = load(exp)
    row = next(e for e in res["evaluations"]["single"] if e["answered"])
    row["correct"] = not row["correct"]
    save(exp, res)
    _, bad = failed(exp)
    assert "single: 'correct' recomputed from the label and the dataset answer" in bad


def test_changed_ground_truth_in_predictions_is_caught(exp):
    res = load(exp)
    res["evaluations"]["single"][0]["ground_truth"] = "Z"
    save(exp, res)
    _, bad = failed(exp)
    assert "single: ground truth and category equal the dataset" in bad


def test_missing_and_duplicated_predictions_are_caught(exp):
    res = load(exp)
    dropped = res["evaluations"]["majority"].pop()
    res["evaluations"]["single"].append(copy.deepcopy(res["evaluations"]["single"][0]))
    save(exp, res)
    r, bad = failed(exp)
    assert "majority: every test question has a prediction" in bad and "single: no duplicated predictions" in bad
    assert dropped["question_id"] in next(c.detail for c in r.checks if c.name == "majority: every test question has a prediction")


def test_prediction_on_a_non_test_question_is_caught(exp):
    train_id = next(json.loads(x)["id"] for x in (V2_DIR / "questions.jsonl").read_text(encoding="utf-8").splitlines() if '"split": "train"' in x)
    res = load(exp)
    res["evaluations"]["single"][0]["question_id"] = train_id
    save(exp, res)
    _, bad = failed(exp)
    assert "single: only test-split questions" in bad


def test_mock_run_with_a_provider_id_or_evidence_row_is_caught(exp):
    res = load(exp)
    rec = res["evaluations"]["single"][0]["model_responses"][0]
    rec["request_id"] = "req_made_up"
    save(exp, res)
    _, bad = failed(exp)
    assert "mock run carries no provider evidence" in bad


def test_evidence_status_that_needs_a_dashboard_is_rejected(exp):
    row = dict.fromkeys(EVIDENCE_COLUMNS, "")
    row.update(verification_status="dashboard matched", attempt="1")
    with (exp / "provider_request_evidence.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=EVIDENCE_COLUMNS)
        w.writeheader()
        w.writerow(row)
    _, bad = failed(exp)
    assert "verification_status limited to what the artifact can show" in bad
    assert "one evidence row per real HTTP attempt (cache hits excluded)" in bad


def test_wrong_dataset_is_caught_by_the_recomputed_hash(exp, tmp_path):
    other = Path(shutil.copytree(V2_DIR, tmp_path / "ds"))
    text = other / "questions.jsonl"
    text.write_text(text.read_text(encoding="utf-8").replace("\n", "\n\n", 1) + " ", encoding="utf-8")
    assert verify_experiment.main(["--experiment", str(exp), "--dataset", str(other)]) == 1


def test_unknown_tokens_stay_unknown_not_zero(exp):
    res = load(exp)
    cost = res["summaries"]["single"]["cost"]
    cost["input_tokens"] = 0  # a forger turning 'unknown' into 0 would make the run look cheaper
    save(exp, res)
    _, bad = failed(exp)
    assert "single: input_tokens" in bad


def test_cli_exit_codes(exp, tmp_path, capsys):
    assert verify_experiment.main(["--experiment", str(tmp_path / "nowhere")]) == 2
    assert verify_experiment.main(["--experiment", str(exp)]) == 0
    res = load(exp)
    res["summaries"]["single"]["classification"]["accuracy_all"] = 0.5
    save(exp, res)
    assert verify_experiment.main(["--experiment", str(exp)]) == 1
    assert "FAILED" in capsys.readouterr().out


def test_unreadable_experiment_is_reported_not_raised(tmp_path):
    (tmp_path / "benchmark_results.json").write_text("{not json", encoding="utf-8")
    assert verify_experiment.main(["--experiment", str(tmp_path)]) == 1


def test_evaluator_does_not_import_the_code_it_checks():
    """Independence is structural: nothing under evaluation/ may import the runner, the strategies or the app."""
    banned = ("benchmarks", "autoquiz")
    for path in (REPO / "evaluation").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            assert not [n for n in names if n.split(".")[0] in banned], f"{path.name} imports {names}"


def test_statistics_match_hand_computed_values():
    assert stats.mcnemar_exact([True] * 3 + [False], [False] * 3 + [True]) == pytest.approx(0.625)  # 2 * P(X <= 1), X ~ Bin(4, 1/2)
    assert stats.mcnemar_exact([True, False], [True, False]) == 1.0
    flags = [True, False, True, True, False, True, True, True, False, True]
    assert stats.bootstrap_accuracy_ci(flags, 42) == stats.bootstrap_accuracy_ci(flags, 42)
    assert stats.bootstrap_accuracy_ci([], 42) is None
    assert stats.percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.5
