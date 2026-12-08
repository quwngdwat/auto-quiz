"""A mock experiment is changed the way a careful forger would (every hash fixed afterwards); the independent evaluator must still say FAILED.
Legacy artifacts without a configuration snapshot only get a warning."""

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from benchmarks import runner
from evaluation.evaluator import Verifier, canonical_hash

V2_DIR = Path(__file__).resolve().parent.parent / "benchmarks" / "datasets" / "v2"


@pytest.fixture(scope="module")
def pristine(tmp_path_factory):
    out = tmp_path_factory.mktemp("tamper") / "mock"
    assert runner.main(["--dataset", str(V2_DIR), "--strategy", "single,majority", "--seed", "42", "--mock", "--out-dir", str(out)]) == 0
    return out


@pytest.fixture
def exp(pristine, tmp_path):
    return Path(shutil.copytree(pristine, tmp_path / "exp"))


def edit(exp, results=None, manifest=None):
    """Change results and/or manifest, then fix every hash that covers them."""
    res = json.loads((exp / "benchmark_results.json").read_text(encoding="utf-8"))
    man = json.loads((exp / "experiment_manifest.json").read_text(encoding="utf-8"))
    if results:
        results(res)
    if manifest:
        manifest(man)
    (exp / "benchmark_results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    (exp / "benchmark_metadata.json").write_text(json.dumps(res["metadata"], indent=2, ensure_ascii=False), encoding="utf-8")
    man["files"] = {n: hashlib.sha256((exp / n).read_bytes()).hexdigest() for n in man["files"]}
    man["predictions_hash"] = canonical_hash(res["evaluations"])
    (exp / "experiment_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")


def verdict(exp):
    r = Verifier(exp).run()
    return r, [c.name for c in r.checks if c.status == "FAIL"]


def test_a_fresh_mock_run_carries_a_matching_configuration_and_is_complete(exp):
    r, bad = verdict(exp)
    assert r.verdict == "PASSED" and not bad
    names = {c.name for c in r.checks if c.status == "PASS"}
    assert {
        "config_fingerprint equals the hash of the configuration snapshot",
        "artifact has raw predictions",
        "artifact has evaluator version",
    } <= names
    assert "attempt ledger" not in " ".join(names)  # a mock run needs no ledger
    assert r.recomputed["missing_evidence"] == ["no ground-truth label is independently verified"]


def test_changing_the_configuration_after_the_run_is_caught(exp):
    edit(exp, results=lambda r: r["metadata"]["config"].update(seed=7))
    assert "config_fingerprint equals the hash of the configuration snapshot" in verdict(exp)[1]


def test_changing_the_configuration_and_its_fingerprint_in_the_results_only_is_caught(exp):
    def forge(r):
        r["metadata"]["config"]["strategies"] = ["single"]
        r["metadata"]["config_fingerprint"] = canonical_hash(r["metadata"]["config"])

    edit(exp, results=forge)
    assert "manifest and results carry the same configuration" in verdict(exp)[1]


def test_changing_the_configuration_everywhere_still_disagrees_with_what_the_run_reports(exp):
    def results(r):
        r["metadata"]["config"]["seed"] = 7
        r["metadata"]["config_fingerprint"] = canonical_hash(r["metadata"]["config"])

    def manifest(m):
        m["configuration"]["config_snapshot"]["seed"] = 7
        m["configuration"]["config_fingerprint"] = canonical_hash(m["configuration"]["config_snapshot"])
        m["configuration_hash"] = canonical_hash(m["configuration"])

    edit(exp, results, manifest)
    assert "configuration snapshot agrees on seed" in verdict(exp)[1]


def test_removing_the_snapshot_is_a_failure_not_a_legacy_warning(exp):
    edit(exp, results=lambda r: (r["metadata"].pop("config"), r["metadata"].pop("config_fingerprint")))
    assert "run configuration snapshot" in verdict(exp)[1]


def test_an_artifact_that_never_had_a_snapshot_is_legacy_and_only_warns(exp):
    def results(r):
        r["metadata"].pop("config"), r["metadata"].pop("config_fingerprint")

    def manifest(m):
        m["configuration"].pop("config_snapshot"), m["configuration"].pop("config_fingerprint")
        m["configuration_hash"] = canonical_hash(m["configuration"])

    edit(exp, results, manifest)
    r, bad = verdict(exp)
    assert not bad and r.verdict == "PASSED WITH WARNINGS"
    assert any(c.name == "run configuration snapshot" and c.status == "WARN" for c in r.checks)


def test_turning_a_mock_artifact_into_live_by_editing_metadata_is_caught(exp):
    def results(r):
        r["metadata"]["execution_mode"] = "live"
        r["metadata"]["config"]["execution_mode"] = "live"
        r["metadata"]["config_fingerprint"] = canonical_hash(r["metadata"]["config"])

    def manifest(m):
        m["evidence_class"] = "live"
        m.pop("notice", None)
        m["configuration"]["execution_mode"] = "live"
        m["configuration"]["config_snapshot"]["execution_mode"] = "live"
        m["configuration"]["config_fingerprint"] = canonical_hash(m["configuration"]["config_snapshot"])
        m["configuration_hash"] = canonical_hash(m["configuration"])

    edit(exp, results, manifest)
    r, bad = verdict(exp)
    assert r.verdict == "FAILED" and bad  # nothing a live run must have is there: no ledger, no evidence rows, no plan
    assert "live run records the plan that was confirmed" in bad


def test_editing_the_split_of_a_prediction_is_caught(exp):
    edit(exp, results=lambda r: r["evaluations"]["single"][0].update(split="validation"))
    assert "single: split of each prediction equals the dataset's" in verdict(exp)[1]


@pytest.mark.parametrize("what", ["dataset manifest", "test fingerprint", "raw predictions", "evaluation report", "evaluator version"])
def test_a_missing_part_of_the_artifact_is_reported_not_filled_in(exp, what):
    def results(r):
        if what == "test fingerprint":
            r["metadata"].pop("test_fingerprint")
        if what == "raw predictions":
            r["evaluations"] = {}

    def manifest(m):
        if what == "dataset manifest":
            m["dataset"].pop("version")
        if what == "evaluation report":
            m["files"].pop("benchmark_summary.md")
        if what == "evaluator version":
            m.pop("evaluator_version")

    edit(exp, results, manifest)
    assert f"artifact has {what}" in verdict(exp)[1]
