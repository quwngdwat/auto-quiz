"""P1.5: the verification workflow needs no credential, makes no live call, and every command it runs really works on this repository.
YAML is read with plain text rules so the tests need nothing beyond the dev dependencies."""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
WORKFLOW = REPO / ".github" / "workflows" / "verify-experiment.yml"
TEXT = WORKFLOW.read_text(encoding="utf-8")
CODE = "\n".join(re.sub(r"\s#.*$", "", line) for line in TEXT.splitlines() if not line.lstrip().startswith("#"))  # comments may mention secrets
PROVIDER_KEYS = ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY", "COHERE_API_KEY")


def commands():
    """Every `python -m ...` the workflow runs, with the loop variables of the evaluator step filled in for each committed experiment."""
    out = []
    for line in CODE.splitlines():
        m = re.search(r"(python -m (?:benchmarks|evaluation)\.\S+.*)$", line.strip())
        if m:
            out.append(m.group(1))
    return out


def test_it_uses_no_secret_and_no_provider_key_except_to_refuse_one():
    assert "secrets." not in CODE and "${{ secrets" not in CODE
    assert "pull_request_target" not in CODE
    for key in PROVIDER_KEYS:
        assert CODE.count(key) == 1, key  # only in the guard step that fails when a key is present
    guard = CODE[CODE.index("Make sure no provider credential") : CODE.index("actions/setup-python")]
    assert all(k in guard for k in PROVIDER_KEYS) and "exit 1" in guard
    assert not re.search(r"^\s*env:", CODE, re.M)


@pytest.mark.skipif(sys.platform == "win32" or not shutil.which("bash"), reason="the workflow's shell steps run on ubuntu")
def test_the_credential_guard_really_refuses_a_key_and_accepts_none(tmp_path):
    lines = TEXT.splitlines()
    start = next(i for i, line in enumerate(lines) if "Make sure no provider credential" in line)
    body = []
    for line in lines[start + 2 :]:  # skip the step name and `run: |`
        if line.startswith("      - "):
            break
        body.append(line.strip() and line[10:])
    script = "set -eo pipefail\n" + "\n".join(body)
    base = {k: v for k, v in os.environ.items() if k not in PROVIDER_KEYS}
    assert subprocess.run(["bash", "-c", script], env=base, capture_output=True).returncode == 0
    for key in PROVIDER_KEYS:
        refused = subprocess.run(["bash", "-c", script], env={**base, key: "x"}, capture_output=True, text=True)
        assert refused.returncode == 1 and key in refused.stdout


def test_it_can_only_read_the_repository():
    perms = re.search(r"^permissions:\n((?:[ ]{2}.+\n)+)", TEXT, re.M)[1]
    assert perms.strip() == "contents: read"


def test_it_never_runs_the_benchmark_or_a_live_mode():
    assert "benchmarks.runner" not in CODE and "--live" not in CODE and "--confirm-plan" not in CODE
    assert "git push" not in CODE and "git commit" not in CODE and "gh release" not in CODE


def test_it_runs_every_check_the_phase_asks_for():
    for needed in (
        "evaluation.verify_experiment",  # manifest, SHA-256, recomputed metrics, ledger, report consistency
        "benchmarks.splits check",
        "benchmarks.ground_truth check",
        "benchmarks.testlock check",
        "benchmarks.leakage",
    ):
        assert needed in CODE, needed
    assert "--strict" in CODE and "no experiment_manifest.json under experiments/" in CODE  # an empty folder must not pass


def test_the_evaluator_runs_before_anything_is_installed():
    assert CODE.index("evaluation.verify_experiment") < CODE.index("pip install -e .")


def test_the_job_is_bounded_and_reports_are_uploaded_even_after_a_failure():
    assert "timeout-minutes:" in CODE and "if: always()" in CODE and "actions/upload-artifact@v4" in CODE


def test_the_workflow_file_parses_as_yaml_with_the_expected_shape():
    yaml = pytest.importorskip("yaml")
    doc = yaml.safe_load(TEXT)
    triggers = doc.get(True) or doc["on"]  # PyYAML reads the bare key `on` as True
    assert set(triggers) == {"push", "pull_request", "workflow_dispatch"}
    steps = doc["jobs"]["verify"]["steps"]
    assert steps[0]["uses"] == "actions/checkout@v4" and doc["permissions"] == {"contents": "read"}
    assert all("run" in s or "uses" in s for s in steps)


def run(args, **kw):
    env = {**os.environ, "PYTHONPATH": "src"}
    for key in PROVIDER_KEYS:
        env.pop(key, None)
    return subprocess.run([sys.executable, *args], cwd=REPO, capture_output=True, text=True, env=env, timeout=120, **kw)


def test_the_dataset_commands_pass_on_this_repository_exactly_as_the_workflow_runs_them():
    dataset_commands = [c for c in commands() if "verify_experiment" not in c and "--experiment" not in c]
    assert len(dataset_commands) == 4
    for command in dataset_commands:
        result = run(command.split()[1:])
        assert result.returncode == 0, f"{command}\n{result.stdout}\n{result.stderr}"


def test_the_evaluator_step_passes_on_every_committed_experiment(tmp_path):
    folders = sorted(p.parent for p in (REPO / "experiments").glob("*/experiment_manifest.json"))
    assert folders, "the workflow fails when there is nothing to verify, so the repository must keep a sample"
    for folder in folders:
        out = tmp_path / folder.name
        result = run(["-m", "evaluation.verify_experiment", "--experiment", str(folder), "--out", str(out), "--strict"])
        assert result.returncode == 0, f"{folder.name}\n{result.stdout}"
        assert (out / "verification_report.md").is_file()


def test_the_evaluator_step_fails_a_changed_experiment(tmp_path):
    folder = next((REPO / "experiments").glob("*/experiment_manifest.json")).parent
    copy = Path(shutil.copytree(folder, tmp_path / "exp", ignore=shutil.ignore_patterns("verification")))
    (copy / "benchmark_summary.md").write_text("edited after the run", encoding="utf-8")
    assert run(["-m", "evaluation.verify_experiment", "--experiment", str(copy), "--out", str(tmp_path / "o"), "--strict"]).returncode == 1
