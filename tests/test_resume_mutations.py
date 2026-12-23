"""Phase A mutation tests: every change that can alter a result must change the fingerprint, and a checkpoint that cannot be proven
compatible must be refused. Source cases mutate a copy of the real tree; tests/fp_child.py prints the fingerprint of a tree in a fresh
interpreter, so nothing is patched in-process."""

import copy
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from benchmarks import evaluator as ev
from benchmarks import run_config
from benchmarks.cost_tracker import load_pricing
from benchmarks.loader import load_dataset
from benchmarks.run_config import ResumeRejected, build_run_config, canonical_json, check_resume, checkpoint_header, config_fingerprint

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
V2 = REPO / "benchmarks" / "datasets" / "v2"


def child_run(tree, extra="-", dataset=None, cwd=None, env=None):
    args = [sys.executable, "-I", str(HERE / "fp_child.py"), str(tree), extra] + ([str(dataset)] if dataset else [])
    p = subprocess.run(args, capture_output=True, text=True, timeout=300, cwd=cwd, env=env)
    assert p.returncode == 0, p.stderr[-600:]
    return json.loads(p.stdout.strip().splitlines()[-1])


def child(tree, extra="-", dataset=None):
    return child_run(tree, extra, dataset)["fp"]


@pytest.fixture(scope="module")
def base_fp():
    return child(REPO)


@pytest.fixture
def tree(tmp_path):
    dst = tmp_path / "t"
    shutil.copytree(REPO, dst, ignore=shutil.ignore_patterns("__pycache__", ".git", "reports", ".mypy_cache"))
    return dst


def edit(tree, rel, old, new):
    f = tree / rel
    text = f.read_text(encoding="utf-8")
    assert text.count(old) == 1
    f.write_text(text.replace(old, new), encoding="utf-8")


SOURCE_EDITS = {
    "implementation_same_name": ("benchmarks/strategies/majority_voting.py", "if not valid_votes:", "if len(valid_votes) < 2:"),
    "normalize_prediction": (
        "benchmarks/strategies/base.py",
        "answer_key(parsed) == answer_key(q.correct_answer)",
        "answer_key(parsed)[:3] == answer_key(q.correct_answer)[:3]",
    ),
    "answer_key": (
        "src/autoquiz/engine/normalization.py",
        "    return loose_key(ans)\n\n\ndef parse_options",
        "    return loose_key(ans).upper()\n\n\ndef parse_options",
    ),
    "weighted_voting_tie_break": ("benchmarks/strategies/weighted_voting.py", "-voting.wt(x[0])", "voting.wt(x[0])"),
    "adaptive_prior_strength": ("src/autoquiz/engine/adaptive.py", "prior_strength: float = 8.0", "prior_strength: float = 1.0"),
    "provider_endpoint": (
        "src/autoquiz/core/config.py",
        "https://api.groq.com/openai/v1/chat/completions",
        "https://other.example/v1/chat/completions",
    ),
    "prompt_format": ("benchmarks/schemas/question.py", 'f"{i}) {text}"', 'f"{i}. {text}"'),
    "uncommitted_comment_only": ("benchmarks/strategies/majority_voting.py", "import random\n", "import random  # uncommitted local edit\n"),
}


@pytest.mark.parametrize("case", SOURCE_EDITS)
def test_a_source_change_changes_the_fingerprint(case, tree, base_fp):
    edit(tree, *SOURCE_EDITS[case])
    assert child(tree) != base_fp


def test_a_tree_the_resume_does_not_use_does_not_change_it(tree, base_fp):
    builder = tree / "benchmarks" / "build_v2_dataset.py"  # a dataset builder never runs in a benchmark
    builder.write_text(builder.read_text(encoding="utf-8") + "\n# touched\n", encoding="utf-8")
    assert child(tree) == base_fp


def test_a_dependency_version_changes_the_fingerprint(base_fp, tmp_path):
    dist = tmp_path / "requests-99.0.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: requests\nVersion: 99.0.0\n")
    (dist / "RECORD").write_text("")
    assert child(REPO, extra=str(tmp_path)) != base_fp


def _config(mutate):
    ds = load_dataset(V2)
    pricing = load_pricing()
    strategies = ev.build_strategies(["majority", "weighted"], {"groq": "k"}, pricing, ds.path, seed=1)
    mutate(strategies)
    return build_run_config(
        ds, strategies, mock=True, seed=1, include_image=False, pricing=pricing, keys={"groq": "k"}, domain_source="classifier", share_responses=False
    )


def test_swapping_models_between_strategies_changes_the_fingerprint():
    def first(strategies):
        models = list(strategies[0].targets)
        strategies[0].targets, strategies[1].targets = models[:2], models[2:]

    def swapped(strategies):
        models = list(strategies[0].targets)
        strategies[0].targets, strategies[1].targets = models[2:], models[:2]

    a, b = _config(first), _config(swapped)
    assert a["targets"] == b["targets"]  # the union of models is the same
    assert config_fingerprint(a) != config_fingerprint(b)


def _change_train_image(dd):
    ds = load_dataset(V2)
    question = next(q for q in ds.image_questions if q.split == "train")
    image = dd / question.image
    image.write_bytes(image.read_bytes() + b"\0")
    from benchmarks.dataset import images_sha256
    from benchmarks.loader import read_jsonl_questions

    manifest = json.loads((dd / "manifest.json").read_text())
    manifest["images_sha256"] = images_sha256(dd, read_jsonl_questions(dd / "image_questions.jsonl"))  # re-stamped, as an attacker would
    (dd / "manifest.json").write_text(json.dumps(manifest))


def _edit_ground_truth(dd):
    path = dd / "ground_truth.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[0])
    record["notes"] = "x"
    lines[0] = json.dumps(record, ensure_ascii=False)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _edit_manifest_prose(dd):
    manifest = json.loads((dd / "manifest.json").read_text())
    manifest["target_note"] = "edited prose"
    (dd / "manifest.json").write_text(json.dumps(manifest))


def test_a_changed_train_image_changes_the_fingerprint(tree, base_fp):
    dd = tree / "benchmarks/datasets/v2"
    _change_train_image(dd)
    assert child(tree, dataset=dd) != base_fp


def test_a_ground_truth_edit_with_the_old_checksum_is_refused_by_the_loader(tree):
    dd = tree / "benchmarks/datasets/v2"
    _edit_ground_truth(dd)
    with pytest.raises(AssertionError, match="checksum mismatch"):
        child(tree, dataset=dd)


def test_manifest_prose_is_not_a_result_input(tree, base_fp):
    dd = tree / "benchmarks/datasets/v2"
    _edit_manifest_prose(dd)
    assert child(tree, dataset=dd) == base_fp


# ---- the checkpoint file ----
@pytest.fixture(scope="module")
def ckpt_dir():
    out = Path(tempfile.mkdtemp())
    code = (
        f"import sys; sys.path[:0] = [{str(REPO / 'src')!r}, {str(REPO)!r}]; from benchmarks.runner import main; "
        f"raise SystemExit(main(['--mock', '--strategy', 'single,majority', '--seed', '1', '--out-dir', {str(out)!r}, '--dataset', {str(V2)!r}]))"
    )
    p = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, cwd=REPO, timeout=900)
    assert p.returncode == 0, p.stderr[-400:]
    return out


@pytest.fixture(scope="module")
def ckpt(ckpt_dir):
    lines = (ckpt_dir / "checkpoint.jsonl").read_text(encoding="utf-8").splitlines()
    return json.loads(lines[0])["_meta"], lines[1:]


def head(meta):
    return json.dumps({"_meta": meta})


def load(lines, current):
    path = Path(tempfile.mkdtemp()) / "c.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ev._load_checkpoint(path, current)


def restamped(meta, mutate):
    out = copy.deepcopy(meta)
    mutate(out["config"])
    out["config_fingerprint"] = config_fingerprint(out["config"])
    return out


def test_an_untouched_checkpoint_resumes(ckpt):
    meta, rows = ckpt
    assert len(load([head(meta)] + rows, meta["config"])) == len(rows)


@pytest.mark.parametrize("missing", ["config", "config_fingerprint"])
def test_a_header_without_its_config_or_fingerprint_is_refused(ckpt, missing):
    meta, rows = ckpt
    broken = copy.deepcopy(meta)
    del broken[missing]
    with pytest.raises(ResumeRejected):
        load([head(broken)] + rows, meta["config"])


def test_rows_without_a_header_line_are_refused(ckpt):
    meta, rows = ckpt
    with pytest.raises(ResumeRejected):
        load(rows, meta["config"])


@pytest.mark.parametrize("key", ["retry", "pricing", "prompt_version", "dataset", "strategies", "strategy_map", "source", "runtime", "endpoints"])
def test_a_snapshot_field_removed_and_restamped_is_refused(ckpt, key):
    meta, rows = ckpt
    with pytest.raises(ResumeRejected):
        load([head(restamped(meta, lambda c: c.pop(key)))] + rows, meta["config"])


@pytest.mark.parametrize("bad", [[], "x", 5])
def test_a_header_of_the_wrong_type_is_a_designed_refusal_not_a_crash(ckpt, bad):
    meta, rows = ckpt
    with pytest.raises(ResumeRejected):
        load([json.dumps({"_meta": bad})] + rows, meta["config"])


def test_a_fingerprint_or_a_snapshot_edited_alone_is_refused(ckpt):
    meta, rows = ckpt
    wrong_fingerprint = copy.deepcopy(meta)
    wrong_fingerprint["config_fingerprint"] = "0" * 64
    wrong_snapshot = copy.deepcopy(meta)
    wrong_snapshot["config"]["seed"] = 999
    for header in (wrong_fingerprint, wrong_snapshot):
        with pytest.raises(ResumeRejected, match="edited"):
            load([head(header)] + rows, meta["config"])


def test_a_consistent_edit_to_another_config_names_the_field(ckpt):
    meta, rows = ckpt
    with pytest.raises(ResumeRejected, match="seed"):
        load([head(restamped(meta, lambda c: c.update(seed=999)))] + rows, meta["config"])


def test_the_rejection_names_the_source_file_that_changed(ckpt):
    meta, rows = ckpt
    current = copy.deepcopy(meta["config"])
    name = next(iter(current["source"]["files"]))
    current["source"]["files"][name] = "0" * 64
    with pytest.raises(ResumeRejected, match=name.replace(".", r"\.")):
        load([head(meta)] + rows, current)


def test_an_old_header_then_rows_then_a_matching_header_is_refused(ckpt):
    meta, rows = ckpt
    old = restamped(meta, lambda c: c.update(seed=7))
    with pytest.raises(ResumeRejected, match="first line"):
        load([head(old)] + rows + [head(meta)], meta["config"])


def test_the_header_must_be_the_first_line(ckpt):
    meta, rows = ckpt
    with pytest.raises(ResumeRejected, match="first line"):
        load(rows + [head(meta)], meta["config"])


def test_a_header_rewritten_over_foreign_rows_is_refused(ckpt):
    meta, rows = ckpt
    foreign = [json.dumps({**json.loads(r), "predicted_label": "Z"}) for r in rows]
    with pytest.raises(ResumeRejected, match="integrity hash"):
        load([head(meta)] + foreign, meta["config"])


@pytest.mark.xfail(strict=True, reason="Documented limit: the hashes are unkeyed, so whoever can write the file can recompute every row hash.")
def test_a_full_rehash_forgery_is_refused(ckpt):
    meta, rows = ckpt
    forged = []
    for r in rows:
        row = json.loads(r)
        row.pop("row_hash")
        row["correct"] = not row["correct"]
        row["row_hash"] = ev._row_hash(meta["config_fingerprint"], row)
        forged.append(json.dumps(row))
    with pytest.raises(ResumeRejected):
        load([head(meta)] + forged, meta["config"])


def test_edited_rows_are_refused(ckpt):
    meta, rows = ckpt
    flipped = [json.dumps({**json.loads(r), "correct": not json.loads(r)["correct"]}) for r in rows]
    with pytest.raises(ResumeRejected, match="integrity hash"):
        load([head(meta)] + flipped, meta["config"])


def test_a_row_without_a_hash_is_refused(ckpt):
    meta, rows = ckpt
    bare = {k: v for k, v in json.loads(rows[0]).items() if k != "row_hash"}
    with pytest.raises(ResumeRejected, match="no integrity hash"):
        load([head(meta), json.dumps(bare)], meta["config"])


def test_a_row_of_a_strategy_outside_the_configuration_is_refused(ckpt):
    meta, rows = ckpt
    row = json.loads(rows[0])
    row.pop("row_hash")
    row["strategy"] = "ghost"
    row["row_hash"] = ev._row_hash(meta["config_fingerprint"], {k: v for k, v in row.items() if k != "row_hash"})
    with pytest.raises(ResumeRejected, match="not in this configuration"):
        load([head(meta), json.dumps(row)], meta["config"])


def test_a_truncated_last_row_is_tolerated_by_design(ckpt):
    meta, rows = ckpt
    assert len(load([head(meta)] + rows + ["{truncated"], meta["config"])) == len(rows)


def test_an_unsupported_schema_version_is_named(ckpt):
    meta, rows = ckpt
    with pytest.raises(ResumeRejected, match="Unsupported config schema_version 99"):
        load([head(restamped(meta, lambda c: c.update(schema_version=99)))] + rows, meta["config"])


def test_a_schema_1_checkpoint_is_refused_and_left_untouched(ckpt, tmp_path):
    meta, rows = ckpt
    path = tmp_path / "c.jsonl"
    path.write_text("\n".join([head(restamped(meta, lambda c: c.update(schema_version=1)))] + rows) + "\n", encoding="utf-8")
    before = path.read_bytes()
    with pytest.raises(ResumeRejected, match="Unsupported config schema_version 1"):
        ev._load_checkpoint(path, meta["config"])
    assert path.read_bytes() == before


@pytest.mark.parametrize("field", ["dataset_fingerprint", "source_revision", "strategy_map", "created_at"])
def test_header_fields_must_exist_and_agree_with_the_snapshot(ckpt, field):
    meta, rows = ckpt
    gone = copy.deepcopy(meta)
    del gone[field]
    with pytest.raises(ResumeRejected):
        load([head(gone)] + rows, meta["config"])
    if field != "created_at":  # informational: it only has to exist
        lied = copy.deepcopy(meta)
        lied[field] = "x"
        with pytest.raises(ResumeRejected, match="disagree"):
            load([head(lied)] + rows, meta["config"])


def test_a_file_with_only_a_damaged_header_is_refused(ckpt):
    meta, _ = ckpt
    with pytest.raises(ResumeRejected):
        load(['{"_meta": {"conf'], meta["config"])


@pytest.mark.parametrize("bad", [{"a": {1, 2}}, {"a": object()}, {"a": float("nan")}])
def test_canonical_json_refuses_values_it_cannot_serialise_exactly(bad):
    with pytest.raises((TypeError, ValueError)):
        canonical_json(bad)


# ---- Phase A hardening, P0.2: the fingerprint covers every source file a result can depend on ----
# One file per case, each of which the old four-directory list did not (or did not all) cover. `append` adds a statement, so the change is real code.
MUTATED_FILES = {
    "engine_pipeline": "src/autoquiz/engine/pipeline.py",
    "providers_base": "src/autoquiz/providers/base.py",
    "core_config": "src/autoquiz/core/config.py",
    "storage": "src/autoquiz/storage/cache.py",
    "capture_image_processor": "src/autoquiz/capture/image_processor.py",
    "capture_ocr": "src/autoquiz/capture/ocr.py",
    "pipeline": "src/autoquiz/pipeline.py",
    "triage": "src/autoquiz/triage.py",
    "image_utils": "src/autoquiz/image_utils.py",
    "prompt_construction": "src/autoquiz/engine/prompts.py",
    "benchmark_evaluator": "benchmarks/evaluator.py",
    "benchmark_scoring": "benchmarks/metrics.py",
}


def mutate(tree, rel, how="append"):
    f = tree / rel
    raw = f.read_bytes()
    f.write_bytes(
        {
            "append": raw + b"\n_MUTATION = 1\n",
            "comment": raw + b"\n# a comment\n",
            "whitespace": raw + b"   \n",
            "crlf": raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"),
        }[how]
    )


@pytest.fixture(scope="module")
def base_run():
    return child_run(REPO)


@pytest.mark.parametrize("case", MUTATED_FILES)
def test_every_mutated_source_file_changes_the_fingerprint_and_the_old_checkpoint_is_refused(case, tree, base_run):
    rel = MUTATED_FILES[case]
    mutate(tree, rel)
    new = child_run(tree)
    assert new["fp"] != base_run["fp"]
    changed = {d[0] for d in run_config.config_diff(base_run["cfg"], new["cfg"])}
    assert changed - {"prompt_version"} == {
        f"source.files.{rel.replace('src/', '')}"
    }  # that file, and nothing else (prompts.py also feeds prompt_version)
    old_header = checkpoint_header(base_run["cfg"])
    check_resume(old_header, base_run["cfg"])  # the control: the same tree resumes
    with pytest.raises(ResumeRejected, match=re.escape(rel.replace("src/", ""))) as e:
        check_resume(old_header, new["cfg"])
    assert "source code changed" in str(e.value) and "Start a new experiment" in str(e.value)


@pytest.mark.parametrize("rel", ["src/autoquiz/capture/image_processor.py", "src/autoquiz/triage.py", "src/autoquiz/pipeline.py"])
def test_the_runner_refuses_to_resume_an_old_checkpoint_after_a_source_change_and_leaves_it_alone(rel, ckpt_dir, tree, tmp_path):
    mutate(tree, rel)
    out = tmp_path / "o"
    shutil.copytree(ckpt_dir, out)
    before = (out / "checkpoint.jsonl").read_bytes()
    code = (
        f"import sys; sys.path[:0] = [{str(tree / 'src')!r}, {str(tree)!r}]; from benchmarks.runner import main; "
        f"raise SystemExit(main(['--mock', '--strategy', 'single,majority', '--seed', '1', '--resume', '--out-dir', {str(out)!r}, '--dataset', {str(V2)!r}]))"
    )
    p = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, cwd=tree, timeout=900)
    assert p.returncode == 2 and "RESUME REJECTED" in p.stderr and rel.replace("src/", "") in p.stderr, p.stderr[-500:]
    assert (out / "checkpoint.jsonl").read_bytes() == before  # not rewritten, not migrated, not extended


def test_a_comment_or_whitespace_change_changes_the_fingerprint_but_the_line_ending_does_not(tree, base_run):
    rel = MUTATED_FILES["triage"]
    for how in ("comment", "whitespace"):  # conservative on purpose: any edit to a source file is a different program until proven otherwise
        mutate(tree, rel, "crlf")
        shutil.copy(REPO / rel, tree / rel)
        mutate(tree, rel, how)
        assert child(tree) != base_run["fp"], how
    shutil.copy(REPO / rel, tree / rel)
    mutate(tree, rel, "crlf")
    assert (tree / rel).read_bytes().count(b"\r\n") > 10  # the file really was rewritten with Windows line endings
    assert child(tree) == base_run["fp"]  # CRLF and LF are one source


def test_an_added_or_a_removed_module_changes_the_fingerprint(tree, base_run):
    new = tree / "src/autoquiz/capture/extra.py"
    new.write_text("X = 1\n", encoding="utf-8")
    added = child_run(tree)
    assert added["fp"] != base_run["fp"] and "autoquiz/capture/extra.py" in added["cfg"]["source"]["files"]
    with pytest.raises(ResumeRejected, match="extra"):
        check_resume(checkpoint_header(base_run["cfg"]), added["cfg"])
    new.unlink()
    (tree / "src/autoquiz/ui/theme.py").unlink()  # a module a benchmark never imports: only the file list can notice it is gone
    removed = child_run(tree)
    assert removed["fp"] != base_run["fp"] and "autoquiz/ui/theme.py" not in removed["cfg"]["source"]["files"]
    with pytest.raises(ResumeRejected, match="theme"):
        check_resume(checkpoint_header(base_run["cfg"]), removed["cfg"])


def test_generated_and_cached_files_do_not_change_the_fingerprint(tree, base_run):
    (tree / "src/autoquiz/__pycache__").mkdir(exist_ok=True)
    (tree / "src/autoquiz/__pycache__/junk.py").write_text("X = 1\n", encoding="utf-8")
    (tree / "benchmarks/reports").mkdir(exist_ok=True)
    (tree / "benchmarks/reports/run.json").write_text("{}", encoding="utf-8")
    assert child(tree) == base_run["fp"]


def test_the_fingerprint_does_not_depend_on_where_the_tree_is_the_working_directory_or_the_hash_seed(tree, base_run, tmp_path):
    base_env = {"PATH": "/usr/bin:/bin"}
    if "SYSTEMROOT" in os.environ:
        base_env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    for seed in ("0", "12345"):
        env = {**base_env, "PYTHONHASHSEED": seed}
        assert child_run(tree, cwd=tmp_path, env=env)["fp"] == base_run["fp"]  # another directory, another cwd, another dict/set order
    assert not any(str(tree) in f or "/home" in f or "\\" in f for f in base_run["cfg"]["source"]["files"])  # relative, POSIX paths only


def test_source_files_are_sorted_and_hashed_with_sha256(base_run):
    files = base_run["cfg"]["source"]["files"]
    assert list(files) == sorted(files) and all(re.fullmatch(r"[0-9a-f]{64}", h) for h in files.values())


def test_every_module_a_benchmark_run_imports_is_fingerprinted_and_the_excluded_ones_are_never_imported():
    """The proof behind SOURCE_EXCLUDED and the answer to 'did we forget a module': run the real benchmark (all strategies, images, research) in a
    fresh interpreter, then check every autoquiz/benchmarks module it loaded against source_files()."""
    code = (
        f"import os, sys, json; sys.path[:0] = [{str(REPO / 'src')!r}, {str(REPO)!r}]; import tempfile; from benchmarks.runner import main; "
        f"d = {str(V2)!r}; o = tempfile.mkdtemp(); "
        "assert main(['--mock', '--strategy', 'all', '--include-image', '--seed', '1', '--dataset', d, '--out-dir', o + '/a']) == 0; "
        "assert main(['--mock', '--strategy', 'research', '--seed', '1', '--dataset', d, '--out-dir', o + '/b']) == 0; "
        "from benchmarks import run_config; files = run_config.source_files(); roots = dict((l, str(r)) for r, l in run_config.source_roots()); "
        "loaded = {m.__file__ for n, m in sys.modules.items() if n.split('.')[0] in ('autoquiz', 'benchmarks') and getattr(m, '__file__', None)}; "
        "rel = lambda f: next((l + f[len(r):]).replace(os.sep, '/') for l, r in roots.items() if f.startswith(r)); "
        "print(json.dumps({'unhashed': sorted(rel(f) for f in loaded if rel(f) not in files), 'loaded': sorted(rel(f) for f in loaded)}))"
    )
    p = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, cwd=REPO, timeout=900)
    assert p.returncode == 0, p.stderr[-500:]
    out = json.loads(p.stdout.strip().splitlines()[-1])
    assert out["unhashed"] == [] and len(out["loaded"]) > 50
    assert not set(out["loaded"]) & run_config.SOURCE_EXCLUDED  # excluded because a run never imports them: this is the evidence
    assert all((REPO / x).is_file() for x in run_config.SOURCE_EXCLUDED)


def test_every_non_python_file_in_the_source_trees_is_classified(tmp_path, monkeypatch):
    assert run_config.unclassified_files() == []
    root = tmp_path / "pkg"
    (root / "sub").mkdir(parents=True)
    (root / "sub/data.cfg").write_text("x", encoding="utf-8")
    (root / "ok.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(run_config, "source_roots", lambda: [(root, "benchmarks")])
    assert run_config.unclassified_files() == ["benchmarks/sub/data.cfg"]  # a new kind of file fails until someone decides what it is
