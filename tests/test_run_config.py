"""P0.1: a checkpoint can only be resumed by a run with the same configuration fingerprint, and a refusal says exactly what differs."""

import dataclasses
import json
from pathlib import Path

import pytest

from autoquiz.providers import registry
from benchmarks import runner
from benchmarks.cost_tracker import load_pricing
from benchmarks.evaluator import build_strategies
from benchmarks.loader import load_dataset
from benchmarks.run_config import ResumeRejected, build_run_config, check_resume, checkpoint_header, config_diff, config_fingerprint
from tests.test_test_lock import with_test_change

V2 = Path(__file__).resolve().parent.parent / "benchmarks" / "datasets" / "v2"
SECRET = "sk-test-SECRET-0123456789abcdef"


@pytest.fixture(scope="module")
def ds():
    return load_dataset(V2)


def cfg(ds, names=("single", "majority"), **kw):
    pricing = kw.pop("pricing", None) or load_pricing()
    keys = kw.pop("keys", {"groq": "k"})
    strategies = build_strategies(list(names), keys, pricing, ds.path, seed=kw.get("seed", 1))
    base = dict(mock=True, seed=1, include_image=False, pricing=pricing, keys=keys, domain_source="classifier", share_responses=False)
    return build_run_config(kw.pop("dataset", ds), strategies, **{**base, **kw})


def test_the_same_configuration_has_the_same_fingerprint(ds):
    assert config_fingerprint(cfg(ds)) == config_fingerprint(cfg(ds))


def test_the_fingerprint_does_not_depend_on_key_order():
    assert config_fingerprint({"a": 1, "b": {"x": 1, "y": 2}}) == config_fingerprint({"b": {"y": 2, "x": 1}, "a": 1})


@pytest.mark.parametrize(
    "change",
    [
        {"seed": 2},
        {"names": ("single",)},
        {"names": ("majority", "single")},
        {"domain_source": "metadata"},
        {"include_image": True},
        {"share_responses": True},
        {"mock": False},
        {"keys": {"groq": "k", "gemini": "k"}},  # which providers can be called changes the full pipeline
    ],
)
def test_anything_that_can_change_a_result_changes_the_fingerprint(ds, change):
    assert config_fingerprint(cfg(ds, **change)) != config_fingerprint(cfg(ds))


def test_a_different_model_list_changes_the_fingerprint(ds):
    base = config_fingerprint(cfg(ds, names=("majority",)))
    strategies = build_strategies(["majority"], {"groq": "k"}, load_pricing(), ds.path, seed=1)
    strategies[0].targets = strategies[0].targets[:1]
    other = build_run_config(
        ds,
        strategies,
        mock=True,
        seed=1,
        include_image=False,
        pricing=load_pricing(),
        keys={"groq": "k"},
        domain_source="classifier",
        share_responses=False,
    )
    assert config_fingerprint(other) != base and len(other["targets"]) == 1


def test_a_different_prompt_changes_the_fingerprint(ds, monkeypatch):
    base = config_fingerprint(cfg(ds))
    monkeypatch.setattr("benchmarks.run_config.TEXT_PROMPT_HEAD", "Answer differently.")
    assert config_fingerprint(cfg(ds)) != base


def test_different_pricing_changes_the_fingerprint(ds):
    pricing = load_pricing()
    priced = {**pricing, "models": {m: {"input_per_1m": 1.0, "output_per_1m": 2.0} for m in pricing["models"]}}
    assert config_fingerprint(cfg(ds, pricing=priced)) != config_fingerprint(cfg(ds))
    assert config_fingerprint(cfg(ds, pricing={**pricing, "version": "other"})) != config_fingerprint(cfg(ds))


def test_retry_timeout_and_concurrency_settings_change_the_fingerprint(ds, monkeypatch):
    base = config_fingerprint(cfg(ds))
    groq = registry.get("groq")
    monkeypatch.setattr(groq, "max_retries", 5)
    retry = config_fingerprint(cfg(ds))
    monkeypatch.setattr(groq, "timeout", 99.0)
    timeout = config_fingerprint(cfg(ds))
    monkeypatch.setattr("benchmarks.run_config.MAX_CONCURRENT_REQUESTS", 3)
    concurrency = config_fingerprint(cfg(ds))
    assert len({base, retry, timeout, concurrency}) == 4
    assert config_fingerprint(cfg(ds, executor_timeout_s=60.0)) != base


def test_unstated_is_not_the_same_as_false(ds):
    assert config_fingerprint(cfg(ds, share_responses=None)) != config_fingerprint(cfg(ds, share_responses=False))


def test_a_changed_dataset_or_test_set_changes_the_fingerprint(ds):
    base = config_fingerprint(cfg(ds))
    assert config_fingerprint(cfg(ds, dataset=dataclasses.replace(ds, checksum="0" * 64))) != base
    assert config_fingerprint(cfg(ds, dataset=with_test_change(ds, correct_answer="Z"))) != base


def test_no_credential_is_in_the_configuration(ds):
    text = json.dumps(cfg(ds, keys={"groq": SECRET, "gemini": SECRET, "ollama": "local"}))
    assert SECRET not in text and '"groq": true' in text


# ---- resume ----
def header_of(config):
    return checkpoint_header(config)  # the header the product writes (schema 2): resume now also requires its other fields


def test_the_same_configuration_may_resume(ds):
    check_resume(header_of(cfg(ds)), cfg(ds))


def test_the_message_names_every_field_that_differs(ds):
    old, new = cfg(ds, names=("majority", "weighted")), cfg(ds, names=("majority", "weighted", "adaptive"), domain_source="metadata")
    with pytest.raises(ResumeRejected) as e:
        check_resume(header_of(old), new)
    text = str(e.value)
    assert text.startswith("RESUME REJECTED") and "Configuration mismatch:" in text
    assert "- domain_source:\n    checkpoint: classifier\n    current: metadata" in text
    assert "- strategies:\n    checkpoint: ['majority', 'weighted']\n    current: ['majority', 'weighted', 'adaptive']" in text
    assert "cannot be resumed with this configuration" in text and "Start a new experiment" in text


def test_config_diff_lists_nested_fields(ds):
    diffs = config_diff(cfg(ds), cfg(ds, dataset=dataclasses.replace(ds, checksum="0" * 64)))
    assert [d[0] for d in diffs] == ["dataset.checksum"]


@pytest.mark.parametrize("what", ["dataset checksum", "test fingerprint"])
def test_a_changed_dataset_or_test_set_rejects_the_resume(ds, what):
    new = dataclasses.replace(ds, checksum="0" * 64) if what == "dataset checksum" else with_test_change(ds, correct_answer="Z")
    with pytest.raises(ResumeRejected, match="dataset\\.(checksum|test_fingerprint)"):
        check_resume(header_of(cfg(ds)), cfg(ds, dataset=new))


def test_a_legacy_header_is_not_accepted_and_nothing_is_guessed(ds):
    legacy = {"execution_mode": "mock", "seed": 1, "dataset_version": "2.0.0", "dataset_checksum": ds.checksum}
    with pytest.raises(ResumeRejected, match="legacy"):
        check_resume(legacy, cfg(ds))
    with pytest.raises(ResumeRejected, match="no metadata header"):
        check_resume(None, cfg(ds))


def test_an_edited_snapshot_is_rejected(ds):
    header = header_of(cfg(ds))
    header["config"]["seed"] = 99
    with pytest.raises(ResumeRejected, match="edited"):
        check_resume(header, cfg(ds))


# ---- through the runner ----
def run(out, *extra):
    return runner.main(["--dataset", str(V2), "--strategy", "single", "--seed", "42", "--mock", "--out-dir", str(out), *extra])


def test_the_runner_resumes_the_same_configuration_and_refuses_another(tmp_path, capsys):
    out = tmp_path / "o"
    assert run(out) == 0
    ckpt = out / "checkpoint.jsonl"
    header = json.loads(ckpt.read_text(encoding="utf-8").splitlines()[0])["_meta"]
    assert header["config_fingerprint"] == config_fingerprint(header["config"]) and header["seed"] == 42
    before = ckpt.read_bytes()
    assert run(out, "--resume") == 0
    capsys.readouterr()
    for change in (["--domain-source", "metadata"], ["--share-responses"], ["--include-image"]):
        ckpt.write_bytes(before)
        assert run(out, "--resume", *change) == 2
        err = capsys.readouterr().err
        assert "RESUME REJECTED" in err and "checkpoint:" in err and "current:" in err
        assert ckpt.read_bytes() == before  # a refusal changes nothing
    assert runner.main(["--dataset", str(V2), "--strategy", "single", "--seed", "7", "--mock", "--out-dir", str(out), "--resume"]) == 2
    assert "- seed:" in capsys.readouterr().err


def test_a_legacy_checkpoint_stops_the_runner(tmp_path, capsys):
    out = tmp_path / "o"
    out.mkdir()
    ds = load_dataset(V2)
    (out / "checkpoint.jsonl").write_text(
        json.dumps({"_meta": {"execution_mode": "mock", "seed": 42, "dataset_version": "2.0.0", "dataset_checksum": ds.checksum}}) + "\n",
        encoding="utf-8",
    )
    assert run(out, "--resume") == 2
    assert "legacy" in capsys.readouterr().err


def test_no_credential_reaches_the_checkpoint_manifest_or_errors(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GROQ_API_KEY", SECRET)
    out = tmp_path / "o"
    assert run(out) == 0
    assert run(out, "--resume", "--seed", "1") == 2
    err = capsys.readouterr().err
    assert SECRET not in err
    for f in out.iterdir():
        if f.is_file():
            assert SECRET not in f.read_text(encoding="utf-8", errors="replace"), f.name


def test_the_manifest_records_the_configuration(tmp_path):
    out = tmp_path / "o"
    assert run(out, "--domain-source", "metadata") == 0
    man = json.loads((out / "experiment_manifest.json").read_text(encoding="utf-8"))["configuration"]
    assert man["config_fingerprint"] == config_fingerprint(man["config_snapshot"]) and man["config_snapshot"]["domain_source"] == "metadata"
