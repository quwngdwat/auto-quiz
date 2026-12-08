"""The experiment configuration, as plain data, and its fingerprint.

A checkpoint may only be resumed by a run whose configuration has the same fingerprint. The configuration lists everything that can change
a result; it never holds an API key, a token or any other credential (only whether a provider has a key). `None` means "the caller did not
state it", which is not the same as a default value, so the two never hash alike.

`config_diff` names every field that differs, so a rejected resume says exactly why.

Schema 3 (Phase A hardening) records endpoints without credentials (`sanitize_endpoint`), fingerprints every source file of `autoquiz` and
`benchmarks`, and adds `provider_identity` (which account each provider call is made with, never its key). Schema 2 checkpoints are refused too:
they may hold a credential and were made with an incomplete source fingerprint.

Schema 2 (Phase A) added what schema 1 could not see: the strategy -> models -> parameters mapping, a hash of every source file that can change
a result (`source.files`), the Python and dependency versions, the provider endpoints, and the bytes of every scored image. Serialisation is
strict: a value that is not plain JSON raises instead of being turned into text. Schema 1 checkpoints are refused, never migrated (their
source, runtime and mapping were never recorded, so compatibility cannot be proved).

What this does not do: the fingerprint is an unkeyed hash. Anyone who can write the checkpoint can recompute it (and every row hash). It
detects accidents, edits and mixed-up files, not a determined forger; that needs a keyed MAC or a signed manifest."""

import dataclasses
import fnmatch
import hashlib
import hmac
import inspect
import json
import platform
import re
import subprocess  # nosec B404 - only runs `git` with fixed arguments to record the revision
import sys
import urllib.parse
import warnings
from collections import Counter
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import autoquiz
from autoquiz.core.config import sanitize_endpoint
from autoquiz.engine import prompts as engine_prompts
from autoquiz.providers import registry
from autoquiz.providers.base import MAX_CONCURRENT_REQUESTS, TRANSIENT, ChatProvider
from benchmarks import metrics as bench_metrics
from benchmarks.dataset import images_sha256
from benchmarks.loader import LoadedDataset
from benchmarks.splits import SPLIT_MANIFEST
from benchmarks.strategies.base import DEFAULT_BENCHMARK_TARGETS, TEXT_PROMPT_HEAD, invoke_model
from benchmarks.testlock import fingerprint_test_set

CONFIG_SCHEMA_VERSION = 3
SUPPORTED_SCHEMA_VERSIONS = (3,)  # 1 and 2 are refused, never migrated: see the module docstring
RESULT_DISTRIBUTIONS = ("requests", "urllib3", "pillow", "pytesseract")  # installed packages that can change a request or a rendered image
# Source that can change a result: every .py file of the `autoquiz` package (not a list of its sub-packages: the benchmark also runs the
# top-level pipeline.py and triage.py, image_utils.py and capture/, which a list of sub-packages left out) and of `benchmarks`. A new module
# is covered the day it is added. Only the two generators below are left out: they make the dataset and its images, which are hashed as data
# (`dataset.*`), and tests/test_resume_mutations.py proves that a real benchmark run never imports them.
SOURCE_EXCLUDED = {"benchmarks/build_v2_dataset.py", "benchmarks/generate_benchmark_images.py"}
# Files in those two trees that are not Python and are not source: each one is covered some other way (pricing.json by `pricing.sha256`, the
# datasets by `dataset.*`) or is generated. A file that matches none of these fails tests/test_resume_mutations.py until someone classifies it.
NON_SOURCE_PATTERNS = ("benchmarks/pricing.json", "benchmarks/datasets/*", "benchmarks/images/*", "benchmarks/reports/*", "*/__pycache__/*")
REQUIRED_HEADER_FIELDS = ("schema_version", "config", "config_fingerprint", "dataset_fingerprint", "source_revision", "created_at", "strategy_map")
PROVIDER_IDS = ("groq", "gemini", "openrouter", "cohere", "ollama")


class ResumeRejected(ValueError):
    """The checkpoint belongs to another configuration (or to none we can verify)."""


def canonical_json(obj: Any) -> str:
    """Sorted keys, no whitespace. A value that is not plain JSON (a set, an object, NaN) raises: it is never hashed as its repr."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def config_fingerprint(config: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(config).encode("utf-8")).hexdigest()


def _sha256_text(*parts: str | bytes) -> str:
    h = hashlib.sha256()
    for p in parts:
        data = p.encode("utf-8") if isinstance(p, str) else p
        h.update(data.replace(b"\r\n", b"\n"))
        h.update(b"\x00")
    return h.hexdigest()


def prompt_version(dataset: LoadedDataset) -> str:
    """Hash of the benchmark prompt head, the production prompt module (used by `full`) and the prompt of every question."""
    source = Path(engine_prompts.__file__).read_bytes()
    return _sha256_text(TEXT_PROMPT_HEAD, source, *(q.to_prompt_text() for q in dataset.questions + dataset.image_questions))


def _retry_config() -> dict[str, Any]:
    outer = inspect.signature(invoke_model).parameters
    out: dict[str, Any] = {
        "strategy_calls_per_model_call": 2,  # invoke_model: `for attempt in range(2)`, the second only after a short RateLimited
        "rate_limit_wait_cap_s": outer["rate_limit_wait_cap"].default,
        "transient_statuses": sorted(TRANSIENT),
    }
    for pid in PROVIDER_IDS:
        p = registry.get(pid)
        out[pid] = {
            "max_retries": getattr(p, "max_retries", None),
            "backoff_base_s": getattr(p, "backoff_base", None),
            "parameter_fallback_after_400": isinstance(p, ChatProvider) and type(p).adjust_after_400 is not ChatProvider.adjust_after_400,
        }
    return out


def _timeout_config(executor_timeout_s: float) -> dict[str, Any]:
    return {"executor_min_timeout_s": executor_timeout_s, **{pid: getattr(registry.get(pid), "timeout", None) for pid in PROVIDER_IDS}}


def _evaluation_config() -> dict[str, Any]:
    boot = inspect.signature(bench_metrics.bootstrap_accuracy_ci).parameters["n_boot"].default
    return {"bootstrap_resamples": boot, "interval": 0.95, "calibration": "validation split only", "scored_split": "test"}


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def source_roots() -> list[tuple[Path, str]]:
    """(directory, label) of the two trees whose Python files are hashed. Relative paths are `label/...`: no machine path is ever recorded."""
    return [(Path(__file__).resolve().parent, "benchmarks"), (Path(autoquiz.__file__).resolve().parent, "autoquiz")]


def source_files() -> dict[str, str]:
    """{relative path: sha256} of every source file that can change a result, sorted by path. Any edit, even a comment, changes it
    (conservative); only the line ending does not (CRLF is read as LF, as Python itself does)."""
    out: dict[str, str] = {}
    for root, label in source_roots():
        for f in root.rglob("*.py"):
            rel = f"{label}/{f.relative_to(root).as_posix()}"
            if "__pycache__" not in f.parts and rel not in SOURCE_EXCLUDED:
                out[rel] = _file_sha256(f)
    return dict(sorted(out.items()))


def unclassified_files() -> list[str]:
    """Files of the two source trees that are neither hashed Python source nor listed in NON_SOURCE_PATTERNS (empty when every file is classified)."""
    found = []
    for root, label in source_roots():
        for f in root.rglob("*"):
            rel = f"{label}/{f.relative_to(root).as_posix()}"
            if f.is_file() and f.suffix != ".py" and not any(fnmatch.fnmatch(rel, pat) for pat in NON_SOURCE_PATTERNS):
                found.append(rel)
    return sorted(found)


def source_digest(files: dict[str, str]) -> str:
    return hashlib.sha256(canonical_json(files).encode("utf-8")).hexdigest()


def git_state() -> dict[str, Any] | None:
    """Commit and dirty flag when the code is a git checkout, else None. Recorded for people; the fingerprint uses the file hashes instead
    (a commit SHA would change with every unrelated commit, and says nothing about uncommitted edits)."""
    root = Path(__file__).resolve().parent.parent

    def run(*args: str) -> str | None:
        try:
            p = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=5)  # nosec B603 B607 - fixed arguments
        except (OSError, subprocess.SubprocessError):
            return None
        return p.stdout.strip() if p.returncode == 0 else None

    commit = run("rev-parse", "HEAD")
    if commit is None:
        return None
    return {"commit": commit, "dirty": bool(run("status", "--porcelain", "--", "src", "benchmarks"))}


def _dist_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not-installed"


def _runtime_config() -> dict[str, Any]:
    """Minor Python version only: a patch release does not change a benchmark, and a fingerprint that moves on every update is ignored."""
    return {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "implementation": platform.python_implementation(),
        "dependencies": {d: _dist_version(d) for d in RESULT_DISTRIBUTIONS},
    }


def _endpoints() -> dict[str, str]:
    """Where each provider is called, as scheme://host[:port]/path. The real URL (OLLAMA_HOST may carry user:password@) is never recorded."""
    return {pid: sanitize_endpoint(p.endpoint()) if isinstance(p := registry.get(pid), ChatProvider) else "unknown" for pid in PROVIDER_IDS}


ACCOUNT_ENV = "AUTOQUIZ_ACCOUNT_{}"  # e.g. AUTOQUIZ_ACCOUNT_GROQ=team-a : an account name the user chose
HMAC_KEY_ENV = "AUTOQUIZ_IDENTITY_HMAC_KEY"  # a secret the user keeps, the same for every run that may resume another
MIN_HMAC_KEY_LEN = 16
ACCOUNT_LABEL = re.compile(r"[A-Za-z0-9._@\-]{1,64}")
IDENTITY_POLICIES = ("strict", "warn")


class UnknownIdentityWarning(UserWarning):
    """A resume went ahead although the account behind a provider's key could not be identified (identity_policy="warn")."""


def identity_inputs(environ: Any) -> tuple[dict[str, str], str | None]:
    """({provider: account label}, HMAC key) as the user set them in the environment. A malformed value raises a ValueError that names the
    variable and never its value."""
    labels = {pid: v for pid in PROVIDER_IDS if (v := (environ.get(ACCOUNT_ENV.format(pid.upper())) or "").strip())}
    for pid, label in labels.items():
        if not ACCOUNT_LABEL.fullmatch(label):
            raise ValueError(f"{ACCOUNT_ENV.format(pid.upper())} must be 1-64 characters of letters, digits, '.', '_', '@' or '-'")
    hmac_key = (environ.get(HMAC_KEY_ENV) or "").strip() or None
    if hmac_key is not None and len(hmac_key) < MIN_HMAC_KEY_LEN:
        raise ValueError(f"{HMAC_KEY_ENV} must be at least {MIN_HMAC_KEY_LEN} characters")
    return labels, hmac_key


def _userinfo(pid: str) -> str:
    """The `user:password` part of the URL this provider is really called at (OLLAMA_HOST), which is a credential too."""
    p = registry.get(pid)
    url = str(p.endpoint()) if isinstance(p, ChatProvider) else ""
    try:
        netloc = urllib.parse.urlsplit(url if "://" in url else "http://" + url).netloc
    except ValueError:
        return ""
    return netloc.rpartition("@")[0]


def credential_identity(pid: str, key: str, userinfo: str, label: str | None, hmac_key: str | None, *, mock: bool) -> dict[str, str]:
    """Which account a provider is called with, in a form that is safe to store: never the key.
    state: mock (no real credential) | absent (no key) | none (a local server with nothing to log in with) | identified | unknown.
    `account` is the label the user chose (we cannot check it: the user vouches for it). `hmac_sha256` is HMAC-SHA256 keyed with the user's
    HMAC key over provider, key and URL credentials: without that key it cannot be recomputed or tested against guessed API keys, which a
    plain SHA-256 of the key could. unknown = a credential is present and nothing identifies its account: nothing is claimed about it."""
    if mock:
        return {"state": "mock"}
    secret = "" if key == "local" else key
    if not secret and not userinfo:
        return {"state": "absent" if not key else "none"}
    out = {"state": "identified"}
    if label:
        if len(secret) >= 8 and secret in label or userinfo and userinfo in label:
            raise ValueError(f"{ACCOUNT_ENV.format(pid.upper())} contains the credential it names")
        out["account"] = label
    if hmac_key:
        msg = f"autoquiz.credential-identity.v1\0{pid}\0key={secret}\0userinfo={userinfo}".encode()
        out["hmac_sha256"] = hmac.new(hmac_key.encode("utf-8"), msg, hashlib.sha256).hexdigest()
    if len(out) == 1:
        return {"state": "unknown", "reason": f"no {ACCOUNT_ENV.format(pid.upper())} and no {HMAC_KEY_ENV}"}
    return out


_NOT_PARAMS = {  # secrets, price tables, machine paths, the model list (kept apart) and anything a strategy fits while it runs
    "pricing",
    "keys",
    "dataset_root",
    "targets",
    "provider",
    "model",
    "val_model",
    "test_model",
    "weight_snapshot",
    "train_multipliers",
    "weight_version",
}


def _plain(value: Any, where: str) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        value = dataclasses.asdict(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_plain(v, where) for v in value]
    if isinstance(value, dict):
        return {str(k): _plain(v, where) for k, v in value.items()}
    raise TypeError(f"strategy parameter {where} is a {type(value).__name__}: add it to _NOT_PARAMS or make it plain data")


def strategy_entry(s: Any) -> dict[str, Any]:
    """One strategy: its class, the ordered models it calls and every plain parameter it was built with (no key, price table or fitted state)."""
    if hasattr(s, "targets") and s.targets:
        targets = [[t[0], t[1]] for t in s.targets]
    elif hasattr(s, "provider"):
        targets = [[s.provider, s.model]]
    else:  # the production pipeline picks from the default list
        targets = [[p, m] for p, m, _k in DEFAULT_BENCHMARK_TARGETS]
    params = {k: _plain(v, f"{s.name}.{k}") for k, v in sorted(vars(s).items()) if k not in _NOT_PARAMS and not k.startswith("_") and k != "name"}
    return {"class": f"{type(s).__module__}.{type(s).__qualname__}", "targets": targets, "params": params}


def dataset_fingerprint(config: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(config["dataset"]).encode("utf-8")).hexdigest()


def build_run_config(
    dataset: LoadedDataset,
    strategies: list[Any],
    *,
    mock: bool,
    seed: int,
    include_image: bool,
    pricing: dict[str, Any],
    keys: dict[str, str] | None,
    domain_source: str | None = None,
    share_responses: bool | None = None,
    executor_timeout_s: float = 0.0,
    account_labels: dict[str, str] | None = None,
    identity_hmac_key: str | None = None,
) -> dict[str, Any]:
    split_file = dataset.path / SPLIT_MANIFEST
    names = [s.name for s in strategies]
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate strategy names: {names}")
    targets: set[tuple[str, str]] = set()
    for s in strategies:
        targets.update((t[0], t[1]) for t in (getattr(s, "targets", None) or []))
    if any(s.name == "full" for s in strategies):
        targets.update((p, m) for p, m, _k in DEFAULT_BENCHMARK_TARGETS)  # the production pipeline picks from the same list
    return {
        "schema_version": CONFIG_SCHEMA_VERSION,
        "execution_mode": "mock" if mock else "live",
        "dataset": {
            "version": dataset.version,
            "checksum": dataset.checksum,
            "split_manifest_sha256": hashlib.sha256(split_file.read_bytes().replace(b"\r\n", b"\n")).hexdigest() if split_file.is_file() else None,
            "test_fingerprint": fingerprint_test_set(dataset),
            "images_sha256": images_sha256(dataset.path, dataset.image_questions),  # train/validation pictures too, hashed here
        },
        "seed": seed,
        "strategies": names,
        "strategy_map": {s.name: strategy_entry(s) for s in strategies},
        "source": {"files": source_files()},
        "runtime": _runtime_config(),
        "endpoints": _endpoints(),
        "domain_source": domain_source,
        "include_image": include_image,
        "share_responses": share_responses,
        "targets": [f"{p}/{m}" for p, m in sorted(targets)],
        "providers_with_key": {p: bool(k) for p, k in sorted((keys or {}).items())},  # whether, never the key
        "provider_identity": {  # whose key: the endpoint (above) says where, this says which account; never the key itself
            pid: credential_identity(pid, (keys or {}).get(pid, ""), _userinfo(pid), (account_labels or {}).get(pid), identity_hmac_key, mock=mock)
            for pid in PROVIDER_IDS
        },
        "prompt_version": prompt_version(dataset),
        "evaluation": _evaluation_config(),
        "retry": _retry_config(),
        "timeout": _timeout_config(executor_timeout_s),
        "concurrency": {"max_concurrent_requests": MAX_CONCURRENT_REQUESTS, "models_in_parallel_per_question": True},
        "cache": {"shared_responses_in_memory": share_responses, "full_pipeline_ttl_cache": False, "full_pipeline_ocr": False},
        "pricing": {
            "version": pricing.get("version", "unknown"),
            "sha256": hashlib.sha256(canonical_json(pricing.get("models") or {}).encode()).hexdigest(),
        },
    }


def config_diff(old: dict[str, Any], new: dict[str, Any], prefix: str = "") -> list[tuple[str, Any, Any]]:
    """Every field that differs, as (dotted path, old value, new value). Lists are compared whole."""
    out: list[tuple[str, Any, Any]] = []
    for key in sorted(set(old) | set(new)):
        path = f"{prefix}{key}"
        a, b = old.get(key, "<absent>"), new.get(key, "<absent>")
        if isinstance(a, dict) and isinstance(b, dict):
            out += config_diff(a, b, path + ".")
        elif a != b:
            out.append((path, a, b))
    return out


def render_mismatch(diffs: list[tuple[str, Any, Any]]) -> str:
    lines = ["RESUME REJECTED", "", "Configuration mismatch:"]
    source = [p for p, _a, _b in diffs if p.startswith("source.files.")]
    if source:  # the group first, then (below) every file: `<absent>` is a file that was added or removed
        groups = Counter(p.removeprefix("source.files.").rsplit("/", 1)[0] for p in source)
        shown = ", ".join(f"{g}: {n}" for g, n in sorted(groups.items()))
        lines += [f"- source code changed since the checkpoint was written: {len(source)} file(s) ({shown})", ""]
    for path, a, b in diffs:
        lines += [f"- {path}:", f"    checkpoint: {a}", f"    current: {b}", ""]
    if any(p.startswith("provider_identity.") for p, _a, _b in diffs):
        lines += [
            "provider_identity differs: the key belongs to another account, or AUTOQUIZ_ACCOUNT_<PROVIDER> / AUTOQUIZ_IDENTITY_HMAC_KEY changed.",
            "(Which of the two cannot be told apart: the HMAC key and the API key are never stored.)",
            "",
        ]
    lines += [
        "The checkpoint cannot be resumed with this configuration.",
        "Start a new experiment instead (a different --out-dir, or delete checkpoint.jsonl).",
    ]
    return "\n".join(lines)


def checkpoint_header(config: dict[str, Any]) -> dict[str, Any]:
    """The first line of checkpoint.jsonl. Only `config` and its fingerprint decide compatibility; the rest repeats what a person needs
    (and must agree with `config`, which check_resume verifies)."""
    return {
        "schema_version": config["schema_version"],
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "execution_mode": config["execution_mode"],
        "seed": config["seed"],
        "dataset_version": config["dataset"]["version"],
        "dataset_checksum": config["dataset"]["checksum"],
        "dataset_fingerprint": dataset_fingerprint(config),
        "source_revision": {"files_sha256": source_digest(config["source"]["files"]), "git": git_state()},
        "strategy_map": config["strategy_map"],
        "config_fingerprint": config_fingerprint(config),
        "config": config,
    }


def _reject(why: str, advice: str = "Start a new experiment instead (a different --out-dir, or delete checkpoint.jsonl).") -> ResumeRejected:
    return ResumeRejected(f"RESUME REJECTED\n\n{why}\n{advice}")


def _source_matches(recorded: Any, snapshot: dict[str, Any]) -> bool:
    return isinstance(recorded, dict) and recorded.get("files_sha256") == source_digest(snapshot["source"]["files"])


def _unknown_identities(config: dict[str, Any]) -> list[str]:
    found = sorted((config.get("provider_identity") or {}).items())
    return [pid for pid, ident in found if isinstance(ident, dict) and ident.get("state") == "unknown"]


def check_resume(header: Any, current: dict[str, Any], identity_policy: str = "strict") -> None:
    """Raise ResumeRejected unless the checkpoint header carries this exact configuration, and says so consistently. Never writes anything.
    Two equal configurations can still hide two accounts when a provider's account is `unknown` (nothing identified it, so nothing can differ):
    identity_policy "strict" (the default) refuses that resume; "warn" goes on with an UnknownIdentityWarning. Neither overrides a mismatch."""
    if identity_policy not in IDENTITY_POLICIES:
        raise ValueError(f"identity_policy must be one of {IDENTITY_POLICIES}")
    if header is None:
        raise _reject("The checkpoint has no metadata header, so its configuration is unknown.", "Start a new experiment instead.")
    if not isinstance(header, dict):
        raise _reject(f"The checkpoint header is a {type(header).__name__}, not an object.", "Start a new experiment instead.")
    snapshot, recorded = header.get("config"), header.get("config_fingerprint")
    if not isinstance(snapshot, dict) or not recorded:
        raise _reject(
            "This checkpoint was written before configuration fingerprints existed (legacy). Its settings (strategies, domain source, prompts, "
            "retries, pricing, ...) cannot be verified and are not guessed.",
            "Start a new experiment instead; the old checkpoint is left untouched.",
        )
    version = snapshot.get("schema_version")
    if version not in SUPPORTED_SCHEMA_VERSIONS:
        raise _reject(
            f"Unsupported config schema_version {version!r} (supported: {list(SUPPORTED_SCHEMA_VERSIONS)}). Older checkpoints did not record the "
            "source, runtime or strategy mapping, so they cannot be migrated safely.",
            "Start a new experiment instead; the old checkpoint is left untouched.",
        )
    try:
        actual = config_fingerprint(snapshot)
    except (TypeError, ValueError) as e:
        raise _reject(f"The checkpoint's configuration is not plain data ({e}).", "Start a new experiment instead.") from e
    if actual != recorded:
        raise _reject(
            "The checkpoint's configuration snapshot does not match its own fingerprint: the file was edited.", "Start a new experiment instead."
        )
    missing = [k for k in REQUIRED_HEADER_FIELDS if k not in header]
    if missing:
        raise _reject(f"The checkpoint header lacks required metadata: {', '.join(missing)}.", "Start a new experiment instead.")
    try:
        inconsistent = [
            name
            for name, ok in (
                ("schema_version", header["schema_version"] == version),
                ("dataset_fingerprint", header["dataset_fingerprint"] == dataset_fingerprint(snapshot)),
                ("source_revision", _source_matches(header["source_revision"], snapshot)),
                ("strategy_map", header["strategy_map"] == snapshot["strategy_map"]),
            )
            if not ok
        ]
    except (KeyError, TypeError, ValueError):
        inconsistent = ["config sections"]
    if inconsistent:
        raise _reject(f"Header fields disagree with the configuration snapshot: {', '.join(inconsistent)}.", "Start a new experiment instead.")
    if recorded != config_fingerprint(current):
        raise ResumeRejected(render_mismatch(config_diff(snapshot, current)))
    unknown = _unknown_identities(current)
    if unknown:
        env = ACCOUNT_ENV.format("<PROVIDER>")
        what = f"The account behind the key of {', '.join(unknown)} is unknown (no {env}, no {HMAC_KEY_ENV}): nothing shows it is the same account."
        if identity_policy == "strict":
            raise _reject(what, f"Set {env} (or {HMAC_KEY_ENV}) as in the original run, or accept the risk with --allow-unknown-identity.")
        warnings.warn(f"{what} Resuming anyway (--allow-unknown-identity).", UnknownIdentityWarning, stacklevel=2)
