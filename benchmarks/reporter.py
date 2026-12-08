import csv
import json
from pathlib import Path
from typing import Any

from autoquiz.core.logger import redact

STRATEGY_LABELS = {
    "single": "Single Model",
    "majority": "Majority Voting",
    "weighted": "Weighted Voting",
    "dynamic": "Dynamic Weighting",
    "full": "Full Pipeline",
    "adaptive_base": "Adaptive: global only (ablation base)",
    "domain": "Adaptive: + domain",
    "confidence": "Adaptive: + confidence",
    "complementarity": "Adaptive: + complementarity",
    "adaptive": "Adaptive: full (proposed)",
}
LEGACY = ("single", "majority", "weighted", "dynamic", "full")  # always listed, N/A when not run


def _fmt_pct(val: float | None) -> str:
    return f"{val:.1%}" if val is not None else "N/A"


def _fmt_ci(ci: list[float] | None) -> str:
    return f" [{ci[0]:.0%}, {ci[1]:.0%}]" if ci else ""


def _fmt_num(val: float | None, fmt: str = ".4f") -> str:
    return format(val, fmt) if val is not None else "N/A"


def _fmt_cost(cost: dict[str, Any]) -> str:
    val = cost.get("cost_per_question_usd")
    if val is None:
        return "unknown"
    return f"${val:.6f}"


def render_summary_markdown(report: dict[str, Any]) -> str:
    meta = report["metadata"]
    summaries: dict[str, dict[str, Any]] = report["summaries"]
    mode_tag = (
        "MOCK SIMULATION (deterministic offline fakes — NOT real provider accuracy)" if meta["execution_mode"] == "mock" else "LIVE PROVIDER RUN"
    )
    cnts = meta["dataset_counts"]

    lines = [
        "# Benchmark V2 Summary",
        "",
        f"> **Execution Mode:** {mode_tag}",
        "",
        f"- **Timestamp (UTC):** `{meta['timestamp_utc']}`",
        f"- **Software Version:** `{meta['software_version']}`",
        f"- **Dataset Version / SHA-256:** `{meta['dataset_version']}` (`{meta['dataset_checksum'][:12]}...`)",
        f"- **Splits Evaluated:** train `{cnts['train']}`, validation `{cnts['validation']}`, test `{cnts['test']}`",
        f"- **Seed:** `{meta['seed']}`",
        "",
        "## Strategy Comparison (Test Split)",
        "",
        "| Strategy | Evaluated | Answered | Failed | Accuracy (All) | Accuracy (Answered) | Macro F1 | ECE | Mean Latency (s) | Cost/Question |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for key, label in STRATEGY_LABELS.items():
        s = summaries.get(key)
        if not s and key not in LEGACY:
            continue
        if not s:
            lines.append(f"| {label} | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |")
            continue
        cls, cal, lat, cost = s["classification"], s["calibration"], s["latency"], s["cost"]
        ece_val = cal.get("calibrated_ece") if cal.get("calibrated_ece") is not None else cal.get("ece")
        lines.append(
            f"| {label} | {s['evaluated_n']} | {s['answered_n']} | {s['failed_n']} | "
            f"{_fmt_pct(cls['accuracy_all'])}{_fmt_ci(cls.get('accuracy_ci_95'))} | {_fmt_pct(cls['accuracy_answered'])} | "
            f"{_fmt_num(cls['macro_f1'])} | {_fmt_num(ece_val)} | {_fmt_num(lat['mean_s'])} | {_fmt_cost(cost)} |"
        )

    lines += [
        "",
        "## Baseline Comparison (vs Single Model)",
        "",
        "| Strategy | Paired N | Accuracy Delta | 95% Bootstrap CI | McNemar p-value |",
        "|---|---:|---:|---|---:|",
    ]
    for key, label in STRATEGY_LABELS.items():
        s = summaries.get(key)
        comp = (s or {}).get("baseline_comparison") or {}
        if not comp and key not in LEGACY:
            continue
        if not comp:
            lines.append(f"| {label} | N/A | N/A | N/A | N/A |")
        else:
            ci = comp.get("ci_95")
            ci_str = f"[{ci[0]:+.1%}, {ci[1]:+.1%}]" if ci else "N/A"
            delta_str = f"{comp['accuracy_delta']:+.1%}" if comp.get("accuracy_delta") is not None else "N/A"
            lines.append(f"| {label} | {comp['paired_n']} | {delta_str} | {ci_str} | {_fmt_num(comp.get('mcnemar_p'))} |")

    pairs = report.get("paired_comparisons") or {}
    if pairs:
        lines += [
            "",
            "## Paired comparisons (test split)",
            "",
            "| Comparison | Paired N | Accuracy delta | 95% bootstrap CI | McNemar p |",
            "|---|---:|---:|---|---:|",
        ]
        for name, p in pairs.items():
            ci = p.get("ci_95")
            lines.append(
                f"| {name} | {p['paired_n']} | {p['accuracy_delta']:+.1%} | "
                f"{f'[{ci[0]:+.1%}, {ci[1]:+.1%}]' if ci else 'N/A'} | {_fmt_num(p.get('mcnemar_p'))} |"
            )
        lines += [
            "",
            "### Difference by domain (category sizes are tiny: treat as descriptive, not evidence)",
            "",
            "| Comparison | Category | N | Delta |",
            "|---|---|---:|---:|",
        ]
        for name, p in pairs.items():
            for cat, r in p.get("by_category", {}).items():
                lines.append(f"| {name} | {cat} | {r['n']} | {r['delta']:+.1%} |")

    for key, s in summaries.items():
        label = STRATEGY_LABELS.get(key, key)
        lat, cal, cost = s["latency"], s["calibration"], s["cost"]
        cost_str = cost["total_cost_usd"] if cost["total_cost_usd"] is not None else "unknown"
        lines += [
            "",
            f"## Details: {label}",
            "",
            f"- **Latency (s):** mean `{lat['mean_s']}`, median `{lat['median_s']}`, p95 `{lat['p95_s']}`, "
            f"min `{lat['min_s']}`, max `{lat['max_s']}` | requests/q `{lat['requests_per_question']}`, "
            f"timeout rate `{lat['timeout_rate']:.2%}`, error rate `{lat['error_rate']:.2%}`",
            f"- **Calibration:** Brier `{_fmt_num(cal.get('brier'))}`, ECE `{_fmt_num(cal.get('ece'))}`, "
            f"Calibrated Brier `{_fmt_num(cal.get('calibrated_brier'))}`, "
            f"Calibrated ECE `{_fmt_num(cal.get('calibrated_ece'))}` ({cal.get('calibration_source')})",
            f"- **Cost & Tokens:** total cost `{cost_str}`, "
            f"unknown cost questions `{cost['unknown_cost_questions']}`, "
            f"tokens `(in={cost['input_tokens']}, out={cost['output_tokens']})`",
        ]
        for note in s.get("notes") or []:
            lines.append(f"- **Note:** {note}")
        if s["by_category"]:
            lines += ["", "| Category | N | Accuracy (All) | Macro F1 |", "|---|---:|---:|---:|"]
            for cat, m in s["by_category"].items():
                lines.append(f"| {cat} | {m['total']} | {_fmt_pct(m['accuracy_all'])} | {_fmt_num(m['macro_f1'])} |")
        if s["by_difficulty"]:
            lines += ["", "| Difficulty | N | Accuracy (All) | Macro F1 |", "|---|---:|---:|---:|"]
            for diff, m in s["by_difficulty"].items():
                lines.append(f"| {diff} | {m['total']} | {_fmt_pct(m['accuracy_all'])} | {_fmt_num(m['macro_f1'])} |")
        for label, key in (("Language", "by_language"), ("Question type", "by_question_type")):
            if len(s.get(key) or {}) > 1:
                lines += ["", f"| {label} | N | Accuracy (All) | Macro F1 |", "|---|---:|---:|---:|"]
                for name, m in s[key].items():
                    lines.append(f"| {name} | {m['total']} | {_fmt_pct(m['accuracy_all'])} | {_fmt_num(m['macro_f1'])} |")
        if s["by_model"]:
            lines += ["", "| Model | Calls | Errors | Timeouts | Mean Latency (s) |", "|---|---:|---:|---:|---:|"]
            for mod, m in s["by_model"].items():
                lines.append(f"| {mod} | {m['calls']} | {m['errors']} | {m['timeouts']} | {m['mean_latency_s']:.4f} |")

    img = report.get("image_benchmark")
    if img:
        lines += [
            "",
            "## Image Benchmark (Separate Split)",
            "",
            "| Mode | Count | Accuracy / Tx Accuracy | Mean CER | Mean TER | Option Extraction | Mean Latency (s) | Failure Rate |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for mode, m in img["summary"].items():
            acc = m.get("accuracy") if "accuracy" in m else m.get("transcription_accuracy")
            lines.append(
                f"| {mode} | {m['count']} | {_fmt_pct(acc)} | {_fmt_num(m.get('mean_cer'))} | "
                f"{_fmt_num(m.get('mean_ter'))} | {_fmt_pct(m.get('option_extraction_rate'))} | "
                f"{m['mean_latency_s']:.4f} | {m['failure_rate']:.2%} |"
            )

    lines += [
        "",
        "## Limitations",
        "",
        "- Text and image datasets are separated; image recognition errors do not distort text-reasoning metrics.",
        "- Unpriced or free-tier requests with missing token counts or null rates are marked `unknown`, never coerced to `0.0`.",
        "- Mock runs validate pipeline determinism and metric arithmetic only and must not be cited as real model accuracy.",
    ]
    return "\n".join(lines) + "\n"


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
    "evidence_level",
]

# What a row can honestly say. Only the first three are written by the code; externally_reconciled needs real provider-side data.
EVIDENCE_LEVEL = {
    "unavailable": "not_verified",
    "locally recorded only": "recorded_by_application",
    "provider metadata recorded": "provider_id_available",
    "dashboard matched": "externally_reconciled",
    "independently confirmed": "externally_reconciled",
}


def evidence_status(attempt: dict[str, Any], final_ok: bool, has_ids: bool) -> str:
    """What the artifact itself can claim. 'dashboard matched' and 'independently confirmed' are never set here:
    they need a comparison with the provider's own records, done by a person or a later tool."""
    if attempt.get("status") is None:
        return "unavailable"  # no response, so the provider has nothing to match
    return "provider metadata recorded" if final_ok and has_ids else "locally recorded only"


def evidence_rows(entries: list[dict[str, Any]], experiment_id: str = "") -> list[dict[str, Any]]:
    """One row per real HTTP attempt, from the ledger: every phase, every failed call, every call of an interrupted question.
    Cache hits never reach the ledger, so they have no row. A call that sent no request (a missing key) has an entry but no row."""
    rows: list[dict[str, Any]] = []
    for e in entries:
        attempts = e.get("attempts") or []
        for i, a in enumerate(attempts):
            final_ok = i == len(attempts) - 1 and e["final_state"] == "succeeded"
            has_ids = bool(e.get("request_id") or e.get("response_id"))
            status = evidence_status(a, final_ok, has_ids)
            rows.append(
                {
                    "experiment_id": experiment_id,
                    "strategy": e["strategy"],
                    "question_id": e["question_id"],
                    "provider": e["provider"],
                    "model": e["model"],
                    "attempt": a["attempt"],
                    "local_correlation_id": e.get("local_correlation_id") or "",
                    "request_id": (e.get("request_id") if final_ok else a.get("request_id")) or "",
                    "request_id_source": (e.get("request_id_source") if final_ok else "") or "",
                    "response_id": (e.get("response_id") if final_ok else "") or "",
                    "timestamp_utc": a["started_utc"],
                    "input_tokens": _blank(e.get("input_tokens") if final_ok else None),
                    "output_tokens": _blank(e.get("output_tokens") if final_ok else None),
                    "cost_usd": _blank(e.get("provider_cost_usd") if final_ok else None),
                    "latency_ms": a["latency_ms"],
                    "http_status": _blank(a.get("status")),
                    "retry_reason": a.get("retry_reason", ""),
                    "error": a.get("error", ""),
                    "verification_status": status,
                    "phase": e["phase"],
                    "call_seq": e["seq"],
                    "call_final_state": e["final_state"],
                    "evidence_level": EVIDENCE_LEVEL[status],
                }
            )
    return rows


def write_provider_evidence(entries: list[dict[str, Any]], path: Path, experiment_id: str = "", secrets: tuple[str, ...] = ()) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=EVIDENCE_COLUMNS)
        out.writeheader()
        for row in evidence_rows(entries, experiment_id):
            out.writerow({k: redact(v, secrets) if isinstance(v, str) else v for k, v in row.items()})


def _blank(value: Any) -> Any:
    return "" if value is None else value


def write_reports(
    report: dict[str, Any], out_dir: str | Path, secrets: tuple[str, ...] = (), ledger_entries: list[dict[str, Any]] | None = None
) -> dict[str, Path]:
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)

    def dump_clean(obj: Any) -> str:
        return redact(json.dumps(obj, indent=2, ensure_ascii=False), secrets)

    results_path = target / "benchmark_results.json"
    meta_path = target / "benchmark_metadata.json"
    md_path = target / "benchmark_summary.md"
    csv_path = target / "benchmark_comparison.csv"
    evidence_path = target / "provider_request_evidence.csv"

    results_path.write_text(dump_clean(report), encoding="utf-8")
    meta_path.write_text(dump_clean(report["metadata"]), encoding="utf-8")
    md_path.write_text(redact(render_summary_markdown(report), secrets), encoding="utf-8")

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "strategy",
                "evaluated_n",
                "answered_n",
                "failed_n",
                "accuracy_all",
                "accuracy_answered",
                "coverage",
                "precision",
                "recall",
                "macro_f1",
                "micro_f1",
                "brier",
                "ece",
                "calibrated_brier",
                "calibrated_ece",
                "mean_latency_s",
                "median_latency_s",
                "p95_latency_s",
                "requests_per_question",
                "timeout_rate",
                "error_rate",
                "total_cost_usd",
                "cost_per_question_usd",
                "unknown_cost_questions",
            ]
        )
        for key in STRATEGY_LABELS:
            s = report["summaries"].get(key)
            if not s:
                writer.writerow([key] + ["N/A"] * 23)
                continue
            cls, cal, lat, cost = s["classification"], s["calibration"], s["latency"], s["cost"]
            writer.writerow(
                [
                    key,
                    s["evaluated_n"],
                    s["answered_n"],
                    s["failed_n"],
                    cls["accuracy_all"],
                    cls["accuracy_answered"],
                    cls["coverage"],
                    cls["precision"],
                    cls["recall"],
                    cls["macro_f1"],
                    cls["micro_f1"],
                    cal["brier"],
                    cal["ece"],
                    cal["calibrated_brier"],
                    cal["calibrated_ece"],
                    lat["mean_s"],
                    lat["median_s"],
                    lat["p95_s"],
                    lat["requests_per_question"],
                    lat["timeout_rate"],
                    lat["error_rate"],
                    cost["total_cost_usd"] if cost["total_cost_usd"] is not None else "unknown",
                    cost["cost_per_question_usd"] if cost["cost_per_question_usd"] is not None else "unknown",
                    cost["unknown_cost_questions"],
                ]
            )

    write_provider_evidence(ledger_entries or [], evidence_path, report["metadata"].get("experiment_id", ""), secrets)

    return {
        "results_json": results_path,
        "metadata_json": meta_path,
        "summary_md": md_path,
        "comparison_csv": csv_path,
        "evidence_csv": evidence_path,
    }
