import time
from pathlib import Path
from typing import Any

from PIL import Image

from autoquiz.capture.image_processor import to_data_url
from autoquiz.capture.ocr import HAS_OCR, ocr_fallback
from autoquiz.engine.normalization import parse_options
from autoquiz.engine.prompts import VISION_PROMPT
from autoquiz.engine.transcription import readings_agree, transcribe
from benchmarks.schemas.question import Question
from benchmarks.schemas.result import ImageStageResult
from benchmarks.strategies.base import ProviderExecutor, invoke_model, normalize_prediction
from benchmarks.strategies.full_pipeline import FullPipelineStrategy


def _edit_distance(seq_a: list[str] | str, seq_b: list[str] | str) -> int:
    m, n = len(seq_a), len(seq_b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            cost = 0 if seq_a[i - 1] == seq_b[j - 1] else 1
            prev, dp[j] = dp[j], min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
    return dp[n]


def char_error_rate(expected: str, actual: str | None) -> float:
    if not expected:
        return 0.0 if not actual else 1.0
    if not actual:
        return 1.0
    return round(_edit_distance(expected, actual) / len(expected), 4)


def token_error_rate(expected: str, actual: str | None) -> float:
    exp_toks = expected.split()
    act_toks = (actual or "").split()
    if not exp_toks:
        return 0.0 if not act_toks else 1.0
    if not act_toks:
        return 1.0
    return round(_edit_distance(exp_toks, act_toks) / len(exp_toks), 4)


def run_image_benchmark(
    image_questions: list[Question],
    dataset_root: Path,
    executor: ProviderExecutor,
    vision_targets: list[tuple[str, str, str]] | None = None,
    text_target: tuple[str, str] = ("groq", "openai/gpt-oss-120b"),
    keys: dict[str, str] | None = None,
    pricing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate image benchmark separately across 4 modes:
    1. text_only (ground-truth prompt text)
    2. transcription (vision transcribe / OCR fallback)
    3. image_direct (vision model directly on PNG)
    4. full_pipeline (Solver end-to-end on PNG)
    """
    v_targets = vision_targets or [
        ("gemini", "gemini-3.1-flash-lite", "vision"),
        ("gemini", "gemini-3.5-flash-lite", "vision"),
    ]
    rows: list[ImageStageResult] = []
    full_strat = FullPipelineStrategy(keys=keys, pricing=pricing, dataset_root=dataset_root, has_ocr=HAS_OCR)

    def llm_for_tx(provider, _key, model, messages, raw=False, min_timeout=0, **_):
        res = executor(provider, model, messages, raw, min_timeout)
        return res.name, res.text, res.seconds

    for q in image_questions:
        exp_tx = str(q.metadata.get("expected_transcript") or q.to_prompt_text())
        exp_opts = q.ordered_options()
        img_path = dataset_root / (q.image or "")
        img = Image.open(img_path).convert("RGB")
        data_url = to_data_url(img)

        # 1. text_only
        t0 = time.monotonic()
        rec_txt = invoke_model(executor, text_target[0], text_target[1], q, pricing or {})
        lbl_txt, ok_txt = normalize_prediction(q, rec_txt.raw_answer)
        rows.append(
            ImageStageResult(
                mode="text_only",
                question_id=q.id,
                expected_transcript=exp_tx,
                actual_transcript=exp_tx,
                transcription_exact=True,
                char_error_rate=0.0,
                token_error_rate=0.0,
                option_extraction_ok=True,
                predicted_label=lbl_txt,
                ground_truth=q.correct_answer,
                correct=ok_txt,
                latency_s=round(time.monotonic() - t0, 4),
                error=rec_txt.error,
            )
        )

        # 2. transcription
        t0 = time.monotonic()
        err_tx = ""
        try:
            reading = transcribe(keys or {p: "k" for p, _, _ in v_targets}, v_targets, data_url, {}, check=True, llm=llm_for_tx)
            actual_tx = reading.text if reading else (ocr_fallback(img) if HAS_OCR else None)
        except Exception as e:
            actual_tx = None
            err_tx = str(e)[:200]
        parsed_opts = parse_options(actual_tx or "") if actual_tx else {}
        opts_ok = (not exp_opts) or (list(parsed_opts) == list(exp_opts))
        rows.append(
            ImageStageResult(
                mode="transcription",
                question_id=q.id,
                expected_transcript=exp_tx,
                actual_transcript=actual_tx,
                transcription_exact=bool(actual_tx and readings_agree(exp_tx, actual_tx)),
                char_error_rate=char_error_rate(exp_tx, actual_tx),
                token_error_rate=token_error_rate(exp_tx, actual_tx),
                option_extraction_ok=opts_ok,
                predicted_label=None,
                ground_truth=q.correct_answer,
                correct=False,
                latency_s=round(time.monotonic() - t0, 4),
                error=err_tx,
            )
        )

        # 3. image_direct
        t0 = time.monotonic()
        prov, mod, _ = v_targets[0]
        try:
            res = executor(
                prov,
                mod,
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": VISION_PROMPT},
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ],
                    }
                ],
                False,
                0.0,
            )
            lbl_img, ok_img = normalize_prediction(q, res.text)
            err_img = "" if lbl_img else f"unparsed: {res.text}"
        except Exception as e:
            lbl_img, ok_img, err_img = None, False, str(e)[:200]
        rows.append(
            ImageStageResult(
                mode="image_direct",
                question_id=q.id,
                expected_transcript=exp_tx,
                actual_transcript=None,
                transcription_exact=False,
                char_error_rate=None,
                token_error_rate=None,
                option_extraction_ok=False,
                predicted_label=lbl_img,
                ground_truth=q.correct_answer,
                correct=ok_img,
                latency_s=round(time.monotonic() - t0, 4),
                error=err_img,
            )
        )

        # 4. full_pipeline
        full_ev = full_strat.evaluate_question(q, executor)
        rows.append(
            ImageStageResult(
                mode="full_pipeline",
                question_id=q.id,
                expected_transcript=exp_tx,
                actual_transcript=None,
                transcription_exact=False,
                char_error_rate=None,
                token_error_rate=None,
                option_extraction_ok=bool(full_ev.answered),
                predicted_label=full_ev.predicted_label,
                ground_truth=q.correct_answer,
                correct=full_ev.correct,
                latency_s=full_ev.latency_s,
                error="; ".join(full_ev.stage_failures.values()) if full_ev.stage_failures else "",
            )
        )

    summary: dict[str, dict[str, Any]] = {}
    for mode in ("text_only", "transcription", "image_direct", "full_pipeline"):
        sub = [r for r in rows if r.mode == mode]
        n = len(sub) or 1
        entry: dict[str, Any] = {
            "count": len(sub),
            "mean_latency_s": round(sum(r.latency_s for r in sub) / n, 4),
            "failure_rate": round(sum(1 for r in sub if r.error) / n, 4),
        }
        if mode == "transcription":
            cers = [r.char_error_rate for r in sub if r.char_error_rate is not None]
            ters = [r.token_error_rate for r in sub if r.token_error_rate is not None]
            entry["transcription_accuracy"] = round(sum(r.transcription_exact for r in sub) / n, 4)
            entry["mean_cer"] = round(sum(cers) / len(cers), 4) if cers else 1.0
            entry["mean_ter"] = round(sum(ters) / len(ters), 4) if ters else 1.0
            entry["option_extraction_rate"] = round(sum(r.option_extraction_ok for r in sub) / n, 4)
        else:
            entry["accuracy"] = round(sum(r.correct for r in sub) / n, 4)
        summary[mode] = entry

    return {"summary": summary, "rows": [r.__dict__ for r in rows]}
