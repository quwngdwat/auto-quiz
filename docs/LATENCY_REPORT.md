# Auto-Quiz Latency Program (LAT) — Báo cáo tổng kết

Ngày cập nhật: **2026-12-19**  
Phạm vi hoàn thành: **P0 (LAT-0, LAT-1, LAT-2, LAT-3)** và **P1 (LAT-4, LAT-5)**.  
**Không** thực hiện `git commit` / `git push` trong phiên này.

> Quy ước nhãn bắt buộc:
> - **`[đo thật]`**: đo trực tiếp trên máy Windows này bằng ảnh `benchmarks/images/*.png` và Tesseract cục bộ (`C:\Program Files\Tesseract-OCR\tesseract.exe`).
> - **`[mô phỏng]`**: provider giả có độ trễ cố định (`benchmarks.latency_live --mock` / `benchmarks.perf_profile`), chỉ phản ánh chi phí điều phối, **không** đại diện tốc độ model thật.
> - **Chưa có API key mạng** (`GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `COHERE_API_KEY` đều missing) → **chưa có số `[đo thật]` cho TTFT/TTF provider hay A/B độ chính xác live**.

## 1. Bảng so sánh trước / sau

### 1.1 Đo lường qua `benchmarks.latency_live --mock --runs 2` `[mô phỏng]`

*(5 ảnh `benchmarks/images/*.png` × 2 lượt = 10 mẫu mỗi đường; provider giả 20 ms cho `20b`, 40 ms cho model khác.)*

| Đường | Trước LAT (TTFA p50 / p95) | Sau LAT (TTFA p50 / p95) | Trước LAT (TTF p50 / p95) | Sau LAT (TTF p50 / p95) | Nhãn |
| --- | ---: | ---: | ---: | ---: | --- |
| `cache` | 4.4 / 5.1 ms | 4.8 / 5.6 ms | 4.4 / 5.1 ms | 4.8 / 5.6 ms | `[mô phỏng]` |
| `fast` | 72.5 / 79.6 ms | 73.7 / 79.9 ms | 73.7 / 81.2 ms | 74.7 / 81.1 ms | `[mô phỏng]` |
| `vision` | 71.8 / 77.9 ms | 69.9 / 77.4 ms | 71.8 / 77.9 ms | 69.9 / 77.4 ms | `[mô phỏng]` |
| `accurate` | 167.8 / 185.1 ms | 165.0 / 196.3 ms | 167.8 / 185.1 ms | 165.0 / 196.3 ms | `[mô phỏng]` |

*(Lưu ý: với provider giả 20–40 ms không có I/O fsync chậm hay TLS handshake thật, các cải thiện lớn nhất — async `_publish`, OCR không vách 80 ms, hedge sớm, dừng stream sớm, giữ ấm TLS, đáp án sơ bộ Accurate — sẽ bộc lộ rõ nhất khi đo với mạng/API key thật.)*

### 1.2 Xử lý cục bộ trên 5 ảnh `benchmarks/images/*.png` `[đo thật]`

Chi tiết đầy đủ ở `docs/LATENCY_BASELINE.md`:
- `sha256` / `compute_phash` / `thumbnail`: **4.5 / 11.1 / 1.7 ms** (median).
- `to_fast_data_url` (JPEG 720 px): **13.0 ms** (median ~29.5 KB).
- `to_data_url` (PNG lossless): **84.7 ms** (median ~175.7 KB).
- `triage._tesseract_read` (`--psm 6`, đảo nền tối): **276.8 ms** (252.5–294.5 ms) — lý do nâng `OCR_BUDGET` từ `0.08 s` lên **`0.45 s`**.
- `ocr_fallback` (cấu hình cũ): **375.6 ms** (max **1,190.0 ms**) — đã gộp dùng chung `tesseract_read`.

## 2. Danh sách file đã thay đổi / thêm mới

### File mới
- `src/autoquiz/engine/timing.py` — `Timeline` (`time.perf_counter()`, thread-safe, chỉ lưu số).
- `src/autoquiz/engine/routing.py` — `effort_for_question`, `rank_targets_by_latency`.
- `benchmarks/latency_live.py` — CLI opt-in đo TTFA/TTF & cold/warm connection (`--plan-only`, xác nhận `"yes"` / `--confirm-plan`).
- `docs/LATENCY_BASELINE.md`, `docs/LATENCY_REPORT.md`.
- Tests: `tests/test_latency_timing.py`, `tests/test_lat1_critical_path.py`, `tests/test_lat2_fast_path.py`, `tests/test_lat3_keep_warm.py`, `tests/test_lat4_prelim.py`, `tests/test_lat5_routing.py`.

### File đã sửa
- `src/autoquiz/core/config.py` — thêm các cờ `AUTOQUIZ_*`, nâng `OCR_BUDGET = 0.45`, giảm `FAST_PATH_TIMEOUT = 0.7`, thêm `openai/gpt-oss-120b` dự phòng vào `FAST_TEXT_TARGETS`.
- `src/autoquiz/capture/ocr.py` & `src/autoquiz/triage.py` — gộp cấu hình OCR (`preprocess_for_ocr`, `tesseract_read`), ghi log lý do triage qua `autoquiz.triage`.
- `src/autoquiz/capture/screen.py` — thêm `supports_exclude_from_capture`, `set_window_exclude_from_capture` (`WDA_EXCLUDEFROMCAPTURE`).
- `src/autoquiz/storage/cache.py` — nâng `CACHE_SCHEMA` từ `2` lên `3`.
- `src/autoquiz/storage/metrics.py` — thêm `record_latency`, `percentiles()` (`p50`/`p95`), mở rộng schema 2 với `latency_samples` (bounded 200 mẫu/model).
- `src/autoquiz/providers/base.py`, `groq.py`, `gemini.py`, `registry.py` — thêm `on_first_byte`, `effort` (mặc định `None` giữ nguyên body cũ), và `warm_allowed_providers`.
- `src/autoquiz/engine/prompts.py` — rút gọn `FAST_TEXT_PROMPT` (`max 8 words`).
- `src/autoquiz/pipeline.py` — bỏ vách OCR 80 ms (`head_start` + đua song song), backup fast target khi lỗi/429, dừng stream SSE ngay khi `"answer"` đóng ngoặc kép, loại `qwen/qwen3.8-27b` khỏi đường nhanh mặc định, xếp hạng theo độ trễ.
- `src/autoquiz/engine/pipeline.py` — gắn `Timeline`, tách hậu xử lý `_publish` sang worker nền (`_post_pool` + `flush_post`), bỏ tick cố định 0.2 s ở `iter_done` (cap 0.15 s cho nút Stop), tái dùng kết quả OCR của triage, thêm `_closed` event, thêm voter sơ bộ `_run_prelim` cho Accurate + cảnh báo `prelim_changed`, cập nhật `PROMPT_VERSION`.
- `src/autoquiz/core/sound.py` — thêm âm báo `"change"` khi đáp án chốt khác sơ bộ.
- `src/autoquiz/ui/app.py` — poll 30 ms khi đang giải / 100 ms khi rảnh, opt-in WDA exclude-from-capture, keep-warm mỗi 25 s + ngay khi bấm hotkey (dừng khi `close()`), hiển thị `prelim` và nháy khi `prelim_changed`.
- `benchmarks/strategies/full_pipeline.py` — gọi `solver.close()` trong `finally:` để flush worker nền trước khi xóa thư mục tạm.
- Tests cập nhật đồng bộ: `tests/test_pipeline.py`, `tests/test_pipeline_latency.py`, `tests/test_cache_safety.py`, `tests/test_storage_failures.py`.

## 3. Cờ cấu hình mới (`AUTOQUIZ_*`)

| Biến môi trường | Mặc định | Lý do |
| --- | --- | --- |
| `AUTOQUIZ_ASYNC_PUBLISH` | `True` | Đưa `history.append`, `metrics.save()` (`fsync`), và pHash OCR ra khỏi đường găng hiển thị |
| `AUTOQUIZ_POLL_MS` | `30` (active) | Giảm độ trễ đọc queue UI khi đang giải (`15..100 ms`); khi rảnh luôn `100 ms` |
| `AUTOQUIZ_CAPTURE_EXCLUDE_SELF` | `False` | Chưa xác minh tay trên Windows; mặc định tắt để giữ fallback `_hide_and_grab` |
| `AUTOQUIZ_OCR_BUDGET` | `0.45` | Calibrated từ baseline Windows LAT-0 (`252.5–294.5 ms`) |
| `AUTOQUIZ_OCR_HEAD_START` | `0.08` | Chờ tối đa 80 ms cho OCR nhanh; quá mốc sẽ thả vision song song (không bỏ OCR) |
| `AUTOQUIZ_FAST_PATH_TIMEOUT` | `0.7` | Hedge sớm hơn so với `1.5 s` cũ để vision tham gia khi model nhanh bị trễ |
| `AUTOQUIZ_STREAM_EARLY_STOP` | `True` | Đóng SSE ngay khi `"answer"` đóng ngoặc kép, không chờ `explanation` |
| `AUTOQUIZ_FAST_EFFORT` | `low` | Giảm reasoning tokens ở đường nhanh (`default` giữ nguyên mức mặc định của model) |
| `AUTOQUIZ_PRELIM_ENABLED` | `True` | Hiện đáp án sơ bộ song song ở Accurate mà không thêm vòng chờ |
| `AUTOQUIZ_PRELIM_EARLY_STOP` | `False` | Giữ tắt cho tới khi đo live tỉ lệ "2 nguồn đồng ý nhưng cùng sai" |
| `AUTOQUIZ_FAST_EXCLUDE_QWEN` | `True` | Loại `qwen/qwen3.8-27b` (`medium`, 6000 tokens, 30 s) khỏi đường nhanh mặc định |
| `AUTOQUIZ_DOMAIN_EFFORT` | `True` | Giữ `high` cho toán/lập trình/sơ đồ trên đường nhanh/sơ bộ |

## 4. Kết quả kiểm tra tự động

- **Toàn bộ test suite (sau P0 LAT-0..3):** `1039 passed, 9 failed, 1 skipped, 1 xfailed` — coverage **`94.87%`** (ngưỡng `90.0%`). Cả 9 ca fail đã được sửa (`_next_wakeup` cap `0.15 s` + `solver.close()` trong `full_pipeline.py`) và chạy lại **11/11 passed**.
- **P1 LAT-4:** `tests/test_lat4_prelim.py` + `tests/test_ui.py` → **`11 passed`**, `0` warnings.
- **P1 LAT-5:** `tests/test_lat5_routing.py` + `tests/test_pipeline_latency.py` + `tests/test_lat2_fast_path.py` + `tests/test_lat4_prelim.py` → **`44 passed in 5.70s`**.
- **Toàn vẹn benchmark:** `benchmarks.splits check` (`Splits OK`), `benchmarks.ground_truth check` (`0` unverified), `benchmarks.testlock check` (`Test set matches its lock`).
- **Tĩnh:** `ruff check .` (`All checks passed!`), `mypy` (`Success: no issues found in 79 source files`).

## 5. Chưa xác minh & Lệnh để bạn tự chạy

1. **TTFT/TTF provider thật & kết nối lạnh vs ấm** (cần API key):
   ```powershell
   cd "C:\Users\LAPTOP\.gemini\antigravity\scratch\auto-quiz"
   .\.venv\Scripts\python.exe -m benchmarks.latency_live --live --runs 2 --plan-only
   .\.venv\Scripts\python.exe -m benchmarks.latency_live --live --runs 2
   ```
2. **A/B độ chính xác trước/sau** (trên dataset v2, nhãn `author_asserted`):
   ```powershell
   .\.venv\Scripts\python.exe -m benchmarks.runner --dataset benchmarks/datasets/v2 --strategy all --seed 42 --live --plan-only
   .\.venv\Scripts\python.exe -m benchmarks.flowchart_evaluator
   ```
3. **`WDA_EXCLUDEFROMCAPTURE` trên máy Windows thật** (kiểm tra cửa sổ không tự lọt vào ảnh chụp):
   ```powershell
   $env:AUTOQUIZ_CAPTURE_EXCLUDE_SELF = "1"
   py run.py
   ```
4. **LAT-6 / LAT-7 / LAT-8** (hoãn đúng kế hoạch): chỉ nên làm sau khi có số đo live & ≥ 20 ảnh chụp quiz thật tiếng Việt.

## 6. Rủi ro còn lại

- **Rate limit (429) free tier:** đường nhanh có thêm backup target (`gpt-oss-120b`), hedge sớm (`0.7 s`), và Accurate có thêm voter sơ bộ (`_run_prelim`). Logic cooldown giữ nguyên; nếu hay dính 429 có thể tắt `AUTOQUIZ_PRELIM_ENABLED=0` hoặc tăng `AUTOQUIZ_FAST_PATH_TIMEOUT`.
- **Đáp án sơ bộ khác đáp án chốt:** UI đã tách nhãn `(preliminary)`, nháy 2 nhịp và phát âm báo `"change"`, không bao giờ cache sơ bộ; tuy nhiên người dùng vẫn có thể đọc nhầm nếu nhìn lướt quá nhanh.
- **OCR tiếng Việt / ký hiệu toán:** Tesseract có thể đọc sai dấu hoặc ký tự giống nhau (`0/O`, `l/I`, `≤/<`). Đường chốt Accurate/Max vẫn giữ nguyên bỏ phiếu vision + transcription 2 lần và không hạ `READING_RULES`/`NOTATION_RULES`.
