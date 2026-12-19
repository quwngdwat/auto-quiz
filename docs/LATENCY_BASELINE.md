# LAT-0 Latency Baseline (`docs/LATENCY_BASELINE.md`)

Ngày đo: **2026-12-19**  
Môi trường đo: **Windows (máy local)**, Python trong `.venv`, Tesseract `C:\Program Files\Tesseract-OCR\tesseract.exe`.  
Trạng thái API key môi trường: `GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `COHERE_API_KEY` đều **missing** — **chưa đo thật** với provider mạng.

> Quy ước nhãn:
> - **`[đo thật]`**: đo trực tiếp trên máy này với dữ liệu thật (`benchmarks/images/*.png`).
> - **`[mô phỏng]`**: provider giả có `sleep` cố định; chỉ đo chi phí điều phối nội bộ, **không** đại diện tốc độ model thật.

## 1. Các bước xử lý cục bộ trên 5 ảnh `benchmarks/images/*.png` `[đo thật]`

| Bước | Median | Min | Max | Ghi chú |
| --- | ---: | ---: | ---: | --- |
| `sha256(img.tobytes())` | **4.5 ms** | 4.2 ms | 5.3 ms | Không phải nút thắt |
| `compute_phash` | **11.1 ms** | 10.6 ms | 11.2 ms | Không phải nút thắt |
| `thumbnail` | **1.7 ms** | 1.6 ms | 1.9 ms | Không phải nút thắt |
| `to_fast_data_url` (JPEG 720px) | **13.0 ms** | 12.4 ms | 27.8 ms | Kích thước data URL: median **29,507 B**, max **31,479 B** |
| `to_data_url` (PNG lossless) | **84.7 ms** | 80.6 ms | 94.9 ms | Kích thước data URL: median **175,686 B**, max **196,838 B** |
| `triage._tesseract_read` (`--psm 6`, đảo nền tối) | **276.8 ms** | 252.5 ms | 294.5 ms | **Vượt ~3.5× ngân sách `OCR_BUDGET = 80 ms`** |
| `capture.ocr.ocr_fallback` (cấu hình mặc định) | **375.6 ms** | 307.7 ms | 1,190.0 ms | Chậm hơn `triage_tesseract` và bị chạy lặp nếu cache/bank gọi lại |

**Phát hiện quan trọng từ baseline cục bộ:**
1. Ngân sách `OCR_BUDGET = 80 ms` hiện tại quá thấp so với Tesseract thực tế trên máy Windows này (`252.5–294.5 ms`), nên triage hầu như luôn bị `ocr timeout`.
2. `to_data_url` (PNG) tốn **84.7 ms** và nặng hơn **~6×** so với `to_fast_data_url` (JPEG 720px, 13.0 ms, ~29.5 KB).
3. `ocr_fallback` chậm hơn đáng kể (max **1.19 s**) so với `triage._tesseract_read`, củng cố nhu cầu gộp OCR một lần dùng chung ở LAT-2.

## 2. Chi phí điều phối `benchmarks.perf_profile` `[mô phỏng]`

Lệnh: `python -m benchmarks.perf_profile --runs 20 --latency-ms 30` (mỗi lần gọi provider giả ngủ 30 ms):

| Kịch bản | Mean | Median | p95 | Solves/s | Hit rate | Peak KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cold, all providers` | 191.0 ms | 187.3 ms | 193.2 ms | 5.2 | 0% | 6,586 |
| `warm exact cache` | 6.9 ms | 6.9 ms | 7.9 ms | 145.1 | 100% | 5,411 |
| `one provider down` | 186.7 ms | 186.8 ms | 193.3 ms | 5.4 | 0% | 5,995 |
| `stopped after 50 ms` | 115.5 ms | 117.3 ms | 122.5 ms | 8.7 | 0% | 5,798 |

`adaptive weights (181 questions x 4 models)`: fit `6.67 ms` median, decision `0.115 ms` median / `0.163 ms` p95.

## 3. Khung đo `benchmarks.latency_live --mock` `[mô phỏng]`

Lệnh: `python -m benchmarks.latency_live --mock --runs 2` (5 ảnh × 2 lượt = 10 mẫu mỗi đường, provider giả 20 ms cho `20b` và 40 ms cho model khác):

| Path | Samples | TTFA p50 (ms) | TTFA p95 (ms) | TTF p50 (ms) | TTF p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cache` | 10 | 4.4 | 5.1 | 4.4 | 5.1 |
| `fast` | 10 | 72.5 | 79.6 | 73.7 | 81.2 |
| `vision` | 10 | 71.8 | 77.9 | 71.8 | 77.9 |
| `accurate` | 10 | 167.8 | 185.1 | 167.8 | 185.1 |

## 4. Số liệu CHƯA đo được (cần người dùng chạy thật)

- **TTFT / TTFB thật** của Groq, Gemini, OpenRouter, Cohere (cần API key & mạng).
- **So sánh kết nối lạnh vs ấm** (`HEAD` TTFB trên `Session` mới vs `Session` tái sử dụng).
- **Chi phí capture màn hình thật trên Windows** và tác động của `WDA_EXCLUDEFROMCAPTURE`.

### Lệnh để tự chạy baseline live trên máy có API key

```powershell
# 1) Xem kế hoạch trước (không gửi request nào):
.\.venv\Scripts\python.exe -m benchmarks.latency_live --live --runs 2 --plan-only

# 2) Chạy thật (sẽ hỏi gõ "yes" trước khi gửi request):
.\.venv\Scripts\python.exe -m benchmarks.latency_live --live --runs 2

# 3) Tùy chọn đo kèm toàn bộ ảnh v2 (tốn quota nhiều hơn):
.\.venv\Scripts\python.exe -m benchmarks.latency_live --live --runs 1 --include-v2 --plan-only
```

Báo cáo sẽ được ghi vào `benchmarks/reports/latency/latency_report.json` và `benchmarks/reports/latency/latency_report.md`.
