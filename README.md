<div align="center">

# Auto Solve

**A transparent desktop study helper.**
Press a hotkey to capture your screen or a custom region, query multiple free cloud AI providers and local Ollama models in parallel, and display the consensus answer — preserving math symbols, formulas, code, and LaTeX formatting.

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](#installation-windows)
[![Platform](https://img.shields.io/badge/Platform-Windows-0078D6?style=for-the-badge&logo=windows&logoColor=white)](#installation-windows)
[![Ollama](https://img.shields.io/badge/Local_AI-Ollama-000000?style=for-the-badge&logo=ollama&logoColor=white)](#local-ai-with-ollama-optional)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)](LICENSE)

[Features](#features) •
[How It Works](#how-it-works) •
[Providers & Models](#supported-providers--models) •
[Installation](#installation-windows) •
[Configuration](#configuration) •
[Usage](#usage) •
[Testing](#testing)

</div>

> [!WARNING]
> **For practice, self-study and other places where AI help is allowed.** Do not use this tool on exams, assessments, or graded coursework where AI assistance is prohibited.

---

## Features

- **One-Key Capture** — Press the hotkey (default `F9`). The window turns transparent for a moment so its own text is not captured, then returns. Press again to stop.
- **You control the data** — Nothing goes to a cloud provider without your consent; history can be limited, disabled or deleted.
- **Flexible Capture Modes** — Captures your primary monitor (`monitors[1]`) and trims plain margins (never by brightness, so grey text in dark themes is kept), or lets you drag-select a saved **Custom region** (`Esc` or right-click cancels).
- **Careful Reading** — Screens are sent as lossless PNG (JPEG only when very large). In *Accurate* and *Max* modes two models copy the question independently; if numbers, symbols, negations, words or choices differ, a third one is asked. When no two agree, text-only models count half, the tie-breaker looks at the picture again and the status line warns you. The copied question is shown in the log.
- **Multi-Provider Parallel Voting** — Queries **Google Gemini**, **Groq**, **OpenRouter**, **Cohere**, and **Ollama (Local AI)** concurrently and aggregates answers via weighted voting.
- **Math, Code & LaTeX Preserved** — Handles multiple-choice, tables, short-answer, SQL/code, and math/science problems. Keeps Unicode symbols (`σ, Π, ⋈, ∫, Σ, √, ≤, ≠...`) and LaTeX (`\frac`, `\sqrt`, etc.) intact. Equivalent notations (`\frac{1}{2}` vs `1/2`, `x^{2}` vs `x²`, `\leq` vs `≤`) merge when voting, while distinct symbols (`Σ` vs `σ`, `O(n)` vs `o(n)`) stay separate.
- **Option Alignment, Confidence & Tie-Breaking** — Transcribes numbered options (`1)`–`4)`), fuzzy-matches model replies against option text to fix off-by-one choices, displays a **Confidence Score** (`0–99%`) computed from vote weight share, model agreement, historical accuracy, and reading certainty, and runs a `groq/openai/gpt-oss-120b#verify` tie-breaker when top two options are within `1.2` points.
- **Dynamic Accuracy Weighting** — Grade answers with **Correct** or **Wrong** to log feedback to `quiz_history.jsonl`. Once a model has `>= 8` graded questions, its voting weight auto-scales between `0.5x` and `1.6x`.
- **Smart Cache & Cooldowns** — 10-minute screen cache for instant repeat hits, plus automatic cooldown tracking on HTTP `429`, `404`, and `5xx` errors.
- **Quality-of-Life Extras** — Click any displayed answer to copy it to your clipboard, enable **Auto loop** (`0.5s`–`30s` delay), and enjoy non-blocking synthesized Windows audio cues.

---

## How It Works

```mermaid
flowchart TD
    A["Hotkey / Solve now"] --> B["Hide window & capture screen/region (mss)"]
    B --> C{"10-min cache hit?\n(non-Max mode)"}
    C -- Yes --> Z["Return cached answer"]
    C -- No --> D["Parallel Vision Models\n(Gemini, Groq Qwen, Ollama, OpenRouter)"]
    D --> E["Question copied by two models\n(third if they differ, Tesseract-OCR fallback)"]
    E --> F["Text-Only Models\n(GPT OSS 120B/20B, Cohere)"]
    D --> G["Option Alignment & Weighted Voting"]
    F --> G
    G --> H{"Top 2 within 1.2 pts?"}
    H -- Yes --> I["#verify tie-breaker"]
    H -- No --> J["Final Answer + Log to quiz_history.jsonl"]
    I --> J
```

1. **Capture & Cache Check** — Sets window opacity to `0.0`, captures via `mss`, and checks the 10-minute in-memory cache (skipped in *Max accuracy* mode).
2. **Parallel Vision & Transcription** — Queries vision models in parallel while the question, tables, and numbered options (`1)`–`4)`) are copied as text (twice, outside *Fastest* mode).
3. **Text-Only Solvers** — `gpt-oss-120b`, `gpt-oss-20b`, and Cohere solve from the vision transcript, falling back to local **Tesseract-OCR** if transcription fails.
4. **Weighted Voting & Early Stopping** — Normalizes answers only for comparison (preserving displayed formatting). In *Accurate* mode, stops early once the leader has **3** non-weak model agreements across **2+** providers or an unbeatable lead (waiting up to `6s` for `gpt-oss-120b`), and only if at least one model that saw the picture agrees.

---

## Supported Providers & Models

In **Auto (race all)** mode, Auto Solve queries all configured main models in parallel. If fewer than **2** main models are usable, it automatically falls back to **OpenRouter** backup models (and **Ollama** if running). You can also pin a single model from the UI dropdown.

| Provider | Model ID | Type | Base Weight | Role / Notes |
| :--- | :--- | :---: | :---: | :--- |
| **Groq** | `openai/gpt-oss-120b` | Text | `1.6` | Primary text solver & `#verify` tie-breaker (`1.5`) |
| **Google Gemini** | `gemini-3.5-flash-lite` | Vision | `1.4` | Primary vision solver & screen transcriber |
| **Google Gemini** | `gemini-3.1-flash-lite` | Vision | `1.3` | Primary vision solver & preferred transcriber |
| **Groq** | `openai/gpt-oss-20b` | Text | `1.0` | Fast text solver |
| **Groq** | `qwen/qwen3.8-27b` | Vision | `0.7` | Secondary vision solver |
| **Cohere** | `command-r-plus-08-2024` | Text | `0.45` | Secondary text solver *(weak; excluded from early-stop)* |
| **Cohere** | `command-r-08-2024` | Text | `0.3` | Fast secondary text solver *(weak)* |
| **OpenRouter** | `openrouter/free` | Vision | `1.0` | Auto-backup when `< 2` main models available |
| **OpenRouter** | `google/gemma-3-27b-it:free` | Vision | `1.0` | Auto-backup when `< 2` main models available |
| **Ollama (Local)** | `llava`, `gemma3`, `qwen2.5vl`, `qwen3-vl`, `llama4`, `moondream`, `minicpm-v`, `bakllava`, `mistral-small3` | Vision / Text | `0.6` | Offline on `127.0.0.1:11434` (`keep_alive: 30m`); `llava`, `bakllava`, `moondream` weigh `0.3` |

### Solving Modes

| Mode | Timeout | Read twice | Early Stop | Tie-Breaker | Cache | Best For |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Fastest** | `15s` (`60s` w/ Ollama) | No | First valid answer | No | Read-only | Quick lookups |
| **Accurate** *(default)* | `20s` (`60s` w/ Ollama) | Yes | Yes (`3` agrees, `2+` providers) | Yes (`< 1.2`) | Read & write (`10m`) | Everyday self-study |
| **Max accuracy** | `35s` | Yes | Disabled | Yes (`< 1.2`) | Bypassed | Hard or disputed questions |

Reading twice costs one extra API call per question (more when the copies differ), so free-tier rate limits are reached sooner.

---

## Installation (Windows)

### 1. Clone & Install Dependencies

Requires **Python 3.10+** (with `tkinter` included in standard Windows installers).

```bash
git clone https://github.com/quwngdwat/auto-quiz.git
cd auto-quiz
py -m pip install -r requirements.txt
```

<details>
<summary><strong>Installed packages</strong></summary>

- `mss`, `requests`, `keyboard`, `pillow`, `keyring` (plus optional `pytesseract` via `.[ocr]`; see [`pyproject.toml`](pyproject.toml)).

</details>

### 2. Install Tesseract-OCR *(Optional, Recommended)*

> [!TIP]
> Installing [Tesseract-OCR](https://github.com/tesseract-ocr/tesseract) enables local OCR fallback so text-only models (`gpt-oss-120b`, Cohere) keep working even if vision transcription fails.

<details>
<summary><strong>Auto-detected Tesseract paths</strong></summary>

1. `TESSERACT_CMD` environment variable
2. System `PATH`
3. `C:\Program Files\Tesseract-OCR\tesseract.exe`
4. `C:\Program Files (x86)\Tesseract-OCR\tesseract.exe`
5. `%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe`

</details>

### 3. Run

```bash
py run.py
```

---

## Configuration

### Cloud API Keys

Add keys via **Settings -> API KEYS -> Save keys** (stored in Windows Credential Manager), or via environment variables (saved keys take precedence):

| Provider | Environment Variable | `quiz_config.json` Key | Get Key |
| :--- | :--- | :--- | :--- |
| **Groq** | `GROQ_API_KEY` | `api_key` | [console.groq.com/keys](https://console.groq.com/keys) |
| **Google Gemini** | `GEMINI_API_KEY` | `gemini_key` | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) |
| **OpenRouter** | `OPENROUTER_API_KEY` | `openrouter_key` | [openrouter.ai/keys](https://openrouter.ai/keys) |
| **Cohere** | `COHERE_API_KEY` | `cohere_key` | [dashboard.cohere.com/api-keys](https://dashboard.cohere.com/api-keys) |

### Local AI with Ollama *(Optional)*

1. Install [Ollama](https://ollama.com) and pull a vision model:
   ```bash
   ollama pull qwen2.5vl
   ```
   `llava` also works but often misreads small screen text. With several vision models installed, the better reader is picked.
2. Keep Ollama running on `http://127.0.0.1:11434`. Auto Solve queries `/api/tags`, prioritizes vision models automatically, and keeps the model warm in RAM (`keep_alive: 30m`).
3. To pin a specific model, set `"ollama_model": "<model-name>"` in `quiz_config.json`.

### Hotkeys & `quiz_config.json`

- **Default hotkey:** `F9`
- **Built-in presets:** `` ` ``, `f1`, `f2`, `f4`, `f8`, `f9`, `f10`, `alt+q`, `alt+s`, `ctrl+space`, `insert` (or any custom `keyboard` combo).

<details>
<summary><strong><code>quiz_config.json</code> reference</strong></summary>

| Key | Description |
| :--- | :--- |
| `api_key`, `gemini_key`, `openrouter_key`, `cohere_key` | Only used when no system credential store is available (plain text) |
| `consent` | Cloud providers allowed to receive data |
| `history_enabled`, `history_days` | History on/off and retention (`0` = forever) |
| `hotkey` | Global capture/stop hotkey (default `"f9"`) |
| `capture_mode` | `"Full screen"` or `"Custom region"` |
| `region` | Saved `[x1, y1, x2, y2]` as `0..1` fractions of the primary screen |
| `ollama_model` | Optional pinned Ollama model (e.g. `"llava:latest"`) |
| `ui_log_open` | Persisted collapse state for the Log panel |

</details>

---

## Usage

1. **Select capture area** — Keep **Full screen** (trims plain margins) or switch to **Custom region** -> **Select** and drag over the quiz window.
2. **Pick mode & model** — Keep **Auto (race all)** + **Accurate (vote)** for best balance.
3. **Solve** — Click **Solve now** or press your hotkey (default `F9`). Enable **Auto loop** (`0.5s`–`30s`) for continuous capture.
4. **Copy & grade** — Click the answer text to copy to clipboard; click **Correct** or **Wrong** to train dynamic weights.

<details>
<summary><strong>Dynamic Weights & Model Stats</strong></summary>

Click **Model stats** in the UI to inspect live performance from `quiz_history.jsonl` and `quiz_metrics.json` (total solved/graded, provider accuracy, average & max latency, agreement rate, cache hit rate, odd responses).

Once a model reaches **8+** graded questions, its base voting weight scales automatically:

$$\text{multiplier} = \text{clamp}\left(0.4 + 1.2 \times \frac{\text{good} + 1}{\text{total} + 2},\; 0.5,\; 1.6\right)$$

> Grading is binary (**Correct** / **Wrong**): when marked **Wrong**, models that voted for the wrong answer are penalized, while disagreeing models are not credited because the true answer is not recorded.

</details>

---

## Testing & Benchmark V2

```bash
py -m pip install -e ".[dev,ocr]"
py -m pytest --cov
ruff check .
mypy
```

Run the reproducible **Benchmark V2** evaluation (`single`, `majority`, `weighted`, `dynamic`, `full` + separate image benchmark) offline with deterministic mocks or explicitly against live APIs:

```bash
# Offline deterministic mock run (no API keys required; validates pipeline & metrics only)
python -m benchmarks.runner --dataset benchmarks/datasets/v2 --strategy all --seed 42 --mock --include-image

# Live provider benchmark (explicit opt-in; requires provider keys in environment)
python -m benchmarks.runner --dataset benchmarks/datasets/v2 --strategy weighted --seed 42 --live
```

- **Dataset (`benchmarks/datasets/v2`):** 211 verified questions (181 text across `mathematics`, `programming`, `database`, `networking`, `general_knowledge` + 30 rendered PNG `image_based` questions) with SHA-256 manifest verification and stratified 60/20/20 `train`/`validation`/`test` splits.
- **Metrics & Reports:** Outputs `benchmark_results.json`, `benchmark_summary.md`, `benchmark_comparison.csv`, and `benchmark_metadata.json` covering classification, validation-calibrated Brier/ECE, monotonic latency percentiles, unknown-safe token costs, McNemar p-values, and 95% bootstrap CIs.
- **Note:** Mock simulation numbers must never be treated as real model accuracy; no live provider benchmark results are published yet.

### Flowchart benchmark and latency tests

```bash
python -m benchmarks.generate_benchmark_images   # redraws benchmarks/images/fc_00*.png (also done automatically when missing)
python -m benchmarks.flowchart_evaluator --mock   # offline harness check (oracle provider, not real accuracy)
python -m benchmarks.flowchart_evaluator          # live: needs GROQ_API_KEY and/or GEMINI_API_KEY
py -m pytest tests/test_pipeline_latency.py       # OCR triage <80 ms, fast path <800 ms, cancellation <200 ms (mocked network)
```

The 5 questions (`benchmarks/datasets/flowchart_benchmark.json`) cover iteration, branching, Euclid GCD, array processing and nested loops; `tests/test_flowchart_benchmark.py` re-derives every answer key by running the algorithm.

## Documentation

[Architecture](docs/ARCHITECTURE.md) • [Benchmark V2](docs/BENCHMARK_V2.md) • [Methodology](docs/BENCHMARK_METHODOLOGY.md) • [V2 Audit](docs/BENCHMARK_V2_AUDIT.md) • [Threat model](docs/THREAT_MODEL.md) • [Changelog](CHANGELOG.md)

---

## Local Files & Privacy

- API keys: system credential store (`keyring`). Without one they are saved as plain text and the app warns.
- `quiz_config.json`, `quiz_history.jsonl`, `quiz_metrics.json` are stored in `%APPDATA%\AutoSolve` (never committed to Git). Legacy files in the current directory are migrated once on startup. History is not encrypted.
- Screenshots are not written to disk. Only providers you allowed receive them.
- For offline use, untick every cloud provider and use a local Ollama model.

<details>
<summary><strong>Limitations & Troubleshooting</strong></summary>

- **The AI reads the question wrong:** Use **Custom region** around just the question and choices (Gemini and Groq give each image a fixed token budget, so a tight region means sharper text), zoom the page in, and compare *What the AI read* in the log with your screen.
- **Primary monitor only:** Full-screen capture targets `monitors[1]`. Move your quiz window to your primary display.
- **Hotkey ignored in elevated apps:** Run your terminal / `py run.py` as Administrator if the target app runs elevated.
- **Text-only models skipped:** They require a working vision model or **Tesseract-OCR** installed in a supported path.
- **Audio cues:** Uses Windows `winsound` (silently disabled on non-Windows OS).
- **Rate limits (`429`):** Check the in-app log panel for `[paused]` cooldown timers or `[error]` details.

</details>

---

<div align="center">
  <sub>Licensed under the <a href="LICENSE">MIT License</a></sub>
</div>
