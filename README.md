<div align="center">

# Auto Solve

**A lightweight, always-on-top desktop quiz helper for self-study.**
Press one global hotkey to hide the window, capture your screen or a custom region, query multiple free cloud AI providers and local Ollama models in parallel, and display the consensus answer — preserving math symbols, formulas, code, and LaTeX formatting.

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)](#installation-windows)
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
> **For practice and self-study only.** Do not use this tool on exams, assessments, or graded coursework where AI assistance is prohibited.

---

## Features

- **Stealth One-Key Capture** — Press a global hotkey (default `` ` ``) to hide the window (`alpha = 0.0`), capture the screen without blocking your view, and restore automatically. Press again while running to abort early.
- **Flexible Capture Modes** — Captures your primary monitor (`monitors[1]`) and trims plain margins (never by brightness, so grey text in dark themes is kept), or lets you drag-select a saved **Custom region** (`Esc` or right-click cancels).
- **Careful Reading** — Screens are sent as lossless PNG (JPEG only when very large). In *Accurate* and *Max* modes two models copy the question independently; if numbers, symbols, negations, words or choices differ, a third one is asked. When no two agree, text-only models count half, the tie-breaker looks at the picture again and the status line warns you. The copied question is shown in the log.
- **Multi-Provider Parallel Voting** — Queries **Google Gemini**, **Groq**, **OpenRouter**, **Cohere**, and **Ollama (Local AI)** concurrently and aggregates answers via weighted voting.
- **Math, Code & LaTeX Preserved** — Handles multiple-choice, tables, short-answer, SQL/code, and math/science problems. Keeps Unicode symbols (`σ, Π, ⋈, ∫, Σ, √, ≤, ≠...`) and LaTeX (`\frac`, `\sqrt`, etc.) intact. Equivalent notations (`\frac{1}{2}` vs `1/2`, `x^{2}` vs `x²`, `\leq` vs `≤`) merge when voting, while distinct symbols (`Σ` vs `σ`, `O(n)` vs `o(n)`) stay separate.
- **Option Alignment & Tie-Breaking** — Transcribes numbered options (`1)`–`4)`), fuzzy-matches model replies against option text to fix off-by-one choices, and runs a `groq/openai/gpt-oss-120b#verify` tie-breaker (a vision model if the copied question is doubtful) when top two options are within `1.2` points.
- **Dynamic Accuracy Weighting** — Grade answers with **Correct** or **Wrong** to log feedback to `quiz_history.jsonl`. Once a model has `>= 8` graded questions, its voting weight auto-scales between `0.5x` and `1.6x`.
- **Smart Cache & Cooldowns** — 10-minute MD5 screen cache for instant repeat hits, plus automatic cooldown tracking on HTTP `429`, `404`, and `5xx` errors.
- **Quality-of-Life Extras** — Click any displayed answer to copy it to your clipboard, enable **Auto loop** (`0.5s`–`30s` delay), and enjoy non-blocking synthesized Windows audio cues.

---

## How It Works

```mermaid
flowchart TD
    A["Hotkey / Solve now"] --> B["Hide window & capture screen/region (mss)"]
    B --> C{"10-min MD5 cache hit?\n(non-Max mode)"}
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

1. **Capture & Cache Check** — Sets window opacity to `0.0`, captures via `mss`, and checks the 10-minute in-memory MD5 cache (skipped in *Max accuracy* mode).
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

Requires **Python 3.x** (with `tkinter` included in standard Windows installers).

```bash
git clone https://github.com/quwngdwat/auto-quiz.git
cd auto-quiz
py -m pip install -r requirements.txt
```

<details>
<summary><strong>Installed packages</strong></summary>

- `mss>=9.0.0` — Fast screen and region capture
- `requests>=2.31.0` — HTTP client for cloud APIs and Ollama
- `keyboard>=0.13.5` — Global hotkey listener
- `pillow>=10.0.0` — Image processing, auto-cropping, and previews
- `pytesseract>=0.3.10` — Python wrapper for Tesseract-OCR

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
py autoquiz.py
```

---

## Configuration

### Cloud API Keys

Add keys via **Settings -> API KEYS -> Save keys** inside the app, or via environment variables (`quiz_config.json` takes precedence):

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

- **Default hotkey:** `` ` `` (backtick)
- **Built-in presets:** `` ` ``, `f1`, `f2`, `f4`, `f8`, `f9`, `f10`, `alt+q`, `alt+s`, `ctrl+space`, `caps lock`, `insert` (or any custom `keyboard` combo).

<details>
<summary><strong><code>quiz_config.json</code> reference</strong></summary>

| Key | Description |
| :--- | :--- |
| `api_key`, `gemini_key`, `openrouter_key`, `cohere_key` | Cloud provider API keys (plain text) |
| `hotkey` | Global capture/stop hotkey (default `` "`" ``) |
| `capture_mode` | `"Full screen"` or `"Custom region"` |
| `region` | Saved `[left, top, width, height]` or dict for custom region |
| `ollama_model` | Optional pinned Ollama model (e.g. `"llava:latest"`) |
| `ui_settings_open`, `ui_log_open` | Persisted collapse state for Settings and Log panels |

</details>

---

## Usage

1. **Select capture area** — Keep **Full screen** (auto-crops bright quiz area) or switch to **Custom region** -> **Select** and drag over the quiz window.
2. **Pick mode & model** — Keep **Auto (race all)** + **Accurate (vote)** for best balance.
3. **Solve** — Click **Solve now** or press your hotkey (default `` ` ``). Enable **Auto loop** (`0.5s`–`30s`) for continuous capture.
4. **Copy & grade** — Click the answer text to copy to clipboard; click **Correct** or **Wrong** to train dynamic weights.

<details>
<summary><strong>Dynamic Weights & Model Stats</strong></summary>

Click **Model stats** in the UI to inspect live performance from `quiz_history.jsonl` (total solved/graded, average & max solve time, agreement rate, latency, odd responses).

Once a model reaches **8+** graded questions, its base voting weight scales automatically:

$$\text{multiplier} = \text{clamp}\left(0.4 + 1.2 \times \frac{\text{good} + 1}{\text{total} + 2},\; 0.5,\; 1.6\right)$$

</details>

---

## Testing

Run the offline unit & mock end-to-end test suite (no API keys or network required):

```bash
py -m pytest test_autoquiz.py
```

---

## Local Files & Privacy

> [!NOTE]
> `quiz_config.json` (contains plain-text API keys) and `quiz_history.jsonl` are both listed in `.gitignore` so they are never committed to Git.

- Screen captures and transcripts are sent only to cloud providers you configured with a key.
- Close sensitive windows before using **Full screen**, isolate the quiz with **Custom region**, or remove all cloud keys and use **Ollama** for 100% offline inference.

<details>
<summary><strong>Limitations & Troubleshooting</strong></summary>

- **The AI reads the question wrong:** Use **Custom region** around just the question and choices (Gemini and Groq give each image a fixed token budget, so a tight region means sharper text), zoom the page in, and compare *What the AI read* in the log with your screen.
- **Primary monitor only:** Full-screen capture targets `monitors[1]`. Move your quiz window to your primary display.
- **Hotkey ignored in elevated apps:** Run your terminal / `py autoquiz.py` as Administrator if the target app runs elevated.
- **Text-only models skipped:** They require a working vision model or **Tesseract-OCR** installed in a supported path.
- **Audio cues:** Uses Windows `winsound` (silently disabled on non-Windows OS).
- **Rate limits (`429`):** Check the in-app log panel for `[paused]` cooldown timers or `[error]` details.

</details>

---

<div align="center">
  <sub>Licensed under the <a href="LICENSE">MIT License</a></sub>
</div>
