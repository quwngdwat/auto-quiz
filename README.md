# Auto Solve

A lightweight, always-on-top desktop quiz helper for self-study. Press a single global hotkey to hide the app, capture your screen or a custom region, query multiple free cloud AI providers and local Ollama models in parallel, and display the consensus answer—preserving math symbols, formulas, code, and LaTeX formatting.

> **Disclaimer:** For practice and self-study only. Do not use this on exams, assessments, or graded coursework where AI assistance is prohibited.

---

## Table of Contents

- [Features](#features)
- [How It Works](#how-it-works)
- [Supported Providers & Models](#supported-providers--models)
- [Solving Modes](#solving-modes)
- [Installation (Windows)](#installation-windows)
- [Configuration](#configuration)
  - [Cloud API Keys](#cloud-api-keys)
  - [Local AI with Ollama (Optional)](#local-ai-with-ollama-optional)
  - [Hotkeys](#hotkeys)
  - [`quiz_config.json` Reference](#quiz_configjson-reference)
- [Usage](#usage)
- [Dynamic Weights & Model Stats](#dynamic-weights--model-stats)
- [Local Files & Privacy](#local-files--privacy)
- [Limitations & Troubleshooting](#limitations--troubleshooting)

---

## Features

- **One-key capture:** Press a customizable global hotkey (default `` ` ``) to temporarily hide the window (`alpha = 0.0`), capture the question, and restore the UI without blocking your screen. Press the hotkey again while running to stop early.
- **Flexible capture areas:**
  - **Full screen:** Captures the primary monitor (`monitors[1]`) and automatically detects/crops the active bright quiz area.
  - **Custom region:** Drag-to-select a fixed screen region (`Esc` or right-click to cancel). The coordinates are saved across sessions.
- **Multi-provider parallel voting:** Queries **Google Gemini**, **Groq**, **OpenRouter**, **Cohere**, and **Ollama (Local AI)** concurrently and combines their answers using weighted voting.
- **Broad format support:** Handles multiple-choice questions, data tables, short-answer/fill-in-the-blank prompts, SQL/code snippets, and math/science problems. Preserves Unicode math symbols (`σ, Π, ⋈, ∫, Σ, √, ≤, ≠...`) and LaTeX (`\frac`, `\sqrt`, etc.) in the question's original language.
- **Option alignment & tie-breaking:** Transcribes numbered options (`1)`, `2)`, `3)`, `4)`), matches model answers against option text to correct misnumbered choices, and runs an automatic `gpt-oss-120b` tie-breaker when the top two options are close.
- **Dynamic accuracy weighting:** Grade answers with **✓ Correct** or **✗ Wrong** to log real accuracy to `quiz_history.jsonl`. Once a model has at least 8 graded questions, its voting weight scales automatically (`0.5×` to `1.6×`).
- **Smart caching & rate-limit resilience:**
  - **10-minute MD5 screen cache:** Returns instant results if the exact same screen is captured again (skipped in *Max accuracy* mode and invalidated if marked wrong).
  - **Cooldown tracking:** Detects HTTP `429`, `404`, and `5xx` responses, parses retry/cooldown durations, and temporarily skips affected models.
- **Quality-of-life extras:** Click any displayed answer to copy it to your clipboard, enable **Auto loop** with a configurable delay (`0.5s`–`30s`), and enjoy optional non-blocking synthesized audio cues on Windows.

---

## How It Works

```mermaid
flowchart TD
    A["Hotkey / Solve now"] --> B["Hide window & capture screen/region (mss)"]
    B --> C{"10-min MD5 cache hit?\n(non-Max mode)"}
    C -- Yes --> Z["Return cached answer"]
    C -- No --> D["Parallel Vision Models\n(Gemini, Groq Qwen, Ollama, OpenRouter)"]
    D --> E["Hedged Vision Transcription\n(or Tesseract-OCR fallback)"]
    E --> F["Text-Only Models\n(GPT OSS 120B/20B, Cohere)"]
    D --> G["Option Alignment & Weighted Voting"]
    F --> G
    G --> H{"Top 2 within 1.2 pts?"}
    H -- Yes --> I["gpt-oss-120b#verify tie-breaker"]
    H -- No --> J["Final Answer + Log to quiz_history.jsonl"]
    I --> J
```

1. **Capture & Cache Check:** The window opacity is briefly set to `0.0` so it never obscures the question. `mss` grabs either the primary monitor (auto-cropped to the bright quiz region) or your saved custom region. An MD5 hash of the image checks the 10-minute in-memory cache.
2. **Parallel Vision & Transcription:** Available vision models are queried in parallel. Simultaneously (outside *Fastest* mode or when text-only models are enabled), a hedged transcription task extracts the question, tables, and numbered options (`1)`, `2)`, `3)`, `4)`).
3. **Text-Only Solvers:** If **Tesseract-OCR** is installed, text-only models (`gpt-oss-120b`, `gpt-oss-20b`, Cohere) receive the vision transcript (falling back to local OCR if transcription fails).
4. **Option Alignment & Weighted Voting:** Each model's response is normalized and fuzzy-matched against the transcribed options to fix off-by-one or misnumbered choices. Votes are summed by model weight.
   - **Early stopping** *(Accurate mode)*: Stops early once **3** non-weak models across at least **2** independent providers agree (and `gpt-oss-120b` has finished or `> 6s` has elapsed), or when the current leader cannot be overtaken by pending cloud models.
   - **Tie-breaker:** If a transcript is available and the top two choices are within `1.2` points, `groq/openai/gpt-oss-120b#verify` (weight `1.5`) evaluates every option one by one to break the tie.

---

## Supported Providers & Models

In **Auto (race all)** mode, Auto Solve queries all configured main models in parallel. If fewer than **2** main models are usable (missing keys, offline, or in cooldown), it automatically falls back to **OpenRouter** backup models (and **Ollama** if running).

| Provider | Model ID | Type | Base Weight | Role / Notes |
| :--- | :--- | :--- | :---: | :--- |
| **Groq** | `openai/gpt-oss-120b` | Text | `1.6` | Primary high-weight text solver; also runs as `#verify` tie-breaker (`1.5`) |
| **Google Gemini** | `gemini-3.5-flash-lite` | Vision | `1.4` | Primary vision solver & screen transcriber |
| **Google Gemini** | `gemini-3.1-flash-lite` | Vision | `1.3` | Primary vision solver & preferred screen transcriber |
| **Groq** | `openai/gpt-oss-20b` | Text | `1.0` | Fast text solver |
| **Groq** | `qwen/qwen3.8-27b` | Vision | `0.7` | Secondary vision solver |
| **Cohere** | `command-r-plus-08-2024` | Text | `0.45` | Secondary text solver (weak provider; excluded from early-stop count) |
| **Cohere** | `command-r-08-2024` | Text | `0.3` | Fast secondary text solver (weak provider) |
| **OpenRouter** | `openrouter/free` | Vision | `1.0` | Automatic backup when `< 2` main models are available |
| **OpenRouter** | `google/gemma-3-27b-it:free` | Vision | `1.0` | Automatic backup when `< 2` main models are available |
| **Ollama (Local)** | Auto-detected (e.g. `llava`, `gemma3`, `qwen2.5vl`, `qwen3-vl`, `llama4`, `moondream`, `minicpm-v`, `bakllava`, `mistral-small3`) | Vision / Text | `0.6` | Runs offline on `127.0.0.1:11434`, preloaded into RAM (`keep_alive: 30m`) |

> **Important note on text-only models:** Text-only models (`gpt-oss-120b`, `gpt-oss-20b`, Cohere) are only enabled when **Tesseract-OCR** is installed and detected, ensuring they always have an OCR fallback if vision transcription is unavailable.

You can also select a single specific model instead of **Auto (race all)** from the model dropdown in the UI.

---

## Solving Modes

| Mode | Timeout | Early Stopping | Tie-Breaker | Cache | Best For |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Fastest (less accurate)** | `15s` (`60s` w/ Ollama) | Returns first valid answer | No | Reads cache; does not write single-model hits | Quick lookups where speed matters most |
| **Accurate (vote)** *(default)* | `15s` (`60s` w/ Ollama) | Yes (3 agreements across 2+ providers, or unbeatable lead) | Yes (if gap `< 1.2`) | Read & write (`>= 2` agreeing models, 10 min) | Everyday self-study (best speed/accuracy balance) |
| **Max accuracy (slow)** | `35s` | Disabled (waits for all models) | Yes (if gap `< 1.2`) | Bypassed (always fresh) | Hard questions or when models disagree |

---

## Installation (Windows)

### 1. Prerequisites
- **Python 3.x** (with `tkinter` included, which comes with standard Windows Python installers).

### 2. Clone the repository & install dependencies

```bash
git clone https://github.com/quwngdwat/auto-quiz.git
cd auto-quiz
py -m pip install -r requirements.txt
```

This installs:
- `mss>=9.0.0` — Fast screen and region capture
- `requests>=2.31.0` — HTTP client for cloud APIs and local Ollama
- `keyboard>=0.13.5` — Global hotkey listener
- `pillow>=10.0.0` — Image processing, auto-cropping, and previews
- `pytesseract>=0.3.10` — Python wrapper for Tesseract-OCR

### 3. Install Tesseract-OCR *(Optional, strongly recommended)*
Installing [Tesseract-OCR](https://github.com/tesseract-ocr/tesseract) enables the OCR fallback and unlocks high-weight text-only models (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, and Cohere).

Auto Solve automatically searches for `tesseract.exe` in:
1. `TESSERACT_CMD` environment variable
2. System `PATH`
3. `C:\Program Files\Tesseract-OCR\tesseract.exe`
4. `C:\Program Files (x86)\Tesseract-OCR\tesseract.exe`
5. `%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe`

### 4. Run the app

```bash
py autoquiz.py
```

---

## Configuration

### Cloud API Keys
You can enter API keys directly inside the app under **Settings → API KEYS → Save keys**, or set them as environment variables (stored keys in `quiz_config.json` take precedence over environment variables):

| Provider | Environment Variable | `quiz_config.json` Key | Where to Get a Key |
| :--- | :--- | :--- | :--- |
| **Groq** | `GROQ_API_KEY` | `api_key` | [console.groq.com/keys](https://console.groq.com/keys) |
| **Google Gemini** | `GEMINI_API_KEY` | `gemini_key` | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) |
| **OpenRouter** | `OPENROUTER_API_KEY` | `openrouter_key` | [openrouter.ai/keys](https://openrouter.ai/keys) |
| **Cohere** | `COHERE_API_KEY` | `cohere_key` | [dashboard.cohere.com/api-keys](https://dashboard.cohere.com/api-keys) |

### Local AI with Ollama *(Optional)*
1. Download and install [Ollama](https://ollama.com).
2. Pull a vision model (recommended) or text model:
   ```bash
   ollama pull llava
   ```
3. Keep Ollama running on `http://127.0.0.1:11434`. Auto Solve queries `/api/tags`, prioritizes vision models automatically, and preloads the selected model into RAM (`keep_alive: 30m`).
4. To pin a specific local model instead of auto-selecting, add `"ollama_model": "<model-name>"` to `quiz_config.json`.

### Hotkeys
- **Default hotkey:** `` ` `` (backtick)
- **Built-in presets:** `` ` ``, `f1`, `f2`, `f4`, `f8`, `f9`, `f10`, `alt+q`, `alt+s`, `ctrl+space`, `caps lock`, `insert`
- **Custom hotkey:** Type any `keyboard`-compatible combination in **Settings → Hotkey** and save.

### `quiz_config.json` Reference
Created automatically in the working directory when you save settings:

| Key | Description |
| :--- | :--- |
| `api_key`, `gemini_key`, `openrouter_key`, `cohere_key` | Cloud provider API keys (plain text) |
| `hotkey` | Global capture/stop hotkey (default `` "`" ``) |
| `capture_mode` | `"Full screen"` or `"Custom region"` |
| `region` | Saved `[left, top, width, height]` or dict for custom region capture |
| `ollama_model` | Optional pinned Ollama model name (e.g. `"llava:latest"`) |
| `ui_settings_open`, `ui_log_open` | Persisted collapse state for Settings and Log panels |

---

## Usage

1. **Choose a capture area:**
   - Leave **Full screen** selected to auto-crop the bright quiz area on your primary monitor, or
   - Switch to **Custom region**, click **Select**, and drag a rectangle over your quiz window (`Esc` or right-click cancels).
2. **Select a mode & model:** Keep **Auto (race all)** and **Accurate (vote)** for general use, or pick a specific model/mode.
3. **Trigger a solve:** Click **Solve now** or press your global hotkey (default `` ` ``).
   - **Auto loop:** Toggle **Auto loop** and set a delay (`0.5s`–`30s`) to continuously re-capture and solve at intervals.
4. **Copy the answer:** Click the displayed answer text to copy it straight to your clipboard.
5. **Grade & inspect:** Click **✓ Correct** or **✗ Wrong** below the answer to record accuracy feedback.

---

## Dynamic Weights & Model Stats

Click **Model stats** in the UI to open the live performance summary generated from `quiz_history.jsonl`:

- **Total solved & graded questions**, plus average and maximum solve times.
- **Per-model breakdown:** Number of runs, agreement rate with the final consensus, average latency, and non-option ("odd") responses.
- **Real accuracy & auto-tuned weights:** Once a model accumulates **8 or more** graded questions (`✓`/`✗`), Auto Solve computes a smoothed accuracy multiplier:
  $$\text{multiplier} = \text{clamp}\left(0.4 + 1.2 \times \frac{\text{good} + 1}{\text{total} + 2},\; 0.5,\; 1.6\right)$$
  This scales the model's base voting weight automatically in future runs.

---

## Local Files & Privacy

Both runtime files are listed in `.gitignore` so they are never committed to Git:

- `quiz_config.json` — Stores your API keys (in **plain text**), hotkey, capture region, and UI state. **Never share or commit this file.**
- `quiz_history.jsonl` — Append-only JSON Lines log of solved questions, model answers, latencies, and your `✓`/`✗` grades.

**Privacy notes:**
- Screen captures and transcribed text are sent to whichever cloud AI providers you have configured with an API key.
- Close sensitive windows before using **Full screen** capture, use **Custom region** to isolate only the quiz area, or remove all cloud keys and use **Ollama** alone for 100% offline inference.

---

## Limitations & Troubleshooting

- **Primary monitor only:** Screen capture targets `monitors[1]` (your primary Windows display). Move your quiz window to the primary monitor if using **Full screen** mode.
- **Global hotkey ignored in elevated apps:** On Windows, if the target application runs as Administrator, run your terminal / `py autoquiz.py` as Administrator as well so `keyboard` can intercept the hotkey.
- **Text-only models not running:** Verify that **Tesseract-OCR** is installed in one of the supported paths (or set `TESSERACT_CMD`) and `pytesseract` is installed.
- **Audio cues:** Sound effects use Windows `winsound` and are silently disabled on non-Windows platforms.
- **Rate limits & model availability:** Free-tier cloud APIs enforce rate limits (`429`) and providers occasionally deprecate or rename model IDs. Check the in-app log panel for `[paused]` cooldown messages or `[error]` details.
