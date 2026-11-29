# Auto Solve

A lightweight, always-on-top desktop quiz helper for self-study. Press a global hotkey to capture your screen (or a custom region), query multiple free cloud AI providers and local Ollama models in parallel, and get the consensus answer back—preserving math symbols, formulas, and LaTeX formatting.

> **Disclaimer:** For practice and self-study only. Do not use this on exams, assessments, or graded coursework where AI assistance is prohibited.

## Features

- **One-key capture:** Press a customizable global hotkey (default `` ` ``) to hide the window, capture the question, and bring the UI back without blocking your screen.
- **Flexible capture areas:**
  - **Full screen:** Auto-detects and crops the active bright quiz area on your primary monitor.
  - **Custom region:** Drag-to-select a fixed area on screen (`Esc` or right-click to cancel). The selection is saved across sessions.
- **Multi-provider voting:** Queries and votes across **Groq**, **Google Gemini**, **OpenRouter**, **Cohere**, and **Ollama (Local AI)** in parallel.
- **Broad format support:** Works on multiple-choice questions, data tables, short-answer/fill-in-the-blank prompts, code/SQL snippets, and math/science problems. Keeps Unicode symbols (`σ, Π, ⋈, ∫, Σ, √, ≤, ≠...`) and LaTeX (`\frac`, `\sqrt`, etc.) intact in the question's original language.
- **Three solving modes:**
  - **Fastest (less accurate):** Returns the first valid response.
  - **Accurate (vote)** *(default)*: Weighted voting with early stopping (stops once 3 independent models agree or the lead can't be overtaken).
  - **Max accuracy (slow):** Waits for all available models (up to 35s) with no early stopping, plus an automatic tie-breaker on close votes.
- **Dynamic weights & stats:** Mark answers **✓ Correct** or **✗ Wrong** to log real accuracy to `quiz_history.jsonl`. Once a model hits 8+ graded questions, its voting weight adjusts automatically (`0.5×` to `1.6×`) based on actual performance.
- **Caching & rate-limit handling:**
  - **10-minute MD5 screen cache:** Returns instant results if the same screen is captured again (auto-invalidated if marked wrong or in Max Accuracy mode).
  - **Rate-limit cooldowns:** Detects HTTP `429`, `404`, and `5xx` errors, parses cooldown durations, and temporarily skips affected models.
- **Quality-of-life:** Click the displayed answer to copy it to your clipboard, toggle **Auto loop** with a custom delay (`0.5s`–`30s`), and optional non-blocking audio cues on Windows.

## Supported Models & Providers

| Provider | Models | Type | Role / Notes |
| :--- | :--- | :--- | :--- |
| **Google Gemini** | `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite` | Vision | Primary vision solvers & screen transcribers |
| **Groq** | `qwen/qwen3.8-27b` | Vision | Primary vision solver |
| **Groq** | `openai/gpt-oss-120b`, `openai/gpt-oss-20b` | Text | High-weight text solvers (`120b` also acts as tie-breaker verifier) |
| **Cohere** | `command-r-plus-08-2024`, `command-r-08-2024` | Text | Secondary text solvers (lower voting weight) |
| **OpenRouter** | `openrouter/free`, `google/gemma-3-27b-it:free` | Vision | Automatic backup when fewer than 2 main models are available |
| **Ollama (Local)** | Auto-detected (e.g. `llava`, `gemma3`, `qwen2.5vl`, `qwen3-vl`, `llama4`, `moondream`) | Vision / Text | Runs offline on `127.0.0.1:11434`, preloaded into RAM (`keep_alive: 30m`) |

> **Note on text-only models:** Text-only models (`gpt-oss-*`, Cohere) rely on vision transcription with a Tesseract-OCR fallback and are only enabled when **Tesseract-OCR** is installed and detected.

## Installation (Windows)

### 1. Clone the repo & install dependencies
Requires Python 3.x.

```bash
git clone [https://github.com/quwngdwat/auto-quiz.git](https://github.com/quwngdwat/auto-quiz.git)
cd auto-quiz
py -m pip install -r requirements.txt
```

Installs `mss`, `requests`, `keyboard`, `pillow`, and `pytesseract`.

### 2. Install Tesseract-OCR *(Optional, recommended)*
Installing [Tesseract-OCR](https://github.com/tesseract-ocr/tesseract) enables OCR fallback and unlocks text-only models (`gpt-oss-120b`, Cohere, etc.).

Auto Solve looks for `tesseract.exe` in:
- `TESSERACT_CMD` environment variable
- System `PATH`
- `C:\Program Files\Tesseract-OCR\tesseract.exe`
- `C:\Program Files (x86)\Tesseract-OCR\tesseract.exe`
- `%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe`

### 3. Run
```bash
py autoquiz.py
```

## Configuration

### Cloud API Keys
Enter your keys directly in the app under **Settings → API KEYS → Save keys**, or set them as environment variables:

| Provider | Environment Variable | Where to get a key |
| :--- | :--- | :--- |
| **Groq** | `GROQ_API_KEY` | [console.groq.com/keys](https://console.groq.com/keys) |
| **Gemini** | `GEMINI_API_KEY` | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) |
| **OpenRouter** | `OPENROUTER_API_KEY` | [openrouter.ai/keys](https://openrouter.ai/keys) |
| **Cohere** | `COHERE_API_KEY` | [dashboard.cohere.com/api-keys](https://dashboard.cohere.com/api-keys) |

### Local AI with Ollama *(Optional)*
1. Download and install [Ollama](https://ollama.com).
2. Pull a vision model, for example:
   ```bash
   ollama pull llava
   ```
3. Keep Ollama running in the background. Auto Solve detects installed models automatically (preferring vision models) and loads them into memory. To pin a specific model, set `"ollama_model": "<model-name>"` in `quiz_config.json`.

## Usage

1. **Choose a capture area:** Use **Full screen** or switch to **Custom region** and click **Select** to drag a box around the quiz area.
2. **Pick a mode:** Choose `Fastest`, `Accurate (vote)`, or `Max accuracy (slow)`.
3. **Trigger a solve:** Click **Solve now** or press the global hotkey (default: `` ` ``). Press it again to stop early.
   - Preset hotkeys: `` ` ``, `F1`, `F2`, `F4`, `F8`, `F9`, `F10`, `Alt+Q`, `Alt+S`, `Ctrl+Space`, `Caps Lock`, `Insert` (or type a custom combo in **Settings → Hotkey**).
4. **Copy or grade the answer:**
   - Click the answer text to copy it to your clipboard.
   - Click **✓ Correct** or **✗ Wrong** to log feedback and tune future voting weights.
5. **View stats:** Click **Model stats** to check total solved questions, average/max latency, agreement rates, real accuracy, and active dynamic weight multipliers.

## How It Works

1. **Capture:** Sets window opacity to `0` briefly, grabs the primary monitor or selected region, and checks the 10-minute MD5 image cache.
2. **Parallel inference:** Sends the image to vision models while transcribing the question, tables, and numbered options (`1)`, `2)`, `3)`, `4)`).
3. **Text solvers:** Passes the transcript (or Tesseract-OCR fallback) to text-only models.
4. **Option alignment & voting:** Matches each model's chosen text against the transcribed options to fix misnumbered choices, tallies weighted votes, and runs a `gpt-oss-120b` tie-breaker if the top two options are within `1.2` points.

## Local Files

Generated at runtime and ignored by Git via `.gitignore`:

- `quiz_config.json` — Stores API keys (in **plain text**), hotkey, capture region, and UI preferences. **Never share or commit this file.**
- `quiz_history.jsonl` — Append-only JSON Lines log of solved questions, model responses, latencies, and your `✓`/`✗` grades.

## Privacy & Security

- Screenshots and extracted text are sent to whichever cloud AI providers you configure.
- Close sensitive windows before using **Full screen** mode, stick to **Custom region**, or run **Ollama** locally without cloud API keys for full offline privacy.

## Limitations & Troubleshooting

- **Primary monitor only:** Screen capture targets `monitors[1]` (primary display).
- **Global hotkey not working:** On Windows, if the target app runs as Administrator, run your terminal/`autoquiz.py` as Administrator as well so `keyboard` can intercept the hotkey.
- **Audio cues:** Relies on Windows `winsound` and is silently skipped on other OSes.
- **Accuracy & rate limits:** Models can still get answers wrong, especially on dense visuals. Free API tiers enforce rate limits, and third-party model IDs may change over time.
