# ⚡ Auto Solve

A lightweight, always-on-top desktop quiz helper for self-study. Press a single global hotkey to capture your screen (or a selected region), query multiple free cloud AI providers and local Ollama models in parallel, and display the consensus answer—preserving math symbols, formulas, and LaTeX formatting.

> **Disclaimer:** For practice and self-study only. Do not use this tool on exams, assessments, or graded coursework where AI assistance is prohibited.

---

## ✨ Key Features

- **One-Key Capture & Stealth Grab:** Press a customizable global hotkey (default `` ` ``) to automatically hide the app window, capture the question, and restore the UI without blocking the screen.
- **Flexible Capture Areas:**
  - **Full screen:** Automatically detects and crops the active bright quiz area on your primary monitor.
  - **Custom region:** Drag-to-select a fixed region on screen (`Esc` or right-click to cancel). Your selection is saved across sessions.
- **Multi-Provider AI Ensemble:** Races and votes across **Groq**, **Google Gemini**, **OpenRouter**, **Cohere**, and **Ollama (Local AI)**.
- **Universal Subject Support:** Handles multiple-choice questions, data tables, short-answer/fill-in-the-blank prompts, code/SQL snippets, and math/science problems while keeping Unicode symbols (`σ, Π, ⋈, ∫, Σ, √, ≤, ≠...`) and LaTeX (`\frac`, `\sqrt`, etc.) intact in the question's original language.
- **Three Solving Modes:**
  - **Fastest (less accurate):** Returns the very first valid response.
  - **Accurate (vote)** *(default)*: Weighted voting with smart early stopping (stops once 3 independent models agree or the mathematical lead cannot be overtaken).
  - **Max accuracy (slow):** Waits for all available models (up to 35s) without early stopping, plus automatic tie-breaker verification on close votes.
- **Self-Learning Weights & Stats:** Mark answers **✓ Correct** or **✗ Wrong** to log real accuracy to `quiz_history.jsonl`. After 8+ graded questions per model, voting weights automatically adjust (`0.5×` to `1.6×`) based on real performance.
- **Built-in Reliability:**
  - **10-minute MD5 screen cache:** Instant results if the same screen is captured again (automatically invalidated if marked wrong or in Max Accuracy mode).
  - **Smart rate-limit handling:** Detects HTTP `429`, `404`, and `5xx` errors, parses cooldown durations, and temporarily skips affected models.
  - **Quality-of-life:** Click the displayed answer to copy it to your clipboard, toggle **Auto loop** with a custom delay (`0.5s`–`30s`), and enjoy subtle non-blocking audio cues (Windows).

---

## 🧠 Supported Models & Providers

| Provider | Models | Type | Role / Notes |
| :--- | :--- | :--- | :--- |
| **Google Gemini** | `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite` | Vision | Primary vision solvers & screen transcribers |
| **Groq** | `qwen/qwen3.8-27b` | Vision | Primary vision solver |
| **Groq** | `openai/gpt-oss-120b`, `openai/gpt-oss-20b` | Text | High-weight text solvers; `120b` also acts as tie-breaker verifier |
| **Cohere** | `command-r-plus-08-2024`, `command-r-08-2024` | Text | Secondary text solvers (lower voting weight) |
| **OpenRouter** | `openrouter/free`, `google/gemma-3-27b-it:free` | Vision | Automatic backup when fewer than 2 main models are available |
| **Ollama (Local)** | Auto-detected (e.g., `llava`, `gemma3`, `qwen2.5vl`, `qwen3-vl`, `llama4`, `moondream`) | Vision / Text | Runs offline on `127.0.0.1:11434`; preloaded into RAM (`keep_alive: 30m`) |

> **Note on Text-Only Models:** Text-only models (`gpt-oss-*`, Cohere) rely on vision transcription with a Tesseract-OCR fallback and are only enabled when **Tesseract-OCR** is installed and detected.

---

## 📦 Installation (Windows)

### 1. Clone the repository & install Python dependencies
Requires Python 3.x.

```bash
git clone [https://github.com/quwngdwat/auto-quiz.git](https://github.com/quwngdwat/auto-quiz.git)
cd auto-quiz
py -m pip install -r requirements.txt
```

This installs `mss`, `requests`, `keyboard`, `pillow`, and `pytesseract`.

### 2. Install Tesseract-OCR *(Optional, recommended)*
Installing [Tesseract-OCR](https://github.com/tesseract-ocr/tesseract) enables OCR fallback and unlocks text-only models (such as `gpt-oss-120b` and Cohere).

Auto Solve automatically searches for `tesseract.exe` in:
- `TESSERACT_CMD` environment variable
- System `PATH`
- `C:\Program Files\Tesseract-OCR\tesseract.exe`
- `C:\Program Files (x86)\Tesseract-OCR\tesseract.exe`
- `%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe`

### 3. Run the application
```bash
py autoquiz.py
```

---

## 🔑 Configuration

### Cloud API Keys
You can enter API keys directly in the app under **Settings → API KEYS → Save keys**, or set them as system environment variables:

| Provider | Environment Variable | Where to get a key |
| :--- | :--- | :--- |
| **Groq** | `GROQ_API_KEY` | [console.groq.com/keys](https://console.groq.com/keys) |
| **Gemini** | `GEMINI_API_KEY` | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) |
| **OpenRouter** | `OPENROUTER_API_KEY` | [openrouter.ai/keys](https://openrouter.ai/keys) |
| **Cohere** | `COHERE_API_KEY` | [dashboard.cohere.com/api-keys](https://dashboard.cohere.com/api-keys) |

### Local AI with Ollama *(Optional)*
1. Download and install [Ollama](https://ollama.com).
2. Pull a vision-capable model (for example):
   ```bash
   ollama pull llava
   ```
3. Keep the Ollama app running. Auto Solve will automatically detect installed models (preferring vision models) and load them into memory. To pin a specific model, set `"ollama_model": "<model-name>"` in `quiz_config.json`.

---

## 🎮 Usage

1. **Choose a capture area:** Use **Full screen** or switch to **Custom region** and click **Select** to drag a box around the quiz area.
2. **Pick a mode:** Choose between `Fastest`, `Accurate (vote)`, or `Max accuracy (slow)`.
3. **Trigger a solve:** Click **⚡ Solve now** or press the global hotkey (default: `` ` ``). Press it again to stop early.
   - Supported preset hotkeys: `` ` ``, `F1`, `F2`, `F4`, `F8`, `F9`, `F10`, `Alt+Q`, `Alt+S`, `Ctrl+Space`, `Caps Lock`, `Insert` (or type a custom combination in **Settings → Hotkey**).
4. **Copy or grade the answer:**
   - Click the answer text to copy it to your clipboard.
   - Click **✓ Correct** or **✗ Wrong** to record feedback and improve future voting weights.
5. **View performance:** Click **☰ Model stats** to inspect total solved questions, average/max latency, model agreement rates, real accuracy, and active dynamic weight multipliers.

---

## ⚙️ How It Works

1. **Capture:** Hides the app window briefly (`alpha = 0`), grabs the primary monitor or selected region, and checks the 10-minute MD5 image cache.
2. **Parallel Inference:** Sends the image to vision models while simultaneously transcribing the question, tables, and numbered options (`1)`, `2)`, `3)`, `4)`).
3. **Text Solvers:** Feeds the transcript (or Tesseract-OCR fallback) to text-only models.
4. **Option Alignment & Weighted Voting:** Matches each model's chosen text against the transcribed options to fix misnumbered choices, tallies weighted votes, and runs a `gpt-oss-120b` tie-breaker if the top two options are within `1.2` points.

---

## 📁 Local Files

The following files are created automatically at runtime and are excluded from Git via `.gitignore`:

- `quiz_config.json` — Stores your API keys (in **plain text**), hotkey, capture region, and UI preferences. **Never share or commit this file.**
- `quiz_history.jsonl` — Append-only JSON Lines log of solved questions, model responses, latencies, and your `✓`/`✗` grading.

---

## 🔒 Privacy & Security

- Screenshots and extracted text are transmitted to whichever cloud AI providers you configure.
- Close sensitive windows before using **Full screen** mode, use **Custom region**, or run **Ollama** locally without cloud API keys for complete offline privacy.

---

## ⚠️ Limitations & Troubleshooting

- **Primary monitor only:** Screen capture targets `monitors[1]` (the primary display).
- **Global hotkey not triggering:** On Windows, if the target app is running as Administrator, run your terminal/`autoquiz.py` as Administrator as well so `keyboard` can intercept the hotkey.
- **Audio cues:** Sound effects rely on Windows `winsound` and are silently skipped on other operating systems.
- **AI accuracy & rate limits:** Models can still make mistakes, especially on complex visuals. Free API tiers enforce rate limits, and third-party model IDs may change over time.
