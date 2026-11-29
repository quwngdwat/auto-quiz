# Auto Solve

Always-on-top desktop helper for self-study. Hit a global hotkey to screenshot a question, send it to multiple cloud APIs and local Ollama models in parallel, and get a voted answer back. Keeps math symbols, formulas, and LaTeX formatting intact.

> For practice and self-study only. Do not use this on exams or graded coursework where AI tools aren't allowed.

## Features

- **Single-hotkey capture:** Press a global hotkey (default `` ` ``) to hide the window, take a screenshot, and bring the window back without getting in the way.
- **Full screen or custom region:** Full screen mode auto-crops the bright quiz area on your primary monitor. Custom region lets you drag a box (`Esc` or right-click to cancel) and remembers it between runs.
- **Multi-provider voting:** Queries Groq, Google Gemini, OpenRouter, Cohere, and local Ollama in parallel.
- **Handles most formats:** Works on multiple-choice, tables, short-answer/fill-in-the-blank, code/SQL, and math/science questions. Keeps Unicode math symbols (`σ, Π, ⋈, ∫, Σ, √, ≤, ≠...`) and LaTeX (`\frac`, `\sqrt`, etc.) in the original language.
- **Three modes:**
  - `Fastest` — returns the first valid answer.
  - `Accurate (vote)` *(default)* — weighted vote with early stopping (stops once 3 models agree or the lead can't be caught).
  - `Max accuracy (slow)` — waits for all models (up to 35s) with no early stopping, plus a tie-breaker on close votes.
- **Dynamic weights:** Mark answers `✓ Correct` or `✗ Wrong` to log results to `quiz_history.jsonl`. Once a model has 8+ graded answers, its voting weight adjusts automatically (`0.5×` to `1.6×`).
- **Caching & rate limits:** Caches screenshots by MD5 for 10 minutes (skipped in Max accuracy mode or cleared if you mark an answer wrong). Automatically detects `429`, `404`, and `5xx` errors and puts failing models on cooldown.
- **Extras:** Click the answer to copy it, turn on Auto loop (`0.5s`–`30s` delay), and optional audio cues on Windows.

## Models

| Provider | Models | Type | Notes |
| :--- | :--- | :--- | :--- |
| **Google Gemini** | `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite` | Vision | Main vision solvers & transcribers |
| **Groq** | `qwen/qwen3.8-27b` | Vision | Main vision solver |
| **Groq** | `openai/gpt-oss-120b`, `openai/gpt-oss-20b` | Text | High-weight text solvers (`120b` also handles tie-breakers) |
| **Cohere** | `command-r-plus-08-2024`, `command-r-08-2024` | Text | Secondary text solvers (lower weight) |
| **OpenRouter** | `openrouter/free`, `google/gemma-3-27b-it:free` | Vision | Fallback when fewer than 2 main models are available |
| **Ollama (Local)** | Auto-detected (`llava`, `gemma3`, `qwen2.5vl`, `qwen3-vl`, `llama4`, `moondream`, etc.) | Vision / Text | Runs locally on `127.0.0.1:11434`, preloaded with `keep_alive: 30m` |

Text-only models (`gpt-oss-*`, Cohere) use the vision transcript with a Tesseract-OCR fallback, so they are only enabled if Tesseract-OCR is installed.

## Setup (Windows)

Requires Python 3.x.

```bash
git clone [https://github.com/quwngdwat/auto-quiz.git](https://github.com/quwngdwat/auto-quiz.git)
cd auto-quiz
py -m pip install -r requirements.txt
