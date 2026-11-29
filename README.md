# ⚡ Auto Solve

A desktop quiz helper for self-study: press a hotkey, it captures your screen (or a region), asks several AI models and shows the answer they vote for.

> For practice and self-study only. Do not use it on exams or graded work where AI help is not allowed.

## Features
- Full-screen or custom-region capture
- Groq, Gemini, OpenRouter, Cohere and local Ollama models
- Three modes: fastest, accurate (vote), max accuracy
- Optional OCR, answer history and per-model stats

## Install (Windows)
```
py -m pip install -r requirements.txt
py autoquiz.py
```
OCR is optional and needs [Tesseract-OCR](https://github.com/tesseract-ocr/tesseract). Text-only models are used only when OCR is available.

## API keys
Open **Settings → API KEYS** and paste your own keys, or set `GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `COHERE_API_KEY`.

Keys are stored in plain text in `quiz_config.json`. Never share or commit that file.

## Local AI (optional)
Install [Ollama](https://ollama.com), then run `ollama pull llava`.

## Privacy
Screenshots or their text are sent to the AI providers you configure. Close anything sensitive, or use a custom region.

## Limitations
- Primary monitor only
- AI answers can be wrong
- Free tiers have rate limits, and model names may change
