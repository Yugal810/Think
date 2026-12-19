# Think

Control a Windows 11 laptop by **voice (English / Hinglish)** — built to run for **\$0** on an ordinary CPU laptop (no GPU required).

## Features

- **Push-to-talk voice input (`Right Ctrl`)** — local `faster-whisper` speech recognition (audio stays on your laptop).
- **3-tier routing (cheapest path that works):**
  - **Tier 1:** Instant emergency stop (`stop` / `ruko`) and dynamic Windows app launch (`Get-StartApps`, `PATH`, or domains — zero hardcoded app or phrase tables).
  - **Tier 2:** Learned task memory (SQLite + `fastembed` multilingual embeddings) that replays successful tasks by UI element name/OCR and self-repairs broken steps with AI.
  - **Tier 3:** Universal free-tier AI screen agent (**Gemini** primary, **Groq** / **OpenRouter** fallback) using `uiautomation` Set-of-Marks boxes, `rapidocr` fallback, normalized `[0, 1000]` coordinates, and native Win32 `SendInput` drags.
- **In-code safety layer** — floating always-on-top `PySide6` status bar (hidden from screenshots via `WDA_EXCLUDEFROMCAPTURE` and non-focus-stealing) with **Approve / Cancel** confirmation before risky clicks/shortcuts (`Send`, `Delete`, `Buy`, `Submit`, `Close`, `Alt+F4`, `Ctrl+W`, `Shift+Delete`), `Esc` emergency stop, and screen-corner fail-safe.
- **Live voice corrections** — speak while a task is running to steer it without restarting.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Add a free API key from [Google AI Studio](https://aistudio.google.com) to `GEMINI_API_KEY=` in `.env` *(optional free backups: `GROQ_API_KEY`, `OPENROUTER_API_KEY`)*.

## Usage

```powershell
python main.py                         # Launch floating bar + push-to-talk
python main.py --whisper-model small   # Better accuracy on names & Hinglish
python main.py --list-tasks            # List saved Tier 2 tasks
python main.py --no-gui                # Terminal-only mode
```

Run tests:

```powershell
pytest
```

## Privacy note

- Microphone audio, saved SQLite tasks, and Whisper/embedding models all stay **local**.
- When Tier 3 runs (or Tier 2 normalizes a brand-new phrase), screenshots and UI element labels are sent to your configured cloud API (e.g., Gemini free tier). Add sensitive window-title keywords to `BLOCKED_WINDOW_KEYWORDS` in `config.py` anytime to prevent them from being captured.

## Project structure

```text
main.py                desktop app entry point (bar + voice + 3-tier router)
config.py              settings, keys, limits, optional blocked-window keywords
actions/               stop signal + single Win32/PyAutoGUI executor
brain/                 LLM adapter, agent loop, router, normalizer, minimal Tier 1, safety
screen/                DPI-aware capture, UIAutomation elements, RapidOCR fallback
memory/                SQLite task store + self-healing replay engine
voice/                 push-to-talk recorder + local faster-whisper STT
ui/                    always-on-top PySide6 status bar
tests/                 unit tests
```
