"""Central configuration for VoicePilot (free-tier edition)."""

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# --- Free AI provider settings ---
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").strip().lower()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_VISION_MODEL = os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b").strip()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openrouter/free").strip()

# --- Voice settings ---
WHISPER_MODEL = "base"          # Compare "base" vs "small" for local offline STT
WHISPER_COMPUTE_TYPE = "int8"   # Best for CPU-only 8 GB RAM laptops
GROQ_STT_MODEL = os.getenv("GROQ_STT_MODEL", "whisper-large-v3-turbo").strip()
HINGLISH_PROMPT = (
    "Chrome kholo. Settings mein jao. Neeche scroll karo. "
    "YouTube pe gaana chalao. Band karo. Ruko."
)
PTT_KEY = "ctrl_r"              # Hold Right Ctrl to talk (no Fn key needed)
STOP_KEY = "esc"                # Emergency stop key

# --- Talking-back voice (edge-tts, free neural voices) ---
TTS_ENABLED = os.getenv("TTS_ENABLED", "true").strip().lower() not in ("0", "false", "no", "off")
# Examples: en-IN-NeerjaNeural (female), en-IN-PrabhatNeural (male), hi-IN-SwaraNeural (Hindi/Hinglish)
TTS_VOICE = os.getenv("TTS_VOICE", "en-IN-NeerjaNeural").strip()
TTS_RATE = os.getenv("TTS_RATE", "+8%").strip()

# --- Screen & agent limits ---
SCREENSHOT_WIDTH = 1024         # Lighter & faster uploads while keeping UI text crisp
SCREENSHOT_HEIGHT = 576
SCREENSHOT_JPEG_QUALITY = 72
MAX_STEPS = 20
MAX_HISTORY_SCREENSHOTS = 2     # Keep low to stay within free-tier TPM limits

# --- Paths ---
LOG_DIR = BASE_DIR / "logs"
DB_PATH = BASE_DIR / "voicepilot.db"

# --- Safety ---
# Optional window-title keywords to block from screenshots (empty by default).
# Add entries like "bank", "password", "bitwarden" here whenever needed.
BLOCKED_WINDOW_KEYWORDS: list[str] = []

PRIVATE_MODE = False
DEBUG_LOGS = False
ACTIVE_WINDOW_ONLY = False

SETTINGS_PATH = BASE_DIR / "settings.json"


def load_settings():
    import json
    try:
        data = json.loads(SETTINGS_PATH.read_text(encoding="utf8"))
        if not isinstance(data, dict):
            return {}
        return {k: v for k, v in data.items() if
                (k in {"window", "speech", "learning", "follow"} and type(v) is bool)
                or (k in {"voice", "rate"} and isinstance(v, str) and len(v) < 80)}
    except (OSError, ValueError):
        return {}


def save_settings(data):
    import json
    temp = SETTINGS_PATH.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2), encoding="utf8")
    temp.replace(SETTINGS_PATH)
