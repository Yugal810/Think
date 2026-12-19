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
WHISPER_MODEL = "base"          # Compare "base" vs "small" in Phase 1
WHISPER_COMPUTE_TYPE = "int8"   # Best for CPU-only 8 GB RAM laptops
HINGLISH_PROMPT = (
    "Chrome kholo. Settings mein jao. Neeche scroll karo. "
    "YouTube pe gaana chalao. Band karo. Ruko."
)
PTT_KEY = "ctrl_r"              # Hold Right Ctrl to talk (no Fn key needed)
STOP_KEY = "esc"                # Emergency stop key

# --- Screen & agent limits ---
SCREENSHOT_WIDTH = 1366
SCREENSHOT_HEIGHT = 768
MAX_STEPS = 20
MAX_HISTORY_SCREENSHOTS = 2     # Keep low to stay within free-tier TPM limits

# --- Paths ---
LOG_DIR = BASE_DIR / "logs"
DB_PATH = BASE_DIR / "voicepilot.db"

# --- Safety ---
# Optional window-title keywords to block from screenshots (empty by default).
# Add entries like "bank", "password", "bitwarden" here whenever needed.
BLOCKED_WINDOW_KEYWORDS: list[str] = []
