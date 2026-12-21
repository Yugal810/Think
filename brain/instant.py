"""Minimal zero-hardcoding Tier 1 fast path.

No hardcoded phrase tables or app/settings lists:
  1. Emergency stop phrases ('stop' / 'ruko' / 'bas') — immediate safety stop
  2. Live installed-app launch — ONLY when the target exists in Windows'
     dynamic Get-StartApps index, on system PATH, or as a domain (e.g. 'leetcode.com')

Everything else (scrolling, tabs, settings pages, clicking buttons, multi-step
goals, Chrome profiles, etc.) goes straight to Tier 2 (learned SQLite memory)
or Tier 3 (universal AI screen agent) — so nothing is hardcoded.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable

from rapidfuzz import fuzz

from actions import executor
from actions.stop import request_stop

_MULTI_STEP_MARKERS = {
    "and", "aur", "then", "phir", "fir", "after", "with",
    "search", "find", "play", "click", "type", "likho",
    "go", "jao", "ke", "pe", "par", "mein", "me", "for",
    "chalao", "karke", "batao", "show", "dikhao", "send", "bhejo",
}

_STOP_PHRASES = [
    "stop",
    "ruko",
    "ruk jao",
    "bas",
    "bas karo",
    "cancel",
    "abort",
    "stop now",
]


@dataclass(frozen=True)
class InstantMatch:
    name: str
    args: dict[str, Any]
    needs_confirm: bool = False
    description: str = ""


def _clean(text: str) -> str:
    cleaned = text.strip().lower()
    cleaned = re.sub(r"[.,!?;:\"'`]+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _is_single_target(phrase: str) -> bool:
    tokens = phrase.split()
    if not tokens or len(tokens) > 3:
        return False
    return not any(tok in _MULTI_STEP_MARKERS for tok in tokens)


def is_stop_command(text: str) -> bool:
    """True when the user says an emergency stop phrase like 'ruko' or 'stop'."""
    cleaned = _clean(text)
    if not cleaned:
        return False
    return cleaned in _STOP_PHRASES or max((fuzz.ratio(cleaned, p) for p in _STOP_PHRASES), default=0) >= 92


def match_instant(text: str) -> InstantMatch | None:
    """Match ONLY emergency stop or a verified locally installed app/domain."""
    cleaned = _clean(text)
    if not cleaned:
        return None

    # 1. Emergency stop (instant safety invariant — never wait on AI)
    if is_stop_command(cleaned):
        return InstantMatch(name="stop", args={}, description="Emergency stop")

    cleaned = re.sub(r"\s+", " ", text.strip().lower().rstrip(".,!?"))
    # 2. Launch a real installed app, PATH executable, or spoken domain dynamically
    m_open_en = re.match(r"^(?:open|launch|start)\s+(?:the\s+)?(.+)$", cleaned)
    if m_open_en:
        app = m_open_en.group(1).strip()
        if _is_single_target(app) and executor.is_known_launch_target(app):
            return InstantMatch(name="open_app", args={"name": app}, description=f"Open {app}")

    m_open_hi = re.match(r"^(.+?)\s+kholo$", cleaned)
    if m_open_hi:
        app = m_open_hi.group(1).strip()
        if _is_single_target(app) and executor.is_known_launch_target(app):
            return InstantMatch(name="open_app", args={"name": app}, description=f"Open {app}")

    return None


def execute_instant(
    match: InstantMatch,
    confirm: Callable[[str], bool] | None = None,
) -> bool:
    """Execute a matched Tier 1 action. Returns True if executed."""
    if match.name == "stop":
        request_stop("voice command")
        return True

    if match.needs_confirm:
        if confirm is None or not confirm(match.description):
            print(f"[SAFE] Cancelled (not confirmed): {match.description}")
            return False

    if match.name == "open_app":
        return executor.open_app(match.args["name"])

    raise ValueError(f"Unknown instant command: {match.name}")
