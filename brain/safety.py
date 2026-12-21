"""In-code safety enforcement (never rely solely on the LLM prompt).

Checks tool calls BEFORE they execute so send/delete/buy/submit/close actions
always require explicit user confirmation from the UI bar or terminal.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping

from screen.capture import UIElement


@dataclass(frozen=True)
class RiskDecision:
    is_risky: bool
    reason: str = ""


# Exact word-boundary keywords on clicked UI element labels (English + Hinglish)
_RISKY_LABEL_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(send|bhejo|bhej do)\b", re.IGNORECASE), "sending a message or email"),
    (re.compile(r"\b(delete|remove|trash|discard|erase permanently|hatao|mita do)\b", re.IGNORECASE), "deleting something"),
    (re.compile(r"\b(buy|purchase|checkout|pay|pay now|place order|complete order|subscribe|kharido)\b", re.IGNORECASE), "making a payment or purchase"),
    (re.compile(r"\b(submit|publish|post now|confirm order|transfer)\b", re.IGNORECASE), "submitting or publishing something"),
    (re.compile(r"\b(uninstall|format|factory reset|empty recycle bin|empty trash)\b", re.IGNORECASE), "a destructive system action"),
    (re.compile(r"^\s*close(?:\s+tab|\s+window|\s+app)?\s*$", re.IGNORECASE), "closing a tab or window"),
]

# Risky keyboard shortcuts (normalized lowercase)
_RISKY_HOTKEYS: dict[tuple[str, ...], str] = {
    ("alt", "f4"): "closing the active window (Alt+F4)",
    ("ctrl", "w"): "closing the current tab (Ctrl+W)",
    ("ctrl", "shift", "w"): "closing the browser window (Ctrl+Shift+W)",
    ("shift", "delete"): "permanently deleting without Recycle Bin (Shift+Delete)",
    ("shift", "del"): "permanently deleting without Recycle Bin (Shift+Del)",
}

# Patterns indicating the user is correcting/redirecting an active task
_CORRECTION_RE = re.compile(
    r"^\s*(?:no|nope|nah|nahi|nhi|wait|ruko|hold on|actually|instead|not that|other one|dusra|doosra|galat)\b",
    re.IGNORECASE,
)


def _normalize_keys(keys: list[Any]) -> tuple[str, ...]:
    aliases = {
        "control": "ctrl",
        "return": "enter",
        "del": "delete",
        "escape": "esc",
    }
    norm = [aliases.get(str(k).strip().lower(), str(k).strip().lower()) for k in keys]
    # Keep modifiers sorted before the final key so ("shift", "ctrl", "w") matches ("ctrl", "shift", "w")
    if len(norm) >= 2:
        mods = sorted(norm[:-1])
        return (*mods, norm[-1])
    return tuple(norm)


def assess_action_risk(
    tool_name: str,
    args: Mapping[str, Any] | None,
    elements_by_id: Mapping[int, UIElement] | None = None,
) -> RiskDecision:
    """Inspect a proposed tool call and return whether it needs user confirmation."""
    args = args or {}

    if tool_name in {"click", "double_click", "right_click", "drag"}:
        return RiskDecision(True, f"Confirm {tool_name} at screen coordinates {dict(args)}")
    if tool_name == "type_text" and (args.get("press_enter") or any(
        c in str(args.get("text", "")) for c in "\r\n\t"
    )):
        return RiskDecision(True, "Confirm typing with Enter or navigation keys")
    if tool_name == "hotkey":
        raw_keys = list(args.get("keys") or [])
        norm = _normalize_keys(raw_keys)
        if {"enter", "delete"}.intersection(norm):
            return RiskDecision(True, f"Confirm shortcut {'+'.join(norm)}")
        if norm in _RISKY_HOTKEYS:
            return RiskDecision(True, f"Confirm {_RISKY_HOTKEYS[norm]}")
        return RiskDecision(False)

    if tool_name == "press_key":
        key = str(args.get("key", "")).strip().lower()
        if key in ("enter", "return", "space"):
            return RiskDecision(True, f"Confirm pressing {key}")
        if key in ("delete", "del"):
            return RiskDecision(True, "Confirm pressing Delete")
        return RiskDecision(False)

    if tool_name == "click_element" and elements_by_id is not None:
        raw_id = args.get("id")
        try:
            el = elements_by_id.get(int(raw_id)) if raw_id is not None else None
        except (TypeError, ValueError):
            el = None
        if el is None or not el.name.strip() or el.name == "(unnamed)":
            return RiskDecision(True, "Confirm unidentified element")
        if el is not None and el.name:
            # Skip obvious harmless labels like "Cancel" or "Don't send"
            lower_name = el.name.strip().lower()
            if lower_name in ("cancel", "back", "no", "never mind"):
                return RiskDecision(False)
            for pattern, desc in _RISKY_LABEL_PATTERNS:
                if pattern.search(el.name):
                    return RiskDecision(True, f"Confirm {desc}: click {el.control_type} {el.name!r}")

    return RiskDecision(False)


def is_correction_phrase(text: str) -> bool:
    """Heuristic check for spoken corrections like 'no, the other one' or 'nahi, neeche'."""
    return bool(_CORRECTION_RE.search(text or ""))
