"""Hinglish/English intent normalizer, local multilingual embeddings, and task generalizer."""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field
from typing import Any

from brain.llm import ask_text
from memory.store import TaskStore

EMBED_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

_embedder = None
_embed_lock = threading.Lock()

_NORMALIZE_SYSTEM = (
    "Convert the user's English or Hinglish computer command into a short normalized JSON object "
    "with EXACTLY two keys: \"intent\" (short generic English verb phrase WITHOUT specific search queries/names/numbers) "
    "and \"params\" (object mapping simple placeholder names like \"query\", \"name\", \"url\", \"value\" to the literal value). "
    "Return JSON ONLY, no markdown fences, no extra text.\n"
    "Examples:\n"
    "Input: \"Chrome kholo aur YouTube pe lofi music chalao\"\n"
    "Output: {\"intent\": \"play something on youtube\", \"params\": {\"query\": \"lofi music\"}}\n"
    "Input: \"Open Calculator and compute 25 times 8\"\n"
    "Output: {\"intent\": \"calculate expression in calculator\", \"params\": {\"expression\": \"25 times 8\"}}\n"
    "Input: \"YouTube pe Arijit Singh chalao\"\n"
    "Output: {\"intent\": \"play something on youtube\", \"params\": {\"query\": \"Arijit Singh\"}}"
)

# Actions that depend on raw pixel coordinates or transient waits and should not be replayed verbatim
_UNSAVEABLE_TOOLS = {"click", "double_click", "right_click", "drag", "done", "ask_user"}


@dataclass(frozen=True)
class NormalizedIntent:
    intent: str
    params: dict[str, str] = field(default_factory=dict)
    used_ai: bool = False
    cached: bool = False


def embed_text(text: str) -> list[float]:
    """Compute a multilingual semantic embedding locally with fastembed (no PyTorch)."""
    global _embedder
    with _embed_lock:
        if _embedder is None:
            from fastembed import TextEmbedding

            print(f"[EMBED] Loading {EMBED_MODEL_NAME} (first use)...")
            _embedder = TextEmbedding(model_name=EMBED_MODEL_NAME)
        vec = next(iter(_embedder.embed([text.strip()])))
    return [float(x) for x in vec]


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else None
            except json.JSONDecodeError:
                return None
    return None


def normalize_request(
    text: str,
    store: TaskStore,
    provider: str | None = None,
    use_ai: bool = True,
) -> NormalizedIntent:
    """Turn English/Hinglish text into a generic English intent + extracted params.

    Uses the SQLite phrase cache first (0 AI calls on repeated phrasings).
    """
    cached = store.get_cached_phrase(text)
    if cached is not None:
        return NormalizedIntent(
            intent=cached.intent,
            params=cached.params,
            used_ai=False,
            cached=True,
        )

    if not use_ai:
        return NormalizedIntent(intent=text.strip().lower(), params={}, used_ai=False, cached=False)

    try:
        reply, _prov, _model = ask_text(_NORMALIZE_SYSTEM, text, provider=provider)
        parsed = _extract_json_object(reply)
        if parsed and parsed.get("intent"):
            intent = str(parsed["intent"]).strip().lower()
            raw_params = parsed.get("params") or {}
            params = {str(k): str(v) for k, v in raw_params.items()} if isinstance(raw_params, dict) else {}
            store.cache_phrase(text, intent, params)
            return NormalizedIntent(intent=intent, params=params, used_ai=True, cached=False)
    except Exception as exc:
        print(f"[NORMALIZER] Falling back to raw text (LLM unavailable): {exc}")

    fallback_intent = text.strip().lower()
    return NormalizedIntent(intent=fallback_intent, params={}, used_ai=False, cached=False)


def _parameterize_value(val: str, params: dict[str, str]) -> str:
    result = val
    # Replace longest values first so shorter substrings don't clobber longer matches
    for key, literal in sorted(params.items(), key=lambda kv: len(kv[1]), reverse=True):
        if literal and len(literal) >= 2 and literal.lower() in result.lower():
            pattern = re.compile(re.escape(literal), re.IGNORECASE)
            result = pattern.sub(f"{{{key}}}", result)
    return result


def generalize_task(
    history_actions: list[dict[str, Any]],
    params: dict[str, str] | None = None,
    had_risky_step: bool = False,
) -> tuple[list[dict[str, Any]], list[str]] | None:
    """Convert a successful Tier 3 trace into target-based, parameterized replay steps.

    Returns (steps, param_names), or None if the task is unsafe or non-replayable
    (e.g., contained risky actions, raw pixel drags, or password-like fields).
    """
    if had_risky_step or not history_actions:
        return None

    params = params or {}
    steps: list[dict[str, Any]] = []
    used_params: set[str] = set()

    for action in history_actions:
        tool = action.get("tool", "")
        args = action.get("args") or {}
        result = str(action.get("result", ""))

        # Skip failed steps, terminal signals, and raw coordinate clicks/drags
        if result.startswith(("Error:", "Blocked")) or tool in _UNSAVEABLE_TOOLS:
            continue

        if tool == "click_element":
            target = action.get("target")
            if not target or not target.get("name"):
                return None  # Unnamed element cannot replay reliably across layout shifts
            # Never save password inputs
            if "password" in str(target.get("name", "")).lower():
                return None
            # Deduplicate consecutive identical clicks (e.g. agent clicking same label twice while loading)
            if (
                steps
                and steps[-1].get("do") == "click"
                and steps[-1].get("target", {}).get("name", "").lower() == str(target.get("name", "")).lower()
            ):
                continue
            steps.append({"do": "click", "target": dict(target)})

        elif tool == "open_app":
            name = _parameterize_value(str(args.get("name", "")), params)
            for k in params:
                if f"{{{k}}}" in name:
                    used_params.add(k)
            steps.append({"do": "open_app", "value": name})

        elif tool == "open_url":
            url = _parameterize_value(str(args.get("url", "")), params)
            for k in params:
                if f"{{{k}}}" in url:
                    used_params.add(k)
            steps.append({"do": "open_url", "value": url})

        elif tool == "type_text":
            raw_text = str(args.get("text", ""))
            # Refuse to save very long typed strings (likely private message bodies)
            if len(raw_text) > 100:
                return None
            value = _parameterize_value(raw_text, params)
            for k in params:
                if f"{{{k}}}" in value:
                    used_params.add(k)
            steps.append(
                {
                    "do": "type",
                    "value": value,
                    "press_enter": bool(args.get("press_enter", False)),
                }
            )

        elif tool == "press_key":
            steps.append({"do": "key", "value": str(args.get("key", ""))})

        elif tool == "hotkey":
            steps.append({"do": "hotkey", "keys": [str(k) for k in (args.get("keys") or [])]})

        elif tool == "scroll":
            steps.append({"do": "scroll", "amount": int(args.get("amount", -500))})

        elif tool == "wait":
            secs = min(max(float(args.get("seconds", 1.0)), 0.5), 4.0)
            steps.append({"do": "wait", "seconds": secs})

    if not steps:
        return None
    return steps, sorted(used_params)
