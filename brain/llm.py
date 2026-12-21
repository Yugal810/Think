"""Unified free-tier vision + tool-calling LLM adapter.

Supports:
  - gemini     (primary, via google-genai free tier)
  - groq       (backup, via groq free tier, e.g. qwen/qwen3.8-27b)
  - openrouter (backup, via openai SDK pointing at openrouter.ai)

Automatically retries 429 rate-limit errors with exponential backoff and
falls back to any other provider whose API key is configured in .env.
"""

from __future__ import annotations

import base64
import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import config
from actions.stop import check_stop, stop_event

# Universal tool specification (provider-neutral JSON schema)
TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "click_element",
        "description": (
            "Click the exact center of a numbered UI element shown in the element list "
            "and boxed on the screenshot. ALWAYS prefer this over click(x, y) when an element ID matches."
        ),
        "parameters": {
            "type": "object",
            "properties": {"id": {"type": "integer", "description": "Element number from the list."}},
            "required": ["id"],
        },
    },
    {
        "name": "click",
        "description": "Left-click at normalized screenshot coordinates (x, y) where BOTH x and y are in [0, 1000] (0=left/top, 1000=right/bottom).",
        "parameters": {
            "type": "object",
            "properties": {
                "x": {"type": "integer", "description": "Normalized horizontal position from 0 (left) to 1000 (right)."},
                "y": {"type": "integer", "description": "Normalized vertical position from 0 (top) to 1000 (bottom)."},
            },
            "required": ["x", "y"],
        },
    },
    {
        "name": "double_click",
        "description": "Double-click at normalized coordinates (x, y) in [0, 1000].",
        "parameters": {
            "type": "object",
            "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
            "required": ["x", "y"],
        },
    },
    {
        "name": "right_click",
        "description": "Right-click at normalized coordinates (x, y) in [0, 1000].",
        "parameters": {
            "type": "object",
            "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
            "required": ["x", "y"],
        },
    },
    {
        "name": "drag",
        "description": "Click and drag from normalized (x1, y1) to (x2, y2), all in [0, 1000].",
        "parameters": {
            "type": "object",
            "properties": {
                "x1": {"type": "integer"},
                "y1": {"type": "integer"},
                "x2": {"type": "integer"},
                "y2": {"type": "integer"},
            },
            "required": ["x1", "y1", "x2", "y2"],
        },
    },
    {
        "name": "scroll",
        "description": "Scroll vertically. Negative scrolls down (e.g. -500), positive scrolls up (e.g. 500).",
        "parameters": {
            "type": "object",
            "properties": {"amount": {"type": "integer"}},
            "required": ["amount"],
        },
    },
    {
        "name": "type_text",
        "description": "Type text into the currently focused field (supports English and Hindi).",
        "parameters": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "press_enter": {"type": "boolean", "description": "Press Enter right after typing."},
            },
            "required": ["text"],
        },
    },
    {
        "name": "press_key",
        "description": "Press a single keyboard key such as enter, tab, esc, backspace, up, down, space, win.",
        "parameters": {
            "type": "object",
            "properties": {"key": {"type": "string"}},
            "required": ["key"],
        },
    },
    {
        "name": "hotkey",
        "description": "Press a keyboard shortcut combination, e.g. ['ctrl', 'l'] or ['alt', 'left'].",
        "parameters": {
            "type": "object",
            "properties": {"keys": {"type": "array", "items": {"type": "string"}}},
            "required": ["keys"],
        },
    },
    {
        "name": "open_app",
        "description": "Universally launch any installed Windows app by name (e.g. 'Chrome', 'Calculator', 'VLC').",
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
    },
    {
        "name": "open_url",
        "description": "Open an http/https URL or Windows ms-settings: URI directly (prefers Chrome for web URLs).",
        "parameters": {
            "type": "object",
            "properties": {"url": {"type": "string"}},
            "required": ["url"],
        },
    },
    {
        "name": "wait",
        "description": "Wait briefly for a page or app to finish loading (1 to 5 seconds).",
        "parameters": {
            "type": "object",
            "properties": {"seconds": {"type": "number"}},
            "required": ["seconds"],
        },
    },
    {
        "name": "ask_user",
        "description": "Pause and ask the user for clarification or confirmation before risky actions (send/delete/buy/submit/close).",
        "parameters": {
            "type": "object",
            "properties": {"question": {"type": "string"}},
            "required": ["question"],
        },
    },
    {
        "name": "done",
        "description": "Call this ONLY after checking the screenshot and confirming the user's request is complete.",
        "parameters": {
            "type": "object",
            "properties": {"summary": {"type": "string"}},
            "required": ["summary"],
        },
    },
]


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any] = field(default_factory=dict)
    id: str = ""


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    input_tokens: int
    output_tokens: int
    model: str
    provider: str
    latency_s: float
    raw_parts: list[Any] = field(default_factory=list)


@dataclass
class AgentTurn:
    """Provider-neutral conversation turn stored by the agent loop."""

    role: str                       # "user" | "assistant" | "tool"
    text: str = ""
    image_jpeg: bytes | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[tuple[ToolCall, str]] = field(default_factory=list)
    raw_parts: list[Any] = field(default_factory=list)


def prune_history_images(turns: list[AgentTurn], max_images: int = config.MAX_HISTORY_SCREENSHOTS) -> list[AgentTurn]:
    """Keep only the newest `max_images` screenshots AND their element lists to protect free-tier TPM."""
    kept = 0
    out: list[AgentTurn] = [
        AgentTurn(
            role=t.role,
            text=t.text,
            image_jpeg=None,
            tool_calls=list(t.tool_calls),
            tool_results=list(t.tool_results),
            raw_parts=list(t.raw_parts),
        )
        for t in turns
    ]
    for idx in range(len(turns) - 1, -1, -1):
        if turns[idx].image_jpeg is not None:
            if kept < max_images:
                out[idx].image_jpeg = turns[idx].image_jpeg
                kept += 1
            elif turns[idx].role == "tool":
                out[idx].text = "(Previous screenshot and UI element list omitted to save tokens.)"
    return out


def _available_providers(preferred: str | None = None) -> list[str]:
    order = [preferred or config.LLM_PROVIDER, "gemini", "groq", "openrouter"]
    seen: list[str] = []
    for p in order:
        p = p.lower().strip()
        if p in seen:
            continue
        if p == "gemini" and config.GEMINI_API_KEY:
            seen.append(p)
        elif p == "groq" and config.GROQ_API_KEY:
            seen.append(p)
        elif p == "openrouter" and config.OPENROUTER_API_KEY:
            seen.append(p)
    return seen


def _is_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "429" in msg or "rate limit" in msg or "resource_exhausted" in msg or "quota" in msg


# Reuse API clients across calls to avoid per-step TLS / connection setup latency
_client_cache: dict[str, Any] = {}
_client_lock = threading.Lock()


def _get_gemini_client():
    with _client_lock:
        client = _client_cache.get("gemini")
        if client is None:
            from google import genai

            client = genai.Client(api_key=config.GEMINI_API_KEY, http_options={"timeout": 30000})
            _client_cache["gemini"] = client
        return client


def _get_openai_compat_client(provider: str):
    with _client_lock:
        client = _client_cache.get(provider)
        if client is not None:
            return client
        if provider == "groq":
            from groq import Groq

            client = Groq(api_key=config.GROQ_API_KEY, timeout=30, max_retries=0)
        elif provider == "openrouter":
            from openai import OpenAI

            client = OpenAI(api_key=config.OPENROUTER_API_KEY, timeout=30, max_retries=0, base_url="https://openrouter.ai/api/v1")
        else:
            raise ValueError(f"Unsupported OpenAI-compatible provider: {provider}")
        _client_cache[provider] = client
        return client


def prewarm_clients() -> None:
    """Pre-initialize configured API clients on startup so the first voice command is snappy."""
    for p in _available_providers():
        try:
            if p == "gemini":
                _get_gemini_client()
            else:
                _get_openai_compat_client(p)
        except Exception:
            pass


def _fast_gemini_config(types, system: str, tools: list[Any] | None = None):
    """Build a fast GenerateContentConfig with thinking_budget=0 when supported."""
    kwargs: dict[str, Any] = {
        "system_instruction": system,
        "temperature": 0.0,
    }
    if tools is not None:
        kwargs["tools"] = tools
    if hasattr(types, "ThinkingConfig"):
        kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
    return types.GenerateContentConfig(**kwargs)


def _call_gemini(system: str, turns: list[AgentTurn], model: str) -> LLMResponse:
    from google.genai import types

    client = _get_gemini_client()
    declarations = [
        types.FunctionDeclaration(
            name=spec["name"],
            description=spec["description"],
            parameters_json_schema=spec["parameters"],
        )
        for spec in TOOL_SPECS
    ]

    contents: list[types.Content] = []
    for turn in turns:
        if turn.role == "user":
            parts = []
            if turn.text:
                parts.append(types.Part.from_text(text=turn.text))
            if turn.image_jpeg is not None:
                parts.append(types.Part.from_bytes(data=turn.image_jpeg, mime_type="image/jpeg"))
            if parts:
                contents.append(types.Content(role="user", parts=parts))
        elif turn.role == "assistant":
            if turn.raw_parts:
                # Preserve original Gemini parts verbatim so thought_signature stays intact
                contents.append(types.Content(role="model", parts=list(turn.raw_parts)))
            else:
                parts = []
                if turn.text:
                    parts.append(types.Part.from_text(text=turn.text))
                for tc in turn.tool_calls:
                    parts.append(types.Part.from_function_call(name=tc.name, args=tc.args))
                if parts:
                    contents.append(types.Content(role="model", parts=parts))
        elif turn.role == "tool":
            parts = [
                types.Part.from_function_response(name=tc.name, response={"result": res})
                for tc, res in turn.tool_results
            ]
            if turn.text:
                parts.append(types.Part.from_text(text=turn.text))
            if turn.image_jpeg is not None:
                parts.append(types.Part.from_bytes(data=turn.image_jpeg, mime_type="image/jpeg"))
            if parts:
                contents.append(types.Content(role="user", parts=parts))

    t0 = time.monotonic()
    gen_cfg = _fast_gemini_config(
        types,
        system=system,
        tools=[types.Tool(function_declarations=declarations)],
    )
    try:
        resp = client.models.generate_content(
            model=model,
            contents=contents,
            config=gen_cfg,
        )
    except Exception as exc:
        # Some models reject thinking_budget=0; retry cleanly without ThinkingConfig
        if "thinking" in str(exc).lower():
            resp = client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    tools=[types.Tool(function_declarations=declarations)],
                    temperature=0.0,
                ),
            )
        else:
            raise
    latency = time.monotonic() - t0

    tool_calls: list[ToolCall] = []
    for i, fc in enumerate(getattr(resp, "function_calls", None) or []):
        tool_calls.append(ToolCall(name=fc.name, args=dict(fc.args or {}), id=f"gem_{i}"))

    usage = getattr(resp, "usage_metadata", None)
    in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
    out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
    text_parts: list[str] = []
    raw_parts: list[Any] = []
    candidates = getattr(resp, "candidates", None) or []
    if candidates and getattr(candidates[0], "content", None):
        raw_parts = list(getattr(candidates[0].content, "parts", None) or [])
        for part in raw_parts:
            part_text = getattr(part, "text", None)
            if part_text and not getattr(part, "thought", False):
                text_parts.append(part_text)
    text = "\n".join(text_parts)

    return LLMResponse(
        text=text.strip(),
        tool_calls=tool_calls,
        input_tokens=in_tok,
        output_tokens=out_tok,
        model=model,
        provider="gemini",
        latency_s=latency,
        raw_parts=raw_parts,
    )


def _openai_tools() -> list[dict[str, Any]]:
    return [{"type": "function", "function": spec} for spec in TOOL_SPECS]


def _call_openai_compat(
    provider: str,
    model: str,
    system: str,
    turns: list[AgentTurn],
) -> LLMResponse:
    client: Any = _get_openai_compat_client(provider)

    messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
    for turn in turns:
        if turn.role == "user":
            if turn.image_jpeg is not None:
                b64 = base64.b64encode(turn.image_jpeg).decode("ascii")
                content: Any = [
                    {"type": "text", "text": turn.text or "Current screen:"},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ]
            else:
                content = turn.text
            messages.append({"role": "user", "content": content})
        elif turn.role == "assistant":
            msg: dict[str, Any] = {"role": "assistant", "content": turn.text or None}
            if turn.tool_calls:
                msg["tool_calls"] = [
                    {
                        "id": tc.id or f"call_{i}",
                        "type": "function",
                        "function": {"name": tc.name, "arguments": json.dumps(tc.args)},
                    }
                    for i, tc in enumerate(turn.tool_calls)
                ]
            messages.append(msg)
        elif turn.role == "tool":
            for i, (tc, res) in enumerate(turn.tool_results):
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id or f"call_{i}",
                        "content": res,
                    }
                )
            if turn.text or turn.image_jpeg is not None:
                user_content: list[dict[str, Any]] = []
                if turn.text:
                    user_content.append({"type": "text", "text": turn.text})
                if turn.image_jpeg is not None:
                    b64 = base64.b64encode(turn.image_jpeg).decode("ascii")
                    user_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
                messages.append({"role": "user", "content": user_content})

    t0 = time.monotonic()
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        tools=_openai_tools(),
        temperature=0.0,
    )
    latency = time.monotonic() - t0

    choice = resp.choices[0].message
    tool_calls: list[ToolCall] = []
    for tc in (choice.tool_calls or []):
        try:
            args = json.loads(tc.function.arguments or "{}")
        except json.JSONDecodeError:
            args = {}
        tool_calls.append(ToolCall(name=tc.function.name, args=args, id=tc.id or ""))

    usage = getattr(resp, "usage", None)
    return LLMResponse(
        text=(choice.content or "").strip(),
        tool_calls=tool_calls,
        input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
        output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
        model=getattr(resp, "model", None) or model,
        provider=provider,
        latency_s=latency,
    )


def _model_for_provider(provider: str, override: str | None = None) -> str:
    if override:
        return override
    if provider == "gemini":
        return config.GEMINI_MODEL
    if provider == "groq":
        return config.GROQ_VISION_MODEL
    if provider == "openrouter":
        return config.OPENROUTER_MODEL
    raise ValueError(f"Unknown provider: {provider}")


def ask_agent(
    system: str,
    turns: list[AgentTurn],
    provider: str | None = None,
    model: str | None = None,
    max_retries: int = 2,
) -> LLMResponse:
    """Call the configured free LLM with screenshot pruning, 429 retry, and provider fallback."""
    providers = _available_providers(provider)
    if not providers:
        raise RuntimeError(
            "No LLM API key configured. Add GEMINI_API_KEY (or GROQ_API_KEY / OPENROUTER_API_KEY) to .env."
        )

    pruned = prune_history_images(turns, max_images=config.MAX_HISTORY_SCREENSHOTS)
    last_error: Exception | None = None

    for p in providers:
        m = _model_for_provider(p, model if p == (provider or config.LLM_PROVIDER) else None)
        for attempt in range(max_retries + 1):
            check_stop()
            try:
                if p == "gemini":
                    return _call_gemini(system, pruned, m)
                return _call_openai_compat(p, m, system, pruned)
            except Exception as exc:
                last_error = exc
                if _is_rate_limit_error(exc) and attempt < max_retries:
                    delay = 2.0 * (attempt + 1)
                    print(f"[LLM] {p}/{m} rate-limited (429). Retrying in {delay:.0f}s...")
                    stop_event.wait(delay)
                    continue
                print(f"[LLM] {p}/{m} failed: {exc}")
                break

    raise RuntimeError(f"All free LLM providers failed. Last error: {last_error}")


def ask_text(
    system: str,
    prompt: str,
    provider: str | None = None,
    model: str | None = None,
    max_retries: int = 1,
) -> tuple[str, str, str]:
    """Lightweight text-only free LLM call (no tools, no images) for intent parsing.

    Returns (reply_text, provider, model).
    """
    providers = _available_providers(provider)
    if not providers:
        raise RuntimeError("No LLM API key configured in .env.")

    last_error: Exception | None = None
    for p in providers:
        m = _model_for_provider(p, model if p == (provider or config.LLM_PROVIDER) else None)
        for attempt in range(max_retries + 1):
            check_stop()
            try:
                if p == "gemini":
                    from google.genai import types

                    client = _get_gemini_client()
                    resp = client.models.generate_content(
                        model=m,
                        contents=prompt,
                        config=_fast_gemini_config(types, system=system),
                    )
                    return (resp.text or "").strip(), "gemini", m

                client_oai: Any = _get_openai_compat_client(p)
                resp = client_oai.chat.completions.create(
                    model=m,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.0,
                )
                return (resp.choices[0].message.content or "").strip(), p, m
            except Exception as exc:
                last_error = exc
                if _is_rate_limit_error(exc) and attempt < max_retries:
                    stop_event.wait(1.5 * (attempt + 1))
                    continue
                break

    raise RuntimeError(f"All free LLM providers failed for ask_text: {last_error}")
