"""Self-healing Tier 2 replay engine.

For each click target, tries in order:
  1. Windows UI Automation element name + type (survives window move/resize/theme change)
  2. Offline RapidOCR text match
  3. Single-step free AI repair (updates that ONE step in SQLite so next run needs 0 AI)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

from rapidfuzz import fuzz

from actions import executor
from actions.stop import StoppedError, check_stop
from brain.llm import AgentTurn, ask_agent
from brain.safety import assess_action_risk
from memory.store import LearnedTask, TaskStore
from screen.capture import BlockedWindowError, UIElement, capture_screen, draw_element_marks, image_to_jpeg_bytes
from screen.elements import format_elements_for_prompt, get_ui_elements
from screen.ocr import get_ocr_elements

MIN_TARGET_MATCH_SCORE = 84


@dataclass
class ReplayResult:
    success: bool
    message: str
    ai_repairs: int = 0
    blocked: bool = False
    stopped: bool = False
    steps_run: int = 0


def fill_params(template: str, params: dict[str, str]) -> str:
    result = template
    for key, val in params.items():
        result = result.replace(f"{{{key}}}", str(val))
    return result


def find_matching_element(
    target: dict[str, Any],
    elements: list[UIElement],
    min_score: int = MIN_TARGET_MATCH_SCORE,
) -> UIElement | None:
    """Match a saved target descriptor {'name', 'type', 'window'} against live UI elements."""
    want_name = str(target.get("name", "")).strip().lower()
    want_type = str(target.get("type", "")).strip().lower()
    if not want_name or not elements:
        return None

    # 1. Exact name + type match
    for el in elements:
        if el.name.strip().lower() == want_name and (not want_type or el.control_type.lower() == want_type):
            return el

    # 2. Exact name match (ignore control type drift after app updates)
    for el in elements:
        if el.name.strip().lower() == want_name:
            return el

    # 3. Fuzzy match with slight bonus for matching control type
    best: tuple[float, UIElement] | None = None
    for el in elements:
        score = fuzz.ratio(want_name, el.name.strip().lower())
        if want_type and el.control_type.lower() == want_type:
            score += 4.0
        if best is None or score > best[0]:
            best = (score, el)

    if best and best[0] >= min_score:
        return best[1]
    return None


def _repair_target_with_ai(
    target: dict[str, Any],
    provider: str | None = None,
) -> UIElement | None:
    """Ask the free vision model once to locate a broken target on the current screen."""
    cap = capture_screen()
    elements = get_ui_elements(window_title=cap.window_title)
    if len(elements) < 3:
        ocr = get_ocr_elements(cap)
        if ocr:
            elements = ocr
    if not elements:
        return None

    annotated = draw_element_marks(cap, elements)
    jpeg = image_to_jpeg_bytes(annotated)
    prompt = (
        f"Find the UI element that best replaces this target from a saved task:\n"
        f"  name={target.get('name')!r}, type={target.get('type')!r}, window={target.get('window')!r}\n"
        f"Call click_element(id) with the matching ID, or ask_user() if none matches.\n\n"
        f"Active window: {cap.window_title}\n"
        f"UI elements:\n{format_elements_for_prompt(elements)}"
    )
    resp = ask_agent(
        "Locate a single matching UI element on screen. Prefer click_element(id).",
        [AgentTurn(role="user", text=prompt, image_jpeg=jpeg)],
        provider=provider,
    )
    by_id = {el.id: el for el in elements}
    for tc in resp.tool_calls:
        if tc.name == "click_element":
            try:
                return by_id.get(int(tc.args.get("id")))
            except (TypeError, ValueError):
                continue
    return None


def replay_task(
    task: LearnedTask,
    params: dict[str, str],
    store: TaskStore,
    confirm: Callable[[str], bool] | None = None,
    on_status: Callable[[str], None] | None = None,
    allow_ai_repair: bool = True,
    provider: str | None = None,
) -> ReplayResult:
    """Execute a saved Tier 2 task without calling AI unless a target breaks."""
    log = on_status or print
    repairs = 0

    for idx, step in enumerate(task.steps):
        check_stop()
        action = step.get("do", "")
        log(f"[REPLAY] Step {idx + 1}/{len(task.steps)}: {action}")

        try:
            if action == "open_app":
                app_name = fill_params(str(step.get("value", "")), params)
                executor.open_app(app_name)
                executor.wait(1.8)

            elif action == "open_url":
                url = fill_params(str(step.get("value", "")), params)
                executor.open_url(url, prefer_chrome=True)
                executor.wait(1.8)

            elif action == "type":
                text = fill_params(str(step.get("value", "")), params)
                executor.type_text(text)
                if step.get("press_enter"):
                    executor.press_key("enter")
                    executor.wait(0.8)

            elif action == "key":
                key = str(step.get("value", ""))
                risk = assess_action_risk("press_key", {"key": key})
                if risk.is_risky and (confirm is None or not confirm(risk.reason)):
                    return ReplayResult(False, f"Cancelled risky key: {risk.reason}", repairs, stopped=True, steps_run=idx)
                executor.press_key(key)

            elif action == "hotkey":
                keys = [str(k) for k in (step.get("keys") or [])]
                risk = assess_action_risk("hotkey", {"keys": keys})
                if risk.is_risky and (confirm is None or not confirm(risk.reason)):
                    return ReplayResult(False, f"Cancelled risky hotkey: {risk.reason}", repairs, stopped=True, steps_run=idx)
                executor.hotkey(*keys)

            elif action == "scroll":
                executor.scroll(int(step.get("amount", -500)))

            elif action == "wait":
                executor.wait(float(step.get("seconds", 1.0)))

            elif action == "click":
                target = dict(step.get("target") or {})
                cap = capture_screen()

                # 1. Try Windows UI Automation (0 AI)
                elements = get_ui_elements(window_title=cap.window_title)
                el = find_matching_element(target, elements)

                # 2. Try offline RapidOCR (0 AI)
                if el is None:
                    ocr_elements = get_ocr_elements(cap)
                    el = find_matching_element(target, ocr_elements)

                # 3. Single-step AI repair (updates saved step in SQLite)
                if el is None and allow_ai_repair:
                    log(f"[REPAIR] Target {target.get('name')!r} moved/renamed — asking AI to repair step {idx + 1}...")
                    el = _repair_target_with_ai(target, provider=provider)
                    if el is not None:
                        repairs += 1
                        new_target = {
                            "name": el.name,
                            "type": el.control_type,
                            "window": el.window_title or cap.window_title,
                        }
                        store.update_step_target(task.id, idx, new_target)
                        log(f"[REPAIR] Updated step {idx + 1} -> {new_target['name']!r}")

                if el is None:
                    disabled = store.record_failure(task.id)
                    note = " (task disabled after repeated failures)" if disabled else ""
                    return ReplayResult(
                        False,
                        f"Could not find target {target.get('name')!r} at step {idx + 1}{note}.",
                        ai_repairs=repairs,
                        steps_run=idx,
                    )

                risk = assess_action_risk("click_element", {"id": el.id}, elements_by_id={el.id: el})
                if risk.is_risky and (confirm is None or not confirm(risk.reason)):
                    return ReplayResult(False, f"Cancelled risky click: {risk.reason}", repairs, stopped=True, steps_run=idx)

                x, y = el.center_orig
                executor.click(x, y)
                time.sleep(0.35)

            else:
                return ReplayResult(False, f"Unknown saved step action: {action!r}", repairs, steps_run=idx)

        except BlockedWindowError as exc:
            return ReplayResult(False, str(exc), repairs, blocked=True, steps_run=idx)
        except StoppedError as exc:
            return ReplayResult(False, str(exc), repairs, stopped=True, steps_run=idx)
        except Exception as exc:
            store.record_failure(task.id)
            return ReplayResult(False, f"Replay error at step {idx + 1}: {exc}", repairs, steps_run=idx)

    store.record_success(task.id)
    return ReplayResult(
        success=True,
        message=f"Replayed '{task.intent}' ({len(task.steps)} steps, {repairs} AI repairs).",
        ai_repairs=repairs,
        steps_run=len(task.steps),
    )
