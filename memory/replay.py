"""Self-healing Tier 2 replay engine.

For each click target, tries in order:
  1. Windows UI Automation element name + type (survives window move/resize/theme change)
  2. Offline RapidOCR text match
  3. Single-step free AI repair (updates that ONE step in SQLite so next run needs 0 AI)
"""

from __future__ import annotations

import re
from screen.guard import require_identity, require_window, require_target, settle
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
    return re.sub(r"\{(\w+)\}", lambda m: params[m[1]], template)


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

    window = target.get("window")
    candidates = [el for el in elements if not window or el.window_title == window]
    ranked = sorted(((fuzz.ratio(want_name, el.name.strip().lower()) +
                      (4 if want_type and el.control_type.lower() == want_type else 0), el)
                     for el in candidates), key=lambda pair: -pair[0])
    if not ranked or ranked[0][0] < min_score:
        return None
    if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 4:
        return None
    return ranked[0][1]


def _repair_target_with_ai(
    target: dict[str, Any],
    provider: str | None = None,
) -> UIElement | None:
    """Ask the free vision model once to locate a broken target on the current screen."""
    cap = capture_screen()
    require_window(target.get("window"), cap.hwnd)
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
    require_window(target.get("window"), cap.hwnd)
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
    correction_queue=None,
    review=False,
) -> ReplayResult:
    """Execute a saved Tier 2 task without calling AI unless a target breaks."""
    log = on_status or print
    repairs = 0
    proposals = []

    required = set(task.params)
    for step in task.steps:
        required.update(re.findall(r"\{(\w+)\}", str(step.get("value", ""))))
    if not task.steps or any(not params.get(k, "").strip() for k in required):
        return ReplayResult(False, "Missing replay parameters or steps.", blocked=True)
    for step in task.steps:
        if step.get("do") not in {"type", "key", "hotkey", "scroll", "open_app", "open_url", "wait", "verify_window", "click"}:
            return ReplayResult(False, "Unsupported saved action.", blocked=True)
        target = (step.get("target") or {}) if step.get("do") == "click" else step
        if step.get("do") in {"type", "key", "hotkey", "scroll", "verify_window", "click"} and (not target.get("window") or not target.get("process")):
            return ReplayResult(False, "Relearn this task with window checks.", blocked=True)
    for idx, step in enumerate(task.steps):
        action = step.get("do", "")
        log(f"[REPLAY] Step {idx + 1}/{len(task.steps)}: {action}")

        try:
            check_stop()
            if correction_queue is not None and not correction_queue.empty():
                return ReplayResult(False, "Replay interrupted. Please repeat the updated request.", stopped=True, steps_run=idx)
            if review and action in {"open_app", "open_url"}:
                value = fill_params(step["value"], params)
                if not confirm or not confirm(f"Open {value}?"):
                    return ReplayResult(False, "Launch cancelled.", stopped=True, steps_run=idx)
            if action in {"type", "key", "hotkey", "scroll", "click"}:
                target = step["target"] if action == "click" else step
                require_identity(target)
                detail = target.get("name") or step.get("keys") or fill_params(str(step.get("value", "")), params)
                if not confirm or not confirm(f"Replay {action} in {target['window']}? {detail}"):
                    return ReplayResult(False, "Replay cancelled.", stopped=True, steps_run=idx)
            if action in {"type", "key", "hotkey", "scroll"}:
                expected = step.get("window")
                if not expected:
                    return ReplayResult(False, "Relearn this task with window checks.", blocked=True, steps_run=idx)
                require_identity(step)
            if action == "verify_window":
                require_identity(step)
            elif action == "open_app":
                app_name = fill_params(str(step.get("value", "")), params)
                if not executor.open_app(app_name):
                    raise ValueError("Application not found")
                settle(1.8)

            elif action == "open_url":
                url = fill_params(str(step.get("value", "")), params)
                executor.open_url(url, prefer_chrome=True)
                settle(1.8)

            elif action == "type":
                text = fill_params(str(step.get("value", "")), params)
                risk = assess_action_risk("type_text", {"text": text, "press_enter": step.get("press_enter")})
                if risk.is_risky and (not confirm or not confirm(risk.reason)):
                    return ReplayResult(False, "Cancelled typing.", stopped=True, steps_run=idx)
                require_identity(step)
                executor.type_text(text)
                if step.get("press_enter"):
                    require_identity(step)
                    executor.press_key("enter")
                    executor.wait(0.8)

            elif action == "key":
                key = str(step.get("value", ""))
                risk = assess_action_risk("press_key", {"key": key})
                if risk.is_risky and (confirm is None or not confirm(risk.reason)):
                    return ReplayResult(False, f"Cancelled risky key: {risk.reason}", repairs, stopped=True, steps_run=idx)
                require_identity(step)
                executor.press_key(key)

            elif action == "hotkey":
                keys = [str(k) for k in (step.get("keys") or [])]
                risk = assess_action_risk("hotkey", {"keys": keys})
                if risk.is_risky and (confirm is None or not confirm(risk.reason)):
                    return ReplayResult(False, f"Cancelled risky hotkey: {risk.reason}", repairs, stopped=True, steps_run=idx)
                require_identity(step)
                executor.hotkey(*keys)

            elif action == "scroll":
                executor.scroll(int(step.get("amount", -500)))

            elif action == "wait":
                executor.wait(float(step.get("seconds", 1.0)))

            elif action == "click":
                repaired = False
                target = dict(step.get("target") or {})
                require_identity(target)
                cap = capture_screen()

                # 1. Try Windows UI Automation (0 AI)
                elements = get_ui_elements(window_title=cap.window_title)
                el = find_matching_element(target, elements)

                # 2. Try offline RapidOCR (0 AI)
                if el is None:
                    ocr_elements = get_ocr_elements(cap)
                    el = find_matching_element(target, ocr_elements)

                # A delayed UI transition can resolve without replaying an action.
                if el is None:
                    settle()
                    require_identity(target)
                    cap = capture_screen()
                    el = find_matching_element(target, get_ui_elements(window_title=cap.window_title))
                # Propose a single repair, committed only after verified replay.
                if el is None and allow_ai_repair:
                    log(f"[REPAIR] Target {target.get('name')!r} moved/renamed — asking AI to repair step {idx + 1}...")
                    el = _repair_target_with_ai(target, provider=provider)
                    if el is not None:
                        proposals.append((idx, dict(target, name=el.name, type=el.control_type)))
                        repaired = True
                        repairs += 1
                        if not confirm or not confirm(f"Use repaired target {el.name!r} once?"):
                            return ReplayResult(False, "Repair cancelled.", repairs, stopped=True, steps_run=idx)

                if el is None:
                    disabled = store.record_failure(task.id)
                    note = " (task disabled after repeated failures)" if disabled else ""
                    return ReplayResult(
                        False,
                        f"Could not find target {target.get('name')!r} at step {idx + 1}{note}.",
                        ai_repairs=repairs,
                        steps_run=idx,
                    )

                if el.name.casefold() != target["name"].casefold() and not repaired:
                    if not confirm or not confirm(f"Use {el.name!r} for {target['name']!r}?"):
                        return ReplayResult(False, "Target change cancelled.", stopped=True, steps_run=idx)
                risk = assess_action_risk("click_element", {"id": el.id}, elements_by_id={el.id: el})
                if risk.is_risky and (confirm is None or not confirm(risk.reason)):
                    return ReplayResult(False, f"Cancelled risky click: {risk.reason}", repairs, stopped=True, steps_run=idx)

                require_identity(target)
                require_window(target.get("window"), cap.hwnd)
                x, y = el.center_orig
                require_target(cap, x, y)
                executor.click(x, y)
                settle()

            else:
                return ReplayResult(False, f"Unknown saved step action: {action!r}", repairs, steps_run=idx)

        except BlockedWindowError as exc:
            return ReplayResult(False, str(exc), repairs, blocked=True, steps_run=idx)
        except StoppedError as exc:
            return ReplayResult(False, str(exc), repairs, stopped=True, steps_run=idx)
        except Exception as exc:
            store.record_failure(task.id)
            return ReplayResult(False, f"Replay error at step {idx + 1}: {exc}", repairs, steps_run=idx + 1)

    check_stop()
    if review:
        if not confirm or not confirm(f"Did '{task.intent}' produce the expected result?"):
            store.record_failure(task.id)
            return ReplayResult(False, "Result not verified.", repairs, blocked=True, steps_run=len(task.steps))
        check_stop()
        for index, target in proposals:
            if confirm(f"Save verified target {target['name']!r} for step {index+1}?"):
                check_stop()
                store.update_step_target(task.id, index, target)
    store.record_success(task.id)
    return ReplayResult(
        success=True,
        message=f"Ran steps for '{task.intent}' ({len(task.steps)} steps, {repairs} AI repairs).",
        ai_repairs=repairs,
        steps_run=len(task.steps),
    )
