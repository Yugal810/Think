"""Unit tests for Phase 3 in-code safety checks and voice correction detection."""

from unittest.mock import patch

import pytest

from brain.agent import _execute_tool
from brain.llm import ToolCall
from brain.safety import assess_action_risk, is_correction_phrase
from screen.capture import ScreenCapture, UIElement
from PIL import Image


def _el(el_id: int, name: str, ctype: str = "Button") -> dict[int, UIElement]:
    return {
        el_id: UIElement(
            id=el_id,
            name=name,
            control_type=ctype,
            bbox_orig=(100, 100, 200, 140),
        )
    }


@pytest.mark.parametrize(
    "label",
    [
        "Send",
        "Send email",
        "Delete",
        "Delete permanently",
        "Buy Now",
        "Place Order",
        "Submit",
        "Uninstall",
        "Bhejo",
        "Remove item",
        "Close",
        "Close tab",
    ],
)
def test_risky_button_labels_require_confirmation(label: str) -> None:
    decision = assess_action_risk("click_element", {"id": 1}, elements_by_id=_el(1, label))
    assert decision.is_risky is True, f"Expected {label!r} to be flagged as risky"


@pytest.mark.parametrize(
    "label",
    [
        "Search",
        "Play",
        "Rectangle",
        "Triangle",
        "Cancel",
        "Settings",
        "New tab",
    ],
)
def test_safe_button_labels_allowed(label: str) -> None:
    decision = assess_action_risk("click_element", {"id": 1}, elements_by_id=_el(1, label))
    assert decision.is_risky is False, f"Expected {label!r} to be safe"


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("hotkey", {"keys": ["alt", "f4"]}),
        ("hotkey", {"keys": ["ctrl", "w"]}),
        ("hotkey", {"keys": ["shift", "ctrl", "w"]}),
        ("hotkey", {"keys": ["shift", "delete"]}),
        ("press_key", {"key": "delete"}),
        ("press_key", {"key": "enter"}),
        ("type_text", {"press_enter": True}),
        ("hotkey", {"keys": ["ctrl", "enter"]}),
        ("click", {"x": 1, "y": 2}),
        ("double_click", {}),
        ("drag", {}),
    ],
)
def test_risky_shortcuts_require_confirmation(tool: str, args: dict) -> None:
    decision = assess_action_risk(tool, args)
    assert decision.is_risky is True


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("hotkey", {"keys": ["ctrl", "l"]}),
        ("hotkey", {"keys": ["ctrl", "c"]}),
        ("hotkey", {"keys": ["alt", "left"]}),
    ],
)
def test_safe_shortcuts_allowed(tool: str, args: dict) -> None:
    decision = assess_action_risk(tool, args)
    assert decision.is_risky is False


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("no, the other one", True),
        ("nahi, neeche scroll karo", True),
        ("wait, click the second result", True),
        ("instead open notepad", True),
        ("Open Calculator", False),
        ("Chrome kholo", False),
    ],
)
def test_correction_phrase_detection(phrase: str, expected: bool) -> None:
    assert is_correction_phrase(phrase) is expected


def test_execute_tool_blocks_risky_click_when_denied() -> None:
    cap = ScreenCapture(
        image=Image.new("RGB", (100, 100)),
        orig_w=100,
        orig_h=100,
        scaled_w=100,
        scaled_h=100,
        origin_x=0,
        origin_y=0,
        window_title="Test",
    )
    elements = _el(7, "Delete All")
    with patch("actions.executor.click") as mock_click:
        msg, sig = _execute_tool(ToolCall(name="click_element", args={"id": 7}), cap, elements, confirm=lambda _: False)
        assert mock_click.call_count == 0
        assert sig == "ask_user"
        assert "Blocked by safety confirmation" in msg

        # Also blocked when confirm handler is omitted completely
        msg2, sig2 = _execute_tool(ToolCall(name="click_element", args={"id": 7}), cap, elements, confirm=None)
        assert mock_click.call_count == 0
        assert sig2 == "ask_user"
        assert "Blocked by safety confirmation" in msg2
