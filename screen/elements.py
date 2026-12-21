"""Collect visible, enabled, numbered UI elements from the active Windows window."""

from __future__ import annotations

import time
from typing import Sequence

import uiautomation as auto

from screen.capture import UIElement

_INTERACTIVE_TYPES = {
    "ButtonControl": "Button",
    "EditControl": "Edit",
    "HyperlinkControl": "Link",
    "MenuItemControl": "MenuItem",
    "ListItemControl": "ListItem",
    "TabItemControl": "Tab",
    "CheckBoxControl": "CheckBox",
    "RadioButtonControl": "Radio",
    "ComboBoxControl": "ComboBox",
    "SplitButtonControl": "SplitButton",
    "TreeItemControl": "TreeItem",
    "SliderControl": "Slider",
    "DocumentControl": "Document",
}


def _clean_label(name: str, max_len: int = 60) -> str:
    text = " ".join((name or "").split()).strip()
    if len(text) > max_len:
        text = text[: max_len - 1] + "…"
    return text


def get_ui_elements(
    window_title: str = "",
    max_depth: int = 12,
    max_seconds: float = 0.8,
    max_elements: int = 60,
) -> list[UIElement]:
    """Walk the active window with strict time/depth/count caps."""
    deadline = time.monotonic() + max_seconds
    raw_items: list[tuple[str, str, tuple[int, int, int, int]]] = []
    seen_boxes: set[tuple[int, int, int, int]] = set()

    try:
        root = auto.GetForegroundControl()
        if not root:
            return []
        root_rect = root.BoundingRectangle
        if not root_rect or root_rect.width() <= 0 or root_rect.height() <= 0:
            return []

        stack: list[tuple[auto.Control, int]] = [(root, 0)]
        while stack and len(raw_items) < max_elements:
            if time.monotonic() >= deadline:
                break
            ctrl, depth = stack.pop()
            if depth > max_depth:
                continue

            try:
                ctype = ctrl.ControlTypeName
                rect = ctrl.BoundingRectangle
                is_offscreen = bool(ctrl.IsOffscreen)
                is_enabled = bool(ctrl.IsEnabled)
            except Exception:
                continue

            if not is_offscreen and is_enabled and rect is not None:
                l, t, r, b = int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)
                w, h = r - l, b - t
                # Keep reasonably sized on-screen controls inside the active window
                if (
                    w >= 14
                    and h >= 12
                    and w <= 1800
                    and h <= 900
                    and r > root_rect.left and l < root_rect.right
                    and b > root_rect.top and t < root_rect.bottom
                    and ctype in _INTERACTIVE_TYPES
                ):
                    label = _clean_label(getattr(ctrl, "Name", "") or "")
                    # Skip huge unnamed Document panes
                    if not (ctype == "DocumentControl" and not label and w * h > 200_000):
                        # Quantize slightly to deduplicate identical overlapping wrappers
                        key = (l // 4, t // 4, r // 4, b // 4)
                        if key not in seen_boxes and (label or ctype in ("EditControl", "ButtonControl")):
                            seen_boxes.add(key)
                            raw_items.append((label or "(unnamed)", _INTERACTIVE_TYPES[ctype], (l, t, r, b)))

            if depth < max_depth:
                try:
                    children = ctrl.GetChildren()
                except Exception:
                    children = []
                # Push reversed so top-left controls appear first
                for child in reversed(children):
                    stack.append((child, depth + 1))
    except Exception as exc:
        print(f"[UI] Element scan error: {exc}")

    # Sort top-to-bottom, left-to-right for stable numbering
    raw_items.sort(key=lambda item: (item[2][1] // 24, item[2][0]))
    return [
        UIElement(
            id=idx,
            name=name,
            control_type=ctype,
            bbox_orig=bbox,
            source="uia",
            window_title=window_title,
        )
        for idx, (name, ctype, bbox) in enumerate(raw_items[:max_elements], start=1)
    ]


def format_elements_for_prompt(elements: Sequence[UIElement]) -> str:
    """Format elements compactly to minimize free-tier input tokens."""
    if not elements:
        return "(No interactive UI elements detected; rely on the screenshot coordinates.)"
    lines = []
    for el in elements:
        tag = f" [ocr]" if el.source == "ocr" else ""
        lines.append(f"[{el.id}] {el.control_type} \"{el.name}\"{tag}")
    return "\n".join(lines)
