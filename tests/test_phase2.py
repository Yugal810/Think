"""Unit tests for Phase 2 screen scaling, safety blocking, and LLM history pruning."""

from PIL import Image

from brain.llm import AgentTurn, prune_history_images
from screen.capture import ScreenCapture, UIElement, find_blocked_keyword
from screen.elements import format_elements_for_prompt


def _make_capture(orig_w=1920, orig_h=1080, scaled_w=1366, scaled_h=768) -> ScreenCapture:
    return ScreenCapture(
        image=Image.new("RGB", (scaled_w, scaled_h)),
        orig_w=orig_w,
        orig_h=orig_h,
        scaled_w=scaled_w,
        scaled_h=scaled_h,
        origin_x=0,
        origin_y=0,
        window_title="Test Window",
    )


def test_to_screen_coords_corners_and_center() -> None:
    cap = _make_capture()
    assert cap.to_screen_coords(0, 0) == (0, 0)
    assert cap.to_screen_coords(1366, 768) == (1919, 1079)
    cx, cy = cap.to_screen_coords(683, 384)
    assert abs(cx - 960) <= 1
    assert abs(cy - 540) <= 1


def test_to_screen_coords_norm() -> None:
    cap = _make_capture()
    assert cap.to_screen_coords_norm(0, 0) == (0, 0)
    assert cap.to_screen_coords_norm(1000, 1000) == (1919, 1079)
    # Gemini's normalized (230, 397) maps straight to (441, 428) on 1920x1080!
    rx, ry = cap.to_screen_coords_norm(230, 397)
    assert abs(rx - 441) <= 1
    assert abs(ry - 428) <= 1


def test_to_scaled_bbox_roundtrip() -> None:
    cap = _make_capture()
    l, t, r, b = cap.to_scaled_bbox((960, 540, 1920, 1080))
    assert abs(l - 683) <= 1
    assert abs(t - 384) <= 1
    assert abs(r - 1366) <= 1
    assert abs(b - 768) <= 1


def test_blocked_window_detection() -> None:
    sample = ["bank", "netbanking", "bitwarden", "antigravity", "gmail"]
    assert find_blocked_keyword("HDFC NetBanking - Google Chrome", keywords=sample) is not None
    assert find_blocked_keyword("Bitwarden Vault", keywords=sample) is not None
    assert find_blocked_keyword("VoiceC - Antigravity IDE", keywords=sample) is not None
    assert find_blocked_keyword("Gmail - Inbox", keywords=sample) is not None
    assert find_blocked_keyword("Calculator", keywords=sample) is None
    assert find_blocked_keyword("YouTube - Google Chrome", keywords=sample) is None
    # With default config empty list, nothing is blocked
    assert find_blocked_keyword("Gmail - Inbox") is None


def test_prune_history_images_keeps_only_newest() -> None:
    turns = [
        AgentTurn(role="user", text="t0", image_jpeg=b"img0"),
        AgentTurn(role="assistant", text="a0"),
        AgentTurn(role="tool", text="t1", image_jpeg=b"img1"),
        AgentTurn(role="assistant", text="a1"),
        AgentTurn(role="tool", text="t2", image_jpeg=b"img2"),
    ]
    pruned = prune_history_images(turns, max_images=2)
    images = [t.image_jpeg for t in pruned]
    assert images == [None, None, b"img1", None, b"img2"]
    # Original turns list must not be mutated
    assert turns[0].image_jpeg == b"img0"


def test_format_elements_compact() -> None:
    els = [
        UIElement(id=1, name="Search", control_type="Edit", bbox_orig=(10, 10, 100, 40)),
        UIElement(id=2, name="Play", control_type="Text", bbox_orig=(20, 50, 80, 80), source="ocr"),
    ]
    formatted = format_elements_for_prompt(els)
    assert '[1] Edit "Search"' in formatted
    assert '[2] Text "Play" [ocr]' in formatted
    assert "No interactive UI elements" in format_elements_for_prompt([])
