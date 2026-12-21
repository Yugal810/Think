"""Screenshot capture, DPI scaling, blocked-window safety check, and Set-of-Marks drawing."""

from __future__ import annotations

import base64
import ctypes
import io
from dataclasses import dataclass
from typing import Sequence

import mss
from PIL import Image, ImageDraw, ImageFont

import config
from actions.executor import enable_dpi_awareness


class BlockedWindowError(RuntimeError):
    """Raised before capturing when the foreground window is on the safety block list."""


@dataclass(frozen=True)
class UIElement:
    """A numbered clickable target from Windows UI Automation or OCR."""

    id: int
    name: str
    control_type: str
    bbox_orig: tuple[int, int, int, int]    # (left, top, right, bottom) in real screen pixels
    source: str = "uia"                     # "uia" or "ocr"
    window_title: str = ""

    @property
    def center_orig(self) -> tuple[int, int]:
        l, t, r, b = self.bbox_orig
        return ((l + r) // 2, (t + b) // 2)


@dataclass
class ScreenCapture:
    image: Image.Image
    orig_w: int
    orig_h: int
    scaled_w: int
    scaled_h: int
    origin_x: int
    origin_y: int
    window_title: str
    hwnd: int = 0

    def to_screen_coords(self, x: float, y: float) -> tuple[int, int]:
        """Map coordinates from the resized screenshot back to real physical screen pixels."""
        sx = self.orig_w / max(self.scaled_w, 1)
        sy = self.orig_h / max(self.scaled_h, 1)
        real_x = self.origin_x + round(x * sx)
        real_y = self.origin_y + round(y * sy)
        # Clamp inside the primary monitor bounds
        real_x = max(self.origin_x, min(self.origin_x + self.orig_w - 1, real_x))
        real_y = max(self.origin_y, min(self.origin_y + self.orig_h - 1, real_y))
        return real_x, real_y

    def to_screen_coords_norm(self, x: float, y: float) -> tuple[int, int]:
        """Map normalized 0..1000 coordinates (Gemini native format) to real screen pixels."""
        nx = max(0.0, min(1000.0, float(x))) / 1000.0
        ny = max(0.0, min(1000.0, float(y))) / 1000.0
        real_x = self.origin_x + round(nx * max(self.orig_w - 1, 1))
        real_y = self.origin_y + round(ny * max(self.orig_h - 1, 1))
        return real_x, real_y

    def to_scaled_bbox(self, bbox_orig: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        """Map physical screen bounding box into resized screenshot coordinates."""
        sx = self.scaled_w / max(self.orig_w, 1)
        sy = self.scaled_h / max(self.orig_h, 1)
        l, t, r, b = bbox_orig
        return (
            round((l - self.origin_x) * sx),
            round((t - self.origin_y) * sy),
            round((r - self.origin_x) * sx),
            round((b - self.origin_y) * sy),
        )


def get_active_window_title() -> str:
    """Return the title of the currently focused Windows window."""
    try:
        hwnd = ctypes.windll.user32.GetForegroundWindow()
        if not hwnd:
            return ""
        length = ctypes.windll.user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(length + 1)
        ctypes.windll.user32.GetWindowTextW(hwnd, buf, length + 1)
        return buf.value.strip()
    except Exception:
        return ""


def find_blocked_keyword(title: str, keywords: Sequence[str] | None = None) -> str | None:
    """Return the matched blocked keyword if this window must not be screenshotted."""
    lower = title.lower()
    for kw in (keywords if keywords is not None else config.BLOCKED_WINDOW_KEYWORDS):
        if kw.lower() in lower:
            return kw
    return None


def capture_screen(
    max_w: int = config.SCREENSHOT_WIDTH,
    max_h: int = config.SCREENSHOT_HEIGHT,
    allow_blocked: bool = False,
) -> ScreenCapture:
    """Capture the primary monitor and resize for fast, low-token vision inference."""
    enable_dpi_awareness()
    hwnd = ctypes.windll.user32.GetForegroundWindow()
    window_title = get_active_window_title()

    if not allow_blocked:
        blocked = find_blocked_keyword(window_title)
        if blocked is not None:
            raise BlockedWindowError(
                f"Active window {window_title!r} matched blocked keyword {blocked!r}. "
                "Refusing to capture screenshot for safety/privacy."
            )

    with mss.mss() as sct:
        monitor = sct.monitors[1]
        if config.ACTIVE_WINDOW_ONLY:
            from ctypes.wintypes import RECT
            rect = RECT()
            if not hwnd or not ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                raise BlockedWindowError("Cannot determine window bounds.")
            desktop = sct.monitors[0]
            left = max(rect.left, desktop["left"])
            top = max(rect.top, desktop["top"])
            right = min(rect.right, desktop["left"] + desktop["width"])
            bottom = min(rect.bottom, desktop["top"] + desktop["height"])
            if right <= left or bottom <= top:
                raise BlockedWindowError("Window is outside the desktop.")
            monitor = dict(left=left, top=top, width=right-left, height=bottom-top)
        raw = sct.grab(monitor)
        img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")

    if hwnd != ctypes.windll.user32.GetForegroundWindow() or window_title != get_active_window_title():
        raise BlockedWindowError("Focus changed during capture.")
    orig_w, orig_h = img.size
    origin_x = int(monitor.get("left", 0))
    origin_y = int(monitor.get("top", 0))

    resized = img.copy()
    resized.thumbnail((max_w, max_h), Image.Resampling.BILINEAR)
    scaled_w, scaled_h = resized.size

    return ScreenCapture(
        image=resized,
        orig_w=orig_w,
        orig_h=orig_h,
        scaled_w=scaled_w,
        scaled_h=scaled_h,
        origin_x=origin_x,
        origin_y=origin_y,
        window_title=window_title,
        hwnd=hwnd,
    )


def _load_badge_font(size: int = 12) -> ImageFont.ImageFont:
    for path in (r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\segoeui.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    return ImageFont.load_default()


def draw_element_marks(capture: ScreenCapture, elements: Sequence[UIElement]) -> Image.Image:
    """Draw numbered Set-of-Marks boxes on a copy of the screenshot."""
    annotated = capture.image.copy()
    draw = ImageDraw.Draw(annotated)
    font = _load_badge_font(11)

    for el in elements:
        l, t, r, b = capture.to_scaled_bbox(el.bbox_orig)
        if r <= l or b <= t:
            continue
        color = (220, 38, 38) if el.source == "uia" else (217, 119, 6)
        draw.rectangle([l, t, r, b], outline=color, width=1)

        label = str(el.id)
        tb = draw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        bx = max(0, min(l, capture.scaled_w - tw - 6))
        by = max(0, min(t - th - 3 if t >= th + 4 else t, capture.scaled_h - th - 4))
        draw.rectangle([bx, by, bx + tw + 4, by + th + 2], fill=color)
        draw.text((bx + 2, by + 1), label, fill=(255, 255, 255), font=font)

    return annotated


def image_to_jpeg_bytes(img: Image.Image, quality: int = config.SCREENSHOT_JPEG_QUALITY) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def image_to_base64_jpeg(img: Image.Image, quality: int = config.SCREENSHOT_JPEG_QUALITY) -> str:
    return base64.b64encode(image_to_jpeg_bytes(img, quality=quality)).decode("ascii")
