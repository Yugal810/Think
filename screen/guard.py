"""Foreground preconditions and bounded visual settling."""
import ctypes
import time
from actions.stop import check_stop, stop_event
from screen.capture import BlockedWindowError, capture_screen, get_active_window_title, find_blocked_keyword


def require_window(expected: str, hwnd=0) -> None:
    check_stop()
    current = get_active_window_title()
    if hwnd and hwnd != ctypes.windll.user32.GetForegroundWindow():
        raise BlockedWindowError("The active window changed.")
    if not expected or current != expected or find_blocked_keyword(current):
        raise BlockedWindowError("Window changed or unavailable. Check focus before retrying.")


def settle(timeout=1.2):
    """Wait for consecutive stable samples, bounded for video/animations."""
    deadline = time.monotonic() + timeout
    previous = None
    stable = 0
    while time.monotonic() < deadline:
        stop_event.wait(0.09)
        check_stop()
        cap = capture_screen()
        sample = (cap.window_title, cap.image.resize((32, 18)).convert("L").tobytes())
        stable = stable + 1 if sample == previous else 0
        if stable >= 2:
            return True
        previous = sample
    return False


def require_target(cap, x, y):
    """Reject stale pointer targets and targets outside the observed image."""
    require_window(cap.window_title, cap.hwnd)
    latest = capture_screen()
    if (cap.hwnd, cap.window_title, cap.origin_x, cap.origin_y, cap.orig_w, cap.orig_h) != (
        latest.hwnd, latest.window_title, latest.origin_x, latest.origin_y, latest.orig_w, latest.orig_h
    ):
        raise BlockedWindowError("Desktop changed before click.")
    if not (cap.origin_x <= x < cap.origin_x + cap.orig_w and cap.origin_y <= y < cap.origin_y + cap.orig_h):
        raise BlockedWindowError("Pointer target outside captured screen.")
    from PIL import ImageChops, ImageStat
    px = int((x - cap.origin_x) * cap.scaled_w / cap.orig_w)
    py = int((y - cap.origin_y) * cap.scaled_h / cap.orig_h)
    box = (px - 18, py - 10, px + 18, py + 10)
    delta = ImageChops.difference(cap.image.crop(box), latest.image.crop(box))
    if max(ImageStat.Stat(delta).mean) > 8:
        raise BlockedWindowError("Target changed before click. Please retry.")
    require_window(cap.window_title, cap.hwnd)


def process_path(hwnd):
    """Use a stable executable identity across restarts, never a recycled PID."""
    from ctypes import wintypes as w
    pid = w.DWORD()
    ctypes.windll.user32.GetWindowThreadProcessId(w.HWND(hwnd), ctypes.byref(pid))
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = w.HANDLE
    handle = kernel.OpenProcess(0x1000, False, pid)
    if not handle:
        raise BlockedWindowError("Cannot verify the foreground application.")
    try:
        buf = ctypes.create_unicode_buffer(32768)
        size = w.DWORD(len(buf))
        if not kernel.QueryFullProcessImageNameW(w.HANDLE(handle), 0, buf, ctypes.byref(size)):
            raise BlockedWindowError("Cannot read application identity.")
        return buf.value.casefold()
    finally:
        kernel.CloseHandle(w.HANDLE(handle))


def require_identity(step):
    hwnd = ctypes.windll.user32.GetForegroundWindow()
    require_window(step.get("window"), hwnd)
    if not step.get("process") or process_path(hwnd) != step["process"]:
        raise BlockedWindowError("Application identity mismatch. Relearn the task.")
    require_window(step["window"], hwnd)
    return hwnd
