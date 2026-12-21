"""Single gateway for ALL mouse, keyboard, and app-launch actions.

Every action checks the shared stop signal first, honors PyAutoGUI's
screen-corner fail-safe, and uses clipboard paste for non-ASCII/Hindi text.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Callable

import pyautogui
import pyperclip
from rapidfuzz import fuzz

from actions.stop import StoppedError, check_stop, request_stop, stop_event

# Safety defaults
pyautogui.FAILSAFE = True   # Move mouse to top-left corner to abort instantly
pyautogui.PAUSE = 0.04

_dpi_enabled = False
_start_apps_cache: list[tuple[str, str]] | None = None

# Win32 SendInput constants & structs so drags deliver real WM_MOUSEMOVE / pointer events
# (pyautogui's moveTo uses SetCursorPos, which WinUI3 apps like Windows 11 Paint ignore during drags!)
_INPUT_MOUSE = 0
_MOUSEEVENTF_MOVE = 0x0001
_MOUSEEVENTF_LEFTDOWN = 0x0002
_MOUSEEVENTF_LEFTUP = 0x0004
_MOUSEEVENTF_VIRTUALDESK = 0x4000
_MOUSEEVENTF_ABSOLUTE = 0x8000


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", _MOUSEINPUT),
        ("ki", _KEYBDINPUT),
        ("hi", _HARDWAREINPUT),
    ]


class _INPUT(ctypes.Structure):
    _fields_ = [
        ("type", wintypes.DWORD),
        ("union", _INPUT_UNION),
    ]


def _send_mouse_event(flags: int, x: int = 0, y: int = 0) -> None:
    """Inject a real hardware-style Win32 mouse event via SendInput."""
    if flags & _MOUSEEVENTF_ABSOLUTE:
        user32 = ctypes.windll.user32
        vx = user32.GetSystemMetrics(76)  # SM_XVIRTUALSCREEN
        vy = user32.GetSystemMetrics(77)  # SM_YVIRTUALSCREEN
        vw = max(user32.GetSystemMetrics(78), 1)  # SM_CXVIRTUALSCREEN
        vh = max(user32.GetSystemMetrics(79), 1)  # SM_CYVIRTUALSCREEN
        dx = int(round((x - vx) * 65535 / max(vw - 1, 1)))
        dy = int(round((y - vy) * 65535 / max(vh - 1, 1)))
        flags |= _MOUSEEVENTF_VIRTUALDESK
    else:
        dx, dy = 0, 0

    inp = _INPUT(
        type=_INPUT_MOUSE,
        union=_INPUT_UNION(
            mi=_MOUSEINPUT(dx=dx, dy=dy, mouseData=0, dwFlags=flags, time=0, dwExtraInfo=0)
        ),
    )
    if ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT)) != 1:
        raise OSError("Windows rejected mouse input")

# File extensions / labels to deprioritize when fuzzy-matching Start apps
_LOW_PRIORITY_WORDS = ("uninstall", "manual", "documentation", "readme", "release notes", "license")


def _get_start_apps(force_refresh: bool = False) -> list[tuple[str, str]]:
    """Dynamically index ALL installed Windows apps (Win32, Store/UWP, PWAs).

    Zero hardcoded app list — queries Windows directly and caches the result.
    """
    global _start_apps_cache
    if _start_apps_cache is not None and not force_refresh:
        return _start_apps_cache

    try:
        proc = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "Get-StartApps | Select-Object Name,AppID | ConvertTo-Json -Compress",
            ],
            creationflags=subprocess.CREATE_NO_WINDOW,
            capture_output=True,
            text=True,
            timeout=25,
            check=False,
        )
        raw = proc.stdout.strip()
        if proc.returncode == 0 and raw:
            data = json.loads(raw)
            if isinstance(data, dict):
                data = [data]
            apps = [
                (str(item.get("Name", "")).strip(), str(item.get("AppID", "")).strip())
                for item in data
                if item.get("Name") and item.get("AppID")
            ]
            _start_apps_cache = apps
            return apps
    except Exception as exc:
        print(f"[LAUNCHER] Could not query Get-StartApps: {exc}")

    _start_apps_cache = []
    return _start_apps_cache


def find_installed_app(name: str, min_score: int = 80) -> tuple[str, str] | None:
    """Fuzzy-match any spoken app name against all installed Windows apps."""
    query = name.strip().lower()
    if not query:
        return None

    apps = _get_start_apps()
    if not apps:
        return None

    # 1. Exact case-insensitive match
    for app_name, app_id in apps:
        if app_name.lower() == query:
            return app_name, app_id

    # 2. Scored match: prefer exact word matches & shorter names, avoid manuals/uninstallers
    best: tuple[float, str, str] | None = None
    query_re = re.compile(rf"\b{re.escape(query)}\b", re.IGNORECASE)
    for app_name, app_id in apps:
        lower = app_name.lower()
        # Use strict full-string ratio so extra descriptive words (e.g. "display settings" vs "Settings"
        # or "orange chrome profile" vs "Google Chrome") don't falsely hijack a shorter app name!
        score = float(fuzz.ratio(query, lower))
        if query_re.search(lower) and len(query.split()) <= len(lower.split()):
            # Boost when spoken name is a whole word inside app name (e.g. "chrome" -> "Google Chrome")
            score = max(score, 90.0 - min(len(lower) - len(query), 20) * 0.3)
        if any(bad in lower for bad in _LOW_PRIORITY_WORDS) and not any(bad in query for bad in _LOW_PRIORITY_WORDS):
            score -= 25.0

        if best is None or score > best[0]:
            best = (score, app_name, app_id)

    if best and best[0] >= min_score:
        return best[1], best[2]
    return None


def _find_chrome() -> str | None:
    """Locate Chrome executable so web URLs open in Chrome instead of Edge."""
    found = shutil.which("chrome")
    if found:
        return found
    for candidate in (
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Google/Chrome/Application/chrome.exe",
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Google/Chrome/Application/chrome.exe",
        Path(os.environ.get("LocalAppData", "")) / "Google/Chrome/Application/chrome.exe",
    ):
        if candidate.is_file():
            return str(candidate)
    return None

# Friendly key-name aliases
_KEY_ALIASES: dict[str, str] = {
    "return": "enter",
    "escape": "esc",
    "control": "ctrl",
    "windows": "win",
    "super": "win",
    "pageup": "pageup",
    "pagedown": "pagedown",
    "page up": "pageup",
    "page down": "pagedown",
    "volup": "volumeup",
    "voldown": "volumedown",
    "mute": "volumemute",
}


def enable_dpi_awareness() -> None:
    """Prevent Windows 125% scaling from shifting screenshots and clicks."""
    global _dpi_enabled
    if _dpi_enabled:
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        _dpi_enabled = True
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
            _dpi_enabled = True
        except Exception:
            pass


def _run_guarded(label: str, fn: Callable[[], None]) -> None:
    check_stop()
    try:
        fn()
    except pyautogui.FailSafeException as exc:
        request_stop("mouse moved to screen corner")
        raise StoppedError("PyAutoGUI fail-safe triggered.") from exc
    print(f"[ACTION] {label}")


def wait(seconds: float) -> None:
    """Sleep in an interruptible way so stop cancels immediately."""
    check_stop()
    if stop_event.wait(timeout=max(0.0, seconds)):
        raise StoppedError("Stopped during wait.")


def click(x: int, y: int, button: str = "left") -> None:
    enable_dpi_awareness()
    _run_guarded(f"{button}_click({x}, {y})", lambda: pyautogui.click(x, y, button=button))


def double_click(x: int, y: int) -> None:
    enable_dpi_awareness()
    _run_guarded(f"double_click({x}, {y})", lambda: pyautogui.doubleClick(x, y))


def right_click(x: int, y: int) -> None:
    click(x, y, button="right")


def move_to(x: int, y: int, duration: float = 0.15) -> None:
    enable_dpi_awareness()
    _run_guarded(f"move_to({x}, {y})", lambda: pyautogui.moveTo(x, y, duration=duration))


def drag(x1: int, y1: int, x2: int, y2: int, duration: float = 0.45) -> None:
    """Robust click-and-drag using Win32 SendInput (works on WinUI3 apps like Paint)."""
    enable_dpi_awareness()

    def _do() -> None:
        # Check PyAutoGUI fail-safe position before starting
        cur_x, cur_y = pyautogui.position()
        if pyautogui.FAILSAFE and (cur_x, cur_y) in pyautogui.FAILSAFE_POINTS:
            raise pyautogui.FailSafeException("PyAutoGUI fail-safe triggered.")

        # Smoothly move to start point using real MOUSEEVENTF_MOVE events
        _send_mouse_event(_MOUSEEVENTF_MOVE | _MOUSEEVENTF_ABSOLUTE, x1, y1)
        wait(0.08)
        check_stop()
        _send_mouse_event(_MOUSEEVENTF_LEFTDOWN | _MOUSEEVENTF_MOVE | _MOUSEEVENTF_ABSOLUTE, x1, y1)
        try:
            time.sleep(0.08)
            steps = max(20, int(duration / 0.015))
            for i in range(1, steps + 1):
                check_stop()
                if pyautogui.FAILSAFE and pyautogui.position() in pyautogui.FAILSAFE_POINTS:
                    raise pyautogui.FailSafeException("PyAutoGUI fail-safe triggered.")
                t = i / steps
                nx = round(x1 + (x2 - x1) * t)
                ny = round(y1 + (y2 - y1) * t)
                _send_mouse_event(_MOUSEEVENTF_MOVE | _MOUSEEVENTF_ABSOLUTE, nx, ny)
                time.sleep(duration / steps)
            time.sleep(0.08)
        finally:
            _send_mouse_event(_MOUSEEVENTF_LEFTUP)

    _run_guarded(f"drag({x1}, {y1} -> {x2}, {y2})", _do)


def scroll(amount: int) -> None:
    """Positive scrolls up, negative scrolls down (e.g., -500 for down)."""
    _run_guarded(f"scroll({amount})", lambda: pyautogui.scroll(amount))


def press_key(key: str) -> None:
    norm = _KEY_ALIASES.get(key.strip().lower(), key.strip().lower())
    _run_guarded(f"press_key({norm})", lambda: pyautogui.press(norm))


def hotkey(*keys: str) -> None:
    norm = [_KEY_ALIASES.get(k.strip().lower(), k.strip().lower()) for k in keys]
    _run_guarded(f"hotkey({'+'.join(norm)})", lambda: pyautogui.hotkey(*norm))


def type_text(text: str) -> None:
    """Type ASCII directly; use clipboard paste for Hindi/Unicode text."""
    if not text:
        return

    if text.isascii():
        def write_chars():
            hwnd = ctypes.windll.user32.GetForegroundWindow()
            for char in text:
                check_stop()
                if not hwnd or hwnd != ctypes.windll.user32.GetForegroundWindow():
                    raise StoppedError("Focus changed while typing.")
                pyautogui.write(char, interval=0.02, _pause=False)
        _run_guarded(f"type_text({len(text)} chars)", write_chars)
        return

    def _paste_unicode() -> None:
        previous = None
        try:
            previous = pyperclip.paste()
        except Exception:
            pass
        pyperclip.copy(text)
        try:
            check_stop()
            pyautogui.hotkey("ctrl", "v")
            time.sleep(0.15)
        finally:
            if previous is not None and pyperclip.paste() == text:
                pyperclip.copy(previous)

    _run_guarded(f"paste_unicode({len(text)} chars)", _paste_unicode)


def open_url(url: str, prefer_chrome: bool = True) -> None:
    if not url.startswith(("http://", "https://", "ms-settings:", "microsoft.windows.camera:")):
        raise ValueError(f"Unsupported URI scheme: {url}")

    if prefer_chrome and url.startswith(("http://", "https://")):
        chrome = _find_chrome()
        if chrome:
            _run_guarded(f"open_url_in_chrome({url})", lambda: subprocess.Popen([chrome, url]))
            return

    _run_guarded(f"open_url({url})", lambda: os.startfile(url))


def is_domain(text: str) -> bool:
    """True if text looks like a direct domain/host (e.g. 'leetcode.com')."""
    return bool(re.match(r"^[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+(?:/.*)?$", text.strip()))


def is_known_launch_target(name: str) -> bool:
    """True if `name` maps to a real installed app, PATH executable, or domain.

    Used by Tier 1 so descriptive requests like 'open my connected wifi' or
    'open orange chrome profile' pass through to the AI agent instead of being
    blindly Googled in Chrome!
    """
    clean = name.strip()
    if not clean:
        return False
    if is_domain(clean):
        return True
    if shutil.which(clean):
        return True
    return find_installed_app(clean) is not None


def open_app(name: str) -> bool:
    """Universally launch ANY installed app, PATH executable, or spoken domain.

    Returns True if a real target was launched, False if not installed locally
    (never hijacks descriptive commands like 'open orange chrome profile' into
    a random Google search!).
    """
    clean = name.strip()
    if not clean:
        return False

    # 1. Any installed Win32 / Store / UWP / PWA app on this Windows PC
    match = find_installed_app(clean)
    if match is not None:
        app_name, app_id = match
        _run_guarded(
            f"open_installed_app({app_name!r} -> {app_id})",
            lambda: subprocess.Popen(["explorer.exe", f"shell:AppsFolder\\{app_id}"]),
        )
        return True

    # 2. Any executable available on PATH (e.g. notepad, cmd, code, wt)
    exe = shutil.which(clean)
    if exe:
        _run_guarded(f"open_exe({exe})", lambda: subprocess.Popen([exe]))
        return True

    # 3. Direct domain spoken (e.g. "github.com", "mail.google.com")
    if is_domain(clean):
        open_url(f"https://{clean}", prefer_chrome=True)
        return True

    print(f"[LAUNCHER] No installed app or domain matched {clean!r}.")
    return False


def close_window() -> None:
    hotkey("alt", "f4")


def run_command_result(cmd: str) -> None:
    """Helper for explicit shell-free commands if needed later."""
    check_stop()
    subprocess.Popen([cmd], shell=False)
