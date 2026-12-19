"""Shared emergency stop signal checked before every action."""

import threading

stop_event = threading.Event()


class StoppedError(RuntimeError):
    """Raised when execution is halted by the user or fail-safe."""


def request_stop(reason: str = "user") -> None:
    """Signal all running actions and loops to stop immediately."""
    if not stop_event.is_set():
        print(f"\n[STOP] Emergency stop requested ({reason}).")
    stop_event.set()


def reset_stop() -> None:
    """Clear the stop flag before starting a new command or task."""
    stop_event.clear()


def is_stopped() -> bool:
    return stop_event.is_set()


def check_stop() -> None:
    """Raise StoppedError if stop has been requested."""
    if stop_event.is_set():
        raise StoppedError("Stopped by user.")
