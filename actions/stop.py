"""Shared emergency stop signal checked before every action."""

import threading

stop_event = threading.Event()
paused = threading.Event()
_lock = threading.Lock()
_generation = 0


def generation():
    with _lock:
        return _generation


def begin_request(ticket):
    with _lock:
        if ticket != _generation:
            return False
        stop_event.clear()
        paused.clear()
        return True


class StoppedError(RuntimeError):
    """Raised when execution is halted by the user or fail-safe."""


def request_stop(reason: str = "user") -> None:
    """Signal all running actions and loops to stop immediately."""
    if not stop_event.is_set():
        print(f"\n[STOP] Emergency stop requested ({reason}).")
    global _generation
    with _lock:
        _generation += 1
        stop_event.set()
        paused.clear()


def reset_stop() -> None:
    """Clear the stop flag before starting a new command or task."""
    stop_event.clear()


def is_stopped() -> bool:
    return stop_event.is_set()


def check_stop() -> None:
    """Raise StoppedError if stop has been requested."""
    while paused.is_set() and not stop_event.wait(0.05):
        pass
    if stop_event.is_set():
        raise StoppedError("Stopped by user.")
