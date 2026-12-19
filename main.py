"""Think desktop app: Floating Bar + Voice + 3-Tier Router (Instant / Replay / Free AI Agent).

Usage:
    python main.py                         # Launch floating bar + push-to-talk
    python main.py --whisper-model small   # Better accuracy on names & Hinglish
    python main.py --list-tasks            # Show all learned tasks saved in SQLite
    python main.py --no-gui                # Terminal-only mode
    python main.py --no-save               # Don't prompt to save new tasks
"""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from typing import Callable

import numpy as np

import config
from actions import executor
from actions.stop import request_stop
from brain.instant import is_stop_command
from brain.router import route_request
from brain.safety import is_correction_phrase
from memory.store import TaskStore
from voice.recorder import PushToTalkRecorder
from voice.stt import WhisperTranscriber


class VoicePilotApp:
    def __init__(
        self,
        stt: WhisperTranscriber,
        store: TaskStore,
        provider: str | None = None,
        model: str | None = None,
        dry_run: bool = False,
        ask_save_task: bool = True,
        on_status: Callable[[str, str], None] | None = None,
        on_heard: Callable[[str], None] | None = None,
        on_tier: Callable[[str], None] | None = None,
        confirm: Callable[[str], bool] | None = None,
    ) -> None:
        self.stt = stt
        self.store = store
        self.provider = provider
        self.model = model
        self.dry_run = dry_run
        self.ask_save_task = ask_save_task
        self._on_status = on_status or (lambda state, msg: print(f"[{state.upper()}] {msg}"))
        self._on_heard = on_heard or (lambda text: print(f"[HEARD] {text}"))
        self._on_tier = on_tier or (lambda tier: None)
        self._confirm = confirm

        self._lock = threading.Lock()
        self._running = False
        self._corrections: queue.Queue[str] = queue.Queue()

    def handle_audio(self, audio: np.ndarray) -> None:
        self._on_status("working", "Transcribing speech...")
        text, latency = self.stt.transcribe(audio)
        print(f"[STT] ({latency:.2f}s) -> {text!r}")
        if not text:
            self._on_status("idle", "Didn't catch that. Hold Right Ctrl to speak.")
            return
        self.handle_text(text)

    def handle_text(self, text: str) -> None:
        self._on_heard(text)

        # 1. Stop command always wins — even mid-task!
        if is_stop_command(text):
            request_stop("voice command")
            self._on_tier("IDLE")
            self._on_status("stopped", "Stopped. Hold Right Ctrl to speak.")
            return

        # 2. Live correction while a task is actively running
        with self._lock:
            is_busy = self._running
        if is_busy:
            self._corrections.put(text)
            label = "Correction queued" if is_correction_phrase(text) else "Updated instruction"
            self._on_status("working", f"{label}: {text}")
            return

        with self._lock:
            self._running = True
            while not self._corrections.empty():
                try:
                    self._corrections.get_nowait()
                except queue.Empty:
                    break

        def _worker() -> None:
            try:
                outcome = route_request(
                    text=text,
                    store=self.store,
                    provider=self.provider,
                    model=self.model,
                    dry_run=self.dry_run,
                    confirm=self._confirm,
                    on_status=self._on_status,
                    on_tier=self._on_tier,
                    correction_queue=self._corrections,
                    ask_save_task=self.ask_save_task,
                )
                print(
                    f"\n[OUTCOME] tier={outcome.tier} status={outcome.status} "
                    f"ai_calls={outcome.ai_calls} saved_task={outcome.saved_task_id}"
                )
                print(f"[OUTCOME] {outcome.message}")

                state_map = {
                    "done": "done",
                    "ask_user": "confirm",
                    "stopped": "stopped",
                    "blocked": "blocked",
                    "max_steps": "error",
                    "error": "error",
                }
                extra = f" • saved #{outcome.saved_task_id}" if outcome.saved_task_id else ""
                self._on_status(state_map.get(outcome.status, "idle"), f"{outcome.message[:95]}{extra}")
            finally:
                with self._lock:
                    self._running = False

        threading.Thread(target=_worker, daemon=True).start()


def _terminal_confirm(reason: str) -> bool:
    answer = input(f"[CONFIRM] {reason}? (y/N): ").strip().lower()
    return answer in ("y", "yes", "haan", "ha")


def _print_tasks(store: TaskStore) -> None:
    tasks = store.list_tasks(enabled_only=False)
    if not tasks:
        print("No learned tasks saved yet.")
        return
    print(f"Learned tasks in {store.db_path}:")
    for t in tasks:
        status = "ENABLED" if t.enabled else "DISABLED"
        print(f"  #{t.id} [{status}] {t.intent!r} | params={t.params} | steps={len(t.steps)} | used={t.used} failed={t.failed}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Think desktop voice agent (Tier 1 + Tier 2 + Tier 3)")
    parser.add_argument("--list-tasks", action="store_true", help="List saved Tier 2 tasks and exit")
    parser.add_argument("--no-gui", action="store_true", help="Run in terminal mode without the floating bar")
    parser.add_argument("--no-save", action="store_true", help="Skip prompting to save completed tasks")
    parser.add_argument("--provider", default=None, help="Force provider: gemini | groq | openrouter")
    parser.add_argument("--model", default=None, help="Override model ID")
    parser.add_argument("--whisper-model", default=config.WHISPER_MODEL, help="Whisper model size (base, small)")
    parser.add_argument("--mic", type=int, default=None, help="Microphone device index")
    parser.add_argument("--dry-run", action="store_true", help="Print actions without executing")
    args = parser.parse_args()

    store = TaskStore()
    if args.list_tasks:
        _print_tasks(store)
        return

    executor.enable_dpi_awareness()
    stt = WhisperTranscriber(model_size=args.whisper_model)
    threading.Thread(target=executor._get_start_apps, daemon=True).start()

    if args.no_gui:
        stt.load()
        app = VoicePilotApp(
            stt=stt,
            store=store,
            provider=args.provider,
            model=args.model,
            dry_run=args.dry_run,
            ask_save_task=not args.no_save,
            confirm=_terminal_confirm,
        )
        recorder = PushToTalkRecorder(
            on_audio=app.handle_audio,
            ptt_key=config.PTT_KEY,
            stop_key=config.STOP_KEY,
            device=args.mic,
        )
        recorder.start()
        print("\nThink ready (terminal mode). Hold Right Ctrl to speak, Esc to stop, Ctrl+C to quit.")
        try:
            while True:
                time.sleep(0.2)
        except KeyboardInterrupt:
            request_stop("Ctrl+C")
        finally:
            recorder.stop()
        return

    from PySide6.QtWidgets import QApplication
    from ui.bar import VoicePilotBar

    qt_app = QApplication(sys.argv)
    qt_app.setQuitOnLastWindowClosed(True)

    recorder_ref: dict[str, PushToTalkRecorder] = {}

    def _on_quit() -> None:
        rec = recorder_ref.get("rec")
        if rec:
            rec.stop()

    bar = VoicePilotBar(on_quit=_on_quit)
    bar.show()
    bar.set_status("working", "Loading Whisper speech model...")

    app = VoicePilotApp(
        stt=stt,
        store=store,
        provider=args.provider,
        model=args.model,
        dry_run=args.dry_run,
        ask_save_task=not args.no_save,
        on_status=bar.set_status,
        on_heard=bar.set_heard,
        on_tier=bar.set_tier,
        confirm=bar.ask_confirmation,
    )

    recorder = PushToTalkRecorder(
        on_audio=app.handle_audio,
        ptt_key=config.PTT_KEY,
        stop_key=config.STOP_KEY,
        device=args.mic,
    )
    recorder_ref["rec"] = recorder

    def _init_voice() -> None:
        stt.load()
        recorder.start()
        bar.set_status("idle", f"Ready • Hold {config.PTT_KEY.upper()} • Esc to stop")

    threading.Thread(target=_init_voice, daemon=True).start()
    sys.exit(qt_app.exec())


if __name__ == "__main__":
    main()
