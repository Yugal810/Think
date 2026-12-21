"""Think desktop app: Floating Bar + Voice + Talking Replies + 3-Tier Router.

Usage:
    python main.py                         # Launch floating bar + push-to-talk + voice replies
    python main.py --mute                  # Silent mode (no spoken replies)
    python main.py --voice hi-IN-SwaraNeural  # Choose a Hindi/Hinglish voice
    python main.py --whisper-model small   # Better local accuracy if not using Groq Whisper
    python main.py --list-tasks            # Show all learned tasks saved in SQLite
    python main.py --no-gui                # Terminal-only mode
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
from actions.stop import request_stop, generation, begin_request, is_stopped, StoppedError, paused
from brain.instant import is_stop_command
from brain.router import route_request
from brain.session import Lifecycle, Conversation, Metrics
from memory.store import TaskStore
from voice.recorder import PushToTalkRecorder
from voice.stt import WhisperTranscriber
from voice.tts import Speaker


class VoicePilotApp:
    def __init__(
        self,
        stt: WhisperTranscriber,
        store: TaskStore,
        speaker: Speaker | None = None,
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
        self.speaker = speaker or Speaker(enabled=False)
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
        self._context = None
        self.lifecycle = Lifecycle()
        self.conversation = Conversation()
        self.metrics = Metrics()
        self.follow_up = None
        self.cancel_prompt = None
        self._corrections: queue.Queue[str] = queue.Queue()

    def _confirm_with_voice(self, reason: str) -> bool:
        if self._confirm is None or is_stopped() or not self._corrections.empty():
            return False
        self.lifecycle.move("confirming")
        self.speaker.speak("Please review the action on screen.")
        try:
            return self._confirm(reason) and not is_stopped() and self._corrections.empty()
        finally:
            self.lifecycle.move("executing")

    def handle_audio(self, audio: np.ndarray, ticket=None) -> None:
        ticket = generation() if ticket is None else ticket
        if ticket != generation():
            return
        self._on_status("working", "Transcribing speech...")
        try:
            text, latency = self.stt.transcribe(audio)
        except Exception as exc:
            self._on_status("error", f"Speech recognition failed: {type(exc).__name__}")
            return
        if ticket != generation():
            return
        print(f"[STT] ({latency:.2f}s) -> {text!r}")
        if not text:
            self._on_status("idle", "Didn't catch that. Hold Right Ctrl to speak.")
            return
        self.handle_text(text, ticket)

    def handle_text(self, text: str, ticket=None) -> None:
        ticket = generation() if ticket is None else ticket
        self._on_heard(text)

        # 1. Stop command always wins — cuts off voice & running actions immediately!
        if is_stop_command(text):
            request_stop("voice command")
            self._context = None
            self.speaker.stop()
            self._on_tier("IDLE")
            self._on_status("stopped", "Stopped. Hold Right Ctrl to speak.")
            self.speaker.speak("Stopped.")
            return

        # 2. Live correction while a task is actively running
        with self._lock:
            if ticket != generation():
                return
            if self._running:
                if self.lifecycle.state in self.lifecycle.terminal:
                    self._corrections.put(text)
                    return
                control = text.strip().lower().rstrip(".!")
                if control in {"pause", "wait", "continue", "resume"}:
                    if control in {"pause", "wait"}:
                        self.lifecycle.move("paused")
                        paused.set()
                        self._on_status("working", "Paused. Say resume or press Esc.")
                    else:
                        self.lifecycle.resume()
                        paused.clear()
                        self._on_status("working", "Resuming...")
                    return
                self._corrections.put(text)
                if self.cancel_prompt:
                    self.cancel_prompt()
                self._on_status("working", "Updated instruction queued")
                return
            if not begin_request(ticket):
                return
            raw_request = text
            context = self._context
            self._context = None
            if context and context[0] == ticket and time.monotonic() < context[1]:
                text = f"Earlier request: {context[2]}\nClarification: {context[3]}\nUser reply: {text}"
            self.lifecycle.move("planning")
            self._running = True
            while not self._corrections.empty():
                try:
                    self._corrections.get_nowait()
                except queue.Empty:
                    break

        def _worker() -> None:
            started = time.monotonic()
            try:
                outcome = route_request(
                    text=text,
                    store=self.store,
                    provider=self.provider,
                    model=self.model,
                    dry_run=self.dry_run,
                    confirm=self._confirm_with_voice if self._confirm is not None else None,
                    on_status=self._on_status,
                    on_tier=self._on_tier,
                    correction_queue=self._corrections,
                    ask_save_task=self.ask_save_task,
                    conversation=self.conversation.recent(ticket),
                    phase=self.lifecycle.move,
                )
                if is_stopped():
                    raise StoppedError()
                print(f"[TIMING] {outcome.tier} request {time.monotonic() - started:.2f}s")
                self.lifecycle.move(outcome.status)
                if outcome.status in {"done", "ask_user"} and not self.dry_run:
                    self.conversation.remember(ticket, raw_request, outcome.message)
                if outcome.status == "ask_user" and not outcome.message.startswith("Blocked"):
                    self._context = (ticket, time.monotonic() + 45, text[-500:], outcome.message[:300])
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

                # Natural spoken reply (just like ChatGPT / Gemini Voice!)
                if outcome.status in ("done", "ask_user", "blocked", "error", "max_steps"):
                    spoken = outcome.message
                    if spoken.lower().startswith("done: "):
                        spoken = spoken[6:]
                    if self.follow_up and self._context and outcome.status == "ask_user":
                        def listen():
                            if ticket == generation() and self._context:
                                self._on_status("listening", "Listening for a reply (5 seconds)")
                                self.follow_up(ticket)
                                if self._context and ticket == generation():
                                    self._on_status("idle", "Hold Right Ctrl to reply.")
                        self.speaker.speak(spoken, on_finished=listen)
                    else:
                        self.speaker.speak(spoken)
            except StoppedError:
                if self.lifecycle.state not in self.lifecycle.terminal:
                    self.lifecycle.move("stopped")
                self._on_status("stopped", "Stopped.")
            except Exception as exc:
                if self.lifecycle.state not in self.lifecycle.terminal:
                    self.lifecycle.move("error")
                self._on_status("error", f"Task failed: {type(exc).__name__}")
            finally:
                with self._lock:
                    self._running = False
                    updates = []
                    while not self._corrections.empty():
                        updates.append(self._corrections.get_nowait())
                if updates and generation() == ticket:
                    self.handle_text(" ".join(updates), ticket)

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
    parser = argparse.ArgumentParser(description="Think desktop voice agent (Tier 1 + Tier 2 + Tier 3 + TTS)")
    parser.add_argument("--list-tasks", action="store_true", help="List saved Tier 2 tasks and exit")
    parser.add_argument("--no-gui", action="store_true", help="Run in terminal mode without the floating bar")
    parser.add_argument("--no-save", action="store_true", help="Skip prompting to save completed tasks")
    parser.add_argument("--mute", action="store_true", help="Disable spoken replies")
    parser.add_argument("--voice", default=config.TTS_VOICE, help="edge-tts voice name (e.g. en-IN-NeerjaNeural)")
    parser.add_argument("--provider", default=None, help="Force provider: gemini | groq | openrouter")
    parser.add_argument("--model", default=None, help="Override model ID")
    parser.add_argument("--whisper-model", default=config.WHISPER_MODEL, help="Local Whisper model size (base, small)")
    parser.add_argument("--mic", type=int, default=None, help="Microphone device index")
    parser.add_argument("--dry-run", action="store_true", help="Print actions without executing")
    parser.add_argument("--private", action="store_true", help="Cached local speech, Windows TTS and local launches only")
    parser.add_argument("--debug-logs", action="store_true", help="Save sensitive screenshots and action traces")
    parser.add_argument("--auto-listen", action="store_true", help="Listen for five seconds after spoken clarifications")
    parser.add_argument("--window-only", action="store_true", help="Capture only the foreground window rectangle")
    parser.add_argument("--wake-phrase", help="Opt in to continuous local recognition on the Windows default microphone")
    prefs = config.load_settings()
    parser.set_defaults(window_only=prefs.get("window", False), voice=prefs.get("voice", config.TTS_VOICE),
                        auto_listen=prefs.get("follow", False), no_save=not prefs.get("learning", True),
                        mute=not prefs.get("speech", True))
    args = parser.parse_args()
    config.ACTIVE_WINDOW_ONLY = args.window_only
    config.PRIVATE_MODE = args.private
    config.DEBUG_LOGS = args.debug_logs and not args.private

    store = TaskStore()
    if not args.private and not args.no_save and not args.list_tasks and not args.dry_run:
        store.consolidate()
    if args.list_tasks:
        _print_tasks(store)
        return

    executor.enable_dpi_awareness()
    stt = WhisperTranscriber(model_size=args.whisper_model)
    speaker = Speaker(enabled=(config.TTS_ENABLED and not args.mute), voice=args.voice, rate=prefs.get("rate", config.TTS_RATE))
    threading.Thread(target=executor._get_start_apps, daemon=True).start()
    from brain.llm import prewarm_clients
    if not args.private:
        threading.Thread(target=prewarm_clients, daemon=True).start()

    from voice.wake import WakeListener
    wake = None
    if args.no_gui:
        app = VoicePilotApp(
            stt=stt,
            store=store,
            speaker=speaker,
            provider=args.provider,
            model=args.model,
            dry_run=args.dry_run,
            ask_save_task=not args.no_save,
            confirm=_terminal_confirm,
        )
        recorder = PushToTalkRecorder(
            on_audio=app.handle_audio,
            on_press_start=speaker.stop,
            ptt_key=config.PTT_KEY,
            stop_key=config.STOP_KEY,
            device=args.mic,
        )
        if args.auto_listen:
            app.follow_up = recorder.listen_once
        recorder.start()
        if args.wake_phrase:
            wake = WakeListener(args.wake_phrase, recorder, app)
            wake.start()
        print("\nThink ready (terminal mode). Hold Right Ctrl to speak, Esc to stop, Ctrl+C to quit.")
        try:
            while True:
                time.sleep(0.2)
        except KeyboardInterrupt:
            speaker.stop()
            request_stop("Ctrl+C")
        finally:
            if wake:
                wake.stop()
            recorder.stop()
        return

    from PySide6.QtWidgets import QApplication
    from ui.bar import VoicePilotBar

    qt_app = QApplication(sys.argv)
    qt_app.setQuitOnLastWindowClosed(True)

    recorder_ref: dict[str, PushToTalkRecorder] = {}

    def _on_stop() -> None:
        speaker.stop()

    def _on_quit() -> None:
        if wake:
            wake.stop()
        speaker.stop()
        rec = recorder_ref.get("rec")
        if rec:
            rec.stop()

    bar = VoicePilotBar(on_stop=_on_stop, on_quit=_on_quit)
    bar.show()
    from ui.tray import create_tray
    bar.set_status("working", "Loading speech engine...")

    app = VoicePilotApp(
        stt=stt,
        store=store,
        speaker=speaker,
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
        on_press_start=speaker.stop,
        ptt_key=config.PTT_KEY,
        stop_key=config.STOP_KEY,
        device=args.mic,
    )
    app.cancel_prompt = bar.cancel_pending
    tray = create_tray(bar, store, speaker, app, recorder)
    recorder_ref["rec"] = recorder
    if args.auto_listen:
        app.follow_up = recorder.listen_once

    if args.wake_phrase:
        wake = WakeListener(args.wake_phrase, recorder, app)
        tray.setToolTip(tray.toolTip() + " | Wake microphone enabled")
        qt_app.aboutToQuit.connect(wake.stop)

    def _init_voice() -> None:
        recorder.start()
        bar.set_status("idle", f"{'Local' if args.private else 'Cloud enabled'} • Hold {config.PTT_KEY.upper()} • Esc to stop")
        speaker.speak("Think is ready.")
        if wake:
            wake.start()

    threading.Thread(target=_init_voice, daemon=True).start()
    sys.exit(qt_app.exec())


if __name__ == "__main__":
    main()
