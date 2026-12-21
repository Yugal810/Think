"""Push-to-talk microphone recorder + global emergency stop hotkey listener."""

from __future__ import annotations

import threading
import time
from typing import Callable

import numpy as np
import sounddevice as sd
from pynput import keyboard

import config
from actions.stop import request_stop, generation

SAMPLE_RATE = 16000
CHANNELS = 1
MIN_DURATION_SEC = 0.25
MAX_DURATION_SEC = 15.0
SILENCE_PEAK_THRESHOLD = 0.015


def list_microphones() -> list[tuple[int, str]]:
    """Return (device_index, device_name) for available input devices."""
    devices = []
    for idx, info in enumerate(sd.query_devices()):
        if info.get("max_input_channels", 0) > 0:
            devices.append((idx, info.get("name", f"Device {idx}")))
    return devices


def _resolve_key(key_name: str) -> keyboard.Key | keyboard.KeyCode:
    name = key_name.strip().lower()
    if hasattr(keyboard.Key, name):
        return getattr(keyboard.Key, name)
    if len(name) == 1:
        return keyboard.KeyCode.from_char(name)
    raise ValueError(f"Unsupported key name in config: {key_name!r}")


def _keys_match(pressed: keyboard.Key | keyboard.KeyCode, target: keyboard.Key | keyboard.KeyCode) -> bool:
    if pressed == target:
        return True
    if isinstance(pressed, keyboard.KeyCode) and isinstance(target, keyboard.KeyCode):
        return (pressed.char or "").lower() == (target.char or "").lower()
    return False


class PushToTalkRecorder:
    """Hold PTT_KEY (default F9) to record audio; press STOP_KEY (default Esc) to stop actions."""

    def __init__(
        self,
        on_audio: Callable[[np.ndarray, int], None],
        on_press_start: Callable[[], None] | None = None,
        ptt_key: str = config.PTT_KEY,
        stop_key: str = config.STOP_KEY,
        sample_rate: int = SAMPLE_RATE,
        device: int | None = None,
    ) -> None:
        self.on_audio = on_audio
        self.on_press_start = on_press_start
        self.ptt_key_name = ptt_key
        self.stop_key_name = stop_key
        self.ptt_key = _resolve_key(ptt_key)
        self.stop_key = _resolve_key(stop_key)
        self.sample_rate = sample_rate
        self.device = device

        self._lock = threading.Lock()
        self._recording = False
        self._chunks: list[np.ndarray] = []
        self._stream: sd.InputStream | None = None
        self._start_time = 0.0
        self._listener: keyboard.Listener | None = None

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        if status:
            print(f"[MIC] {status}")
        with self._lock:
            if self._recording:
                self._chunks.append(indata.copy())

    def _start_recording(self) -> None:
        with self._lock:
            if self._recording:
                return  # Ignore OS key-repeat events while holding the hotkey
            self._chunks = []
            self._ticket = generation()
            self._recording = True
            self._start_time = time.monotonic()

        # Instant barge-in hook (cuts off TTS voice the moment you press Right Ctrl!)
        if self.on_press_start is not None:
            try:
                self.on_press_start()
            except Exception:
                pass

        try:
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=CHANNELS,
                dtype="float32",
                device=self.device,
                callback=self._audio_callback,
            )
            self._stream.start()
            print(f"\n[MIC] Listening... (release {self.ptt_key_name.upper()} when done)")
        except Exception as exc:
            with self._lock:
                self._recording = False
            print(f"[MIC] Could not start microphone: {exc}")

    def _stop_recording(self) -> None:
        with self._lock:
            if not self._recording:
                return
            self._recording = False
            stream = self._stream
            self._stream = None
            ticket = self._ticket
            chunks = self._chunks
            self._chunks = []
            duration = time.monotonic() - self._start_time

        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

        if not chunks or duration < MIN_DURATION_SEC:
            print("[MIC] Too short, ignored.")
            return

        audio = np.concatenate(chunks, axis=0).flatten().astype(np.float32)
        peak = float(np.max(np.abs(audio)))
        rms = float(np.sqrt(np.mean(audio ** 2)))
        print(f"[MIC] Captured {duration:.2f}s (peak={peak:.3f}, rms={rms:.4f}).")
        if peak < SILENCE_PEAK_THRESHOLD:
            print("[MIC] Audio is nearly silent — check your microphone/mute button or speak louder.")
            return
        if duration > MAX_DURATION_SEC:
            print(f"[MIC] Trimming audio to first {MAX_DURATION_SEC:.0f}s.")
            audio = audio[: int(MAX_DURATION_SEC * self.sample_rate)]
        print("[MIC] Transcribing...")
        threading.Thread(target=self.on_audio, args=(audio, ticket), daemon=True).start()

    def listen_once(self, ticket, seconds=5.0):
        """Capture one bounded reply after an opt-in question."""
        with self._lock:
            if self._recording or ticket != generation():
                return
        self._start_recording()
        with self._lock:
            started = self._start_time
        while time.monotonic() - started < seconds:
            with self._lock:
                if not self._recording or started != self._start_time:
                    return
            if ticket != generation():
                break
            time.sleep(0.05)
        self._stop_recording()

    def _on_press(self, key: keyboard.Key | keyboard.KeyCode) -> None:
        if _keys_match(key, self.stop_key):
            if self.on_press_start:
                self.on_press_start()
            request_stop(f"{self.stop_key_name.upper()} pressed")
            self._stop_recording()
            return
        if _keys_match(key, self.ptt_key):
            self._start_recording()

    def _on_release(self, key: keyboard.Key | keyboard.KeyCode) -> None:
        if _keys_match(key, self.ptt_key):
            self._stop_recording()

    def start(self) -> None:
        if self._listener is not None:
            return
        self._listener = keyboard.Listener(
            on_press=self._on_press,
            on_release=self._on_release,
        )
        self._listener.start()

    def stop(self) -> None:
        request_stop("Recorder shutdown")
        self._stop_recording()
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
