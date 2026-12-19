"""Local speech-to-text using faster-whisper (CPU, int8, built-in VAD)."""

from __future__ import annotations

import os
import threading
import time

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
from faster_whisper import WhisperModel

import config


class WhisperTranscriber:
    """Loads Whisper once and reuses it across commands to protect 8 GB RAM."""

    def __init__(
        self,
        model_size: str = config.WHISPER_MODEL,
        compute_type: str = config.WHISPER_COMPUTE_TYPE,
        prompt: str = config.HINGLISH_PROMPT,
    ) -> None:
        self.model_size = model_size
        self.compute_type = compute_type
        self.prompt = prompt
        self._model: WhisperModel | None = None
        self._lock = threading.Lock()

    def load(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            t0 = time.monotonic()
            print(f"[STT] Loading faster-whisper '{self.model_size}' ({self.compute_type}, CPU)...")
            self._model = WhisperModel(
                self.model_size,
                device="cpu",
                compute_type=self.compute_type,
            )
            print(f"[STT] Model loaded in {time.monotonic() - t0:.2f}s.")

    def transcribe(self, audio: np.ndarray) -> tuple[str, float]:
        """Return (transcribed_text, latency_seconds)."""
        self.load()
        assert self._model is not None

        t0 = time.monotonic()
        with self._lock:
            segments, _info = self._model.transcribe(
                audio,
                beam_size=1,
                temperature=0.0,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 400},
                no_speech_threshold=0.6,
                compression_ratio_threshold=2.2,
                log_prob_threshold=-1.0,
                initial_prompt=self.prompt,
                condition_on_previous_text=False,
            )
            text = " ".join(seg.text.strip() for seg in segments).strip()
        # Guard against rare short-loop prompt hallucinations
        if text and len(text) > 120:
            chunks = [c.strip() for c in text.replace("?", ".").replace("!", ".").split(".") if c.strip()]
            if len(chunks) >= 4 and len(set(c.lower() for c in chunks)) <= 2:
                return "", time.monotonic() - t0
        return text, time.monotonic() - t0
