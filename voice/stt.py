"""Speech-to-text: ultra-fast free Groq Whisper (if GROQ_API_KEY is set), else local faster-whisper.

Groq Whisper (whisper-large-v3-turbo) transcribes in ~0.3s and handles Indian names
& Hinglish much better than local 'base'. If no Groq key is set or the network drops,
it seamlessly falls back to local CPU faster-whisper (int8, built-in VAD).
"""

from __future__ import annotations

import io
import os
import threading
import time
import wave

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
from faster_whisper import WhisperModel

import config


def audio_to_wav_bytes(audio: np.ndarray, sample_rate: int = 16000) -> bytes:
    """Convert float32 mono audio [-1..1] into compact 16-bit PCM WAV bytes."""
    clipped = np.clip(audio, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


class WhisperTranscriber:
    """Fast hybrid STT: Groq cloud Whisper (optional, free) + local faster-whisper fallback."""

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
        self._groq_client = None
        self._lock = threading.Lock()

    def _use_groq(self) -> bool:
        return not config.PRIVATE_MODE and bool(config.GROQ_API_KEY)

    def _get_groq_client(self):
        if self._groq_client is None:
            from groq import Groq

            self._groq_client = Groq(api_key=config.GROQ_API_KEY, timeout=12, max_retries=0)
        return self._groq_client

    def load(self) -> None:
        if self._use_groq():
            self._get_groq_client()
            print(f"[STT] Using fast Groq Whisper ({config.GROQ_STT_MODEL}) with local fallback.")
            return
        self._load_local()

    def _load_local(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            t0 = time.monotonic()
            print(f"[STT] Loading faster-whisper '{self.model_size}' ({self.compute_type}, CPU)...")
            self._model = WhisperModel(
                self.model_size,
                local_files_only=config.PRIVATE_MODE,
                device="cpu",
                compute_type=self.compute_type,
            )
            print(f"[STT] Model loaded in {time.monotonic() - t0:.2f}s.")

    def _transcribe_groq(self, audio: np.ndarray) -> str:
        wav_bytes = audio_to_wav_bytes(audio)
        client = self._get_groq_client()
        result = client.audio.transcriptions.create(
            file=("speech.wav", wav_bytes),
            model=config.GROQ_STT_MODEL,
            prompt=self.prompt,
            temperature=0.0,
        )
        return (getattr(result, "text", None) or "").strip()

    def transcribe(self, audio: np.ndarray) -> tuple[str, float]:
        """Return (transcribed_text, latency_seconds)."""
        if self._use_groq():
            t0 = time.monotonic()
            try:
                text = self._transcribe_groq(audio)
                return text, time.monotonic() - t0
            except Exception as exc:
                print(f"[STT] Groq Whisper failed ({exc}), falling back to local model...")

        self._load_local()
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
