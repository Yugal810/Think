"""Natural talking-back voice (ChatGPT / Gemini Live feel) using free edge-tts.

Features:
  - Natural Indian English / Hindi neural voices (default: en-IN-NeerjaNeural)
  - Incremental MP3 decoding via PyAV and sounddevice
  - Background thread so speaking never blocks actions
  - Instant barge-in: calling speaker.stop() cuts off speech mid-sentence
  - Automatic offline fallback to Windows built-in SAPI voice if internet drops
"""

from __future__ import annotations

import asyncio
import re
import subprocess
import threading
import time

import config




def clean_speech_text(text: str, max_chars: int = 320) -> str:
    """Strip markdown, URLs, and brackets so spoken replies sound natural."""
    cleaned = text or ""
    cleaned = re.sub(r"https?://\S+", "", cleaned)
    cleaned = re.sub(r"[*_`#>]+", " ", cleaned)
    cleaned = re.sub(r"\[[^\]]*\]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > max_chars:
        cut = cleaned[:max_chars].rsplit(" ", 1)[0].rstrip(".,;:")
        cleaned = f"{cut}."
    return cleaned


class Speaker:
    """Non-blocking neural TTS speaker with instant barge-in cancellation."""

    def __init__(
        self,
        enabled: bool = config.TTS_ENABLED,
        voice: str = config.TTS_VOICE,
        rate: str = config.TTS_RATE,
    ) -> None:
        self.enabled = enabled
        self.voice = voice
        self.rate = rate
        self._cache = {}
        self._gen_lock = threading.Lock()
        self._play_gen = 0
        self._stop_event = threading.Event()
        self._sapi_proc: subprocess.Popen | None = None

    def stop(self) -> None:
        """Immediately cut off any active speech (for barge-in or Esc/ruko)."""
        with self._gen_lock:
            self._play_gen += 1
        self._stop_event.set()
        proc = self._sapi_proc
        self._sapi_proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass

    def speak(self, text: str, on_finished=None) -> None:
        """Speak text asynchronously, interrupting any previous utterance."""
        if not self.enabled:
            return
        cleaned = clean_speech_text(text)
        if not cleaned:
            return

        self.stop()
        with self._gen_lock:
            my_gen = self._play_gen
        self._stop_event.clear()

        def play():
            parts = re.split(r"(?<=[.!?])\s+", cleaned, maxsplit=2) if len(cleaned) > 100 else [cleaned]
            for part in parts:
                if self._is_cancelled(my_gen):
                    return
                self._run_utterance(part, my_gen)
            if on_finished and not self._is_cancelled(my_gen):
                on_finished()

        threading.Thread(
            target=play,
            daemon=True,
        ).start()

    def _is_cancelled(self, my_gen: int) -> bool:
        with self._gen_lock:
            return self._stop_event.is_set() or my_gen != self._play_gen

    def _run_utterance(self, text: str, my_gen: int) -> None:
        if config.PRIVATE_MODE:
            self._speak_sapi_offline(text, my_gen)
            return
        try:
            asyncio.run(self._stream(text, my_gen))
        except Exception as exc:
            if not self._is_cancelled(my_gen):
                print(f"[TTS] Streaming unavailable ({type(exc).__name__}), using Windows voice.")
                self._speak_sapi_offline(text, my_gen)

    async def _stream(self, text, my_gen):
        import av
        import edge_tts
        import sounddevice as sd

        key = (self.voice, self.rate, text)
        with self._gen_lock:
            cached = self._cache.get(key)

        async def chunks():
            if cached:
                yield cached
            else:
                comm = edge_tts.Communicate(text=text, voice=key[0], rate=key[1])
                async for chunk in comm.stream():
                    if chunk["type"] == "audio":
                        yield chunk["data"]
            yield b""  # flush the parser

        codec = av.CodecContext.create("mp3", "r")
        pcm = av.AudioResampler(format="s16", layout="mono", rate=24000)
        data = bytearray()
        output = None
        try:
            async for chunk in chunks():
                if self._is_cancelled(my_gen):
                    return
                if not cached and len(text) <= 64:
                    data.extend(chunk)
                for packet in codec.parse(chunk):
                    for frame in codec.decode(packet):
                        for samples in pcm.resample(frame):
                            if self._is_cancelled(my_gen):
                                return
                            if output is None:
                                output = sd.RawOutputStream(samplerate=24000, channels=1,
                                                            dtype="int16", latency="low")
                                output.start()
                            output.write(samples.to_ndarray().tobytes())
            if output is None:
                raise RuntimeError("No audio frames")
            if data:
                with self._gen_lock:
                    if len(self._cache) >= 16:
                        self._cache.pop(next(iter(self._cache)))
                    self._cache[key] = bytes(data)
        finally:
            if output is not None:
                try:
                    if self._is_cancelled(my_gen):
                        output.abort()
                    else:
                        output.stop()
                finally:
                    output.close()

    def _speak_sapi_offline(self, text: str, my_gen: int) -> None:
        if self._is_cancelled(my_gen):
            return
        safe_text = text.replace("'", "''")
        ps = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$s.Speak('{safe_text}')"
        )
        try:
            proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
                creationflags=subprocess.CREATE_NO_WINDOW,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._sapi_proc = proc
            while proc.poll() is None:
                if self._is_cancelled(my_gen):
                    proc.terminate()
                    break
                time.sleep(0.05)
        except Exception:
            pass
        finally:
            if self._sapi_proc is not None and self._sapi_proc.poll() is not None:
                self._sapi_proc = None
