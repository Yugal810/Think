"""Unit tests for TTS text sanitization, barge-in cancellation, and WAV encoding for Groq STT."""

import io
import wave

import numpy as np

from voice.stt import audio_to_wav_bytes
from voice.tts import Speaker, clean_speech_text


def test_clean_speech_text_strips_markdown_urls_and_brackets() -> None:
    raw = "**Done!** Opened [1] Chrome at https://example.com/long/url `ok`."
    cleaned = clean_speech_text(raw)
    assert "https://" not in cleaned
    assert "[1]" not in cleaned
    assert "**" not in cleaned
    assert "`" not in cleaned
    assert "Done!" in cleaned
    assert "Chrome" in cleaned


def test_clean_speech_text_truncates_cleanly() -> None:
    long_text = "word " * 120
    out = clean_speech_text(long_text, max_chars=80)
    assert len(out) <= 82
    assert out.endswith(".")


def test_speaker_disabled_is_noop() -> None:
    sp = Speaker(enabled=False)
    sp.speak("Hello world")
    sp.stop()


def test_audio_to_wav_bytes_valid_16k_mono_pcm() -> None:
    tone = np.zeros(1600, dtype=np.float32)  # 0.1s at 16kHz
    wav_bytes = audio_to_wav_bytes(tone, sample_rate=16000)
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.getnframes() == 1600
