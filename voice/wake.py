"""Opt-in Windows speech grammar. No audio is returned by the detector."""
import os
import subprocess
import threading
from actions.stop import generation

_GRAMMAR = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$engine = New-Object System.Speech.Recognition.SpeechRecognitionEngine
try {
    $builder = New-Object System.Speech.Recognition.GrammarBuilder
    $builder.Culture = $engine.RecognizerInfo.Culture
    $builder.Append($env:THINK_WAKE_PHRASE)
    $engine.LoadGrammar([System.Speech.Recognition.Grammar]::new($builder))
    $engine.SetInputToDefaultAudioDevice()
    Write-Output 'ready'
    while (Get-Process -Id $env:THINK_PARENT_PID -ErrorAction SilentlyContinue) {
        $result = $engine.Recognize([TimeSpan]::FromSeconds(2))
        if ($result -and $result.Confidence -ge 0.85) { Write-Output 'wake' }
    }
} finally { $engine.Dispose() }
"""


class WakeListener:
    def __init__(self, phrase, recorder, app):
        self.phrase = phrase
        self.recorder = recorder
        self.app = app
        self.process = None

    def start(self):
        self.process = subprocess.Popen(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", _GRAMMAR],
            env=dict(os.environ, THINK_WAKE_PHRASE=self.phrase, THINK_PARENT_PID=str(os.getpid())),
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self):
        for line in self.process.stdout:
            if line.strip() == "ready":
                self.app._on_status("idle", "Local wake microphone on")
            elif line.strip() == "wake" and not self.app._running:
                ticket = generation()
                self.app._on_status("listening", "Wake detected. Listening for five seconds.")
                self.recorder.listen_once(ticket)
        if self.process.wait() != 0:
            self.app._on_status("error", "Wake recognition unavailable. Hold Right Ctrl instead.")

    def stop(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()
