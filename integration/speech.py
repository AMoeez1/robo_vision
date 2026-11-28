"""Spoken instructions through Windows' built-in speech (no extra packages, non-blocking)."""
import subprocess
import sys
import time
import config

CREATE_NO_WINDOW = 0x08000000


class Speaker:
    REPEAT_S = 8.0

    def __init__(self):
        self.enabled = config.VOICE_DEFAULT
        self._proc = None
        self._text, self._t = "", 0.0

    def say(self, text):
        if not self.enabled or not sys.platform.startswith("win"):
            return
        now = time.time()
        if self._proc is not None and self._proc.poll() is None:
            return
        if now - self._t < config.VOICE_COOLDOWN_S or (text == self._text and now - self._t < self.REPEAT_S):
            return
        safe = "".join(ch for ch in text if ch.isalnum() or ch in " .,!?-").replace("'", "")
        cmd = ("Add-Type -AssemblyName System.Speech; "
               f"(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{safe}')")
        try:
            self._proc = subprocess.Popen(["powershell", "-NoProfile", "-Command", cmd], creationflags=CREATE_NO_WINDOW)
            self._text, self._t = text, now
        except Exception:
            self.enabled = False