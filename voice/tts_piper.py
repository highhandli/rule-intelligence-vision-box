# -*- coding: utf-8 -*-
"""Small synchronous piper/aplay speaker adapter."""
from __future__ import annotations

import os
import subprocess
import threading
import time


def detect_text_language(text: str) -> str:
    cjk = 0
    latin = 0
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff":
            cjk += 1
        elif ("a" <= ch.lower() <= "z"):
            latin += 1
    if latin and not cjk:
        return "en"
    return "zh"


class PiperSpeaker:
    def __init__(self, binary, model, config, device, workdir="/tmp", timeout=20.0,
                 english_model=None, english_config=None, language="auto"):
        self.binary = binary
        self.model = model
        self.config = config
        self.device = device
        self.workdir = workdir
        self.timeout = timeout
        self.english_model = english_model
        self.english_config = english_config
        self.language = language
        self._lock = threading.Lock()
        self._counter = 0

    @classmethod
    def from_env(cls):
        return cls(
            binary=os.environ.get("PIPE_PIPER_BIN", "/home/admin/piper/piper"),
            model=os.environ.get("PIPE_PIPER_MODEL", "/home/admin/zh_CN-huayan-medium.onnx"),
            config=os.environ.get("PIPE_PIPER_CONFIG", "/home/admin/zh_CN-huayan-medium.onnx.json"),
            english_model=os.environ.get("PIPE_PIPER_EN_MODEL", "/home/admin/en_US-lessac-medium.onnx"),
            english_config=os.environ.get("PIPE_PIPER_EN_CONFIG", "/home/admin/en_US-lessac-medium.onnx.json"),
            device=os.environ.get("PIPE_TTS_DEVICE", "plughw:CARD=Device_1,DEV=0"),
            timeout=float(os.environ.get("PIPE_TTS_TIMEOUT", "20")),
            language=os.environ.get("PIPE_TTS_LANG", "auto"),
        )

    def voices(self):
        out = {}
        if os.path.isfile(self.model) and os.path.isfile(self.config):
            out["zh"] = (self.model, self.config)
        if (self.english_model and self.english_config
                and os.path.isfile(self.english_model) and os.path.isfile(self.english_config)):
            out["en"] = (self.english_model, self.english_config)
        return out

    def available(self):
        return os.path.isfile(self.binary) and os.access(self.binary, os.X_OK) and bool(self.voices())

    def select_voice(self, text):
        voices = self.voices()
        if self.language in voices:
            lang = self.language
        else:
            lang = detect_text_language(text)
        if lang not in voices:
            lang = "zh" if "zh" in voices else next(iter(voices))
        model, config = voices[lang]
        return lang, model, config

    def status(self):
        return {
            "available": self.available(),
            "binary": self.binary,
            "voices": sorted(self.voices()),
            "device": self.device,
            "language": self.language,
        }

    def speak(self, text):
        if not self.available():
            return {"status": "unavailable", "spoken": False, "reason": "piper binary/model/config missing"}
        lang, model, config = self.select_voice(text)
        with self._lock:
            self._counter += 1
            wav = os.path.join(self.workdir, "piper_voice_%d_%d.wav" % (os.getpid(), self._counter))
            started = time.time()
            try:
                synth = subprocess.run(
                    [self.binary, "-m", model, "-c", config, "-f", wav],
                    input=(text.strip() + "\n").encode("utf-8"),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=self.timeout,
                )
                if synth.returncode != 0 or not os.path.isfile(wav):
                    return {
                        "status": "synth_failed",
                        "spoken": False,
                        "voice": lang,
                        "detail": synth.stderr.decode("utf-8", "replace")[-500:],
                    }
                play = subprocess.run(
                    ["aplay", "-D", self.device, wav],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=self.timeout,
                )
                if play.returncode != 0:
                    return {
                        "status": "play_failed",
                        "spoken": False,
                        "voice": lang,
                        "detail": play.stderr.decode("utf-8", "replace")[-500:],
                    }
                return {
                    "status": "spoken",
                    "spoken": True,
                    "voice": lang,
                    "elapsed_s": round(time.time() - started, 2),
                }
            except Exception as e:
                return {"status": "error", "spoken": False, "voice": lang, "detail": repr(e)}
            finally:
                try:
                    if os.path.isfile(wav):
                        os.unlink(wav)
                except Exception:
                    pass
