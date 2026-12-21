"""Energy-based VAD segmentation ported from voice-box vad_asr_service.py.

Same proven constants; audioop replaced with numpy (audioop is removed
in Python 3.13 and deprecated since 3.11).
"""
import numpy as np

RATE = 16000
FRAME_MS = 100
FRAME_SAMPLES = int(RATE * FRAME_MS / 1000)
PRE_ROLL_FRAMES = 5
START_FRAMES = 3            # consecutive voiced frames to open a segment
END_SILENCE_FRAMES = 7      # consecutive silent frames to close it
MIN_SEGMENT_FRAMES = 6      # shorter segments are noise, dropped
MAX_SEGMENT_FRAMES = 60     # 6 s hard cap per segment


def frame_rms(pcm16: np.ndarray) -> float:
    if pcm16.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(pcm16.astype(np.float32) ** 2)))


class VadSegmenter:
    """Feed int16 numpy frames of FRAME_SAMPLES; emits closed segments."""

    def __init__(self, energy_threshold=500.0):
        self.threshold = energy_threshold
        self.pre_roll = []
        self.current = []
        self.voiced_run = 0
        self.silence_run = 0
        self.open = False

    def feed(self, frame: np.ndarray):
        """Returns a complete segment (list of frames) or None."""
        voiced = frame_rms(frame) > self.threshold
        closed = None
        if not self.open:
            self.pre_roll.append(frame)
            if len(self.pre_roll) > PRE_ROLL_FRAMES:
                self.pre_roll.pop(0)
            if voiced:
                self.voiced_run += 1
                if self.voiced_run >= START_FRAMES:
                    self.open = True
                    self.current = list(self.pre_roll)
                    self.silence_run = 0
            else:
                self.voiced_run = 0
        else:
            self.current.append(frame)
            if voiced:
                self.silence_run = 0
            else:
                self.silence_run += 1
            if self.silence_run >= END_SILENCE_FRAMES or len(self.current) >= MAX_SEGMENT_FRAMES:
                if len(self.current) >= MIN_SEGMENT_FRAMES:
                    closed = self.current
                self.current = []
                self.open = False
                self.voiced_run = 0
                self.silence_run = 0
        return closed

    @staticmethod
    def segment_to_f32(frames) -> np.ndarray:
        pcm = np.concatenate(frames).astype(np.float32) / 32768.0
        return pcm
