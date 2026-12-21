# -*- coding: utf-8 -*-
"""Concurrency probe (runs on Pi): vision inference vs ASR decoding, alone and concurrent.

Method: a reference utterance is recorded ONCE live (user speaks into the mic),
then replayed through recognize_segment -- reproducible measurement, no dependence
on user timing during the measurement itself.

Phases:
  A baseline: 3x ASR decode alone; 1x vision inference alone
  B concurrent: vision inference looping in a background thread while 3x ASR
    decodes run in the main thread; vision wall time per inference measured too

RESULT lines are machine-greppable.
"""
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "voice"))

MIC = os.environ.get("PIPE_MIC", "plughw:2,0")
MODEL_DIR = "/home/admin/models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20"
REF_WAV = "/tmp/ref_utterance.raw"
RATE = 16000
REC_SECONDS = 4


def record_reference():
    print("RECORDING %ds -- please speak one command now" % REC_SECONDS, flush=True)
    proc = subprocess.run(
        ["arecord", "-D", MIC, "-f", "S16_LE", "-c", "1", "-r", str(RATE),
         "-t", "raw", "-d", str(REC_SECONDS)],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=REC_SECONDS + 5)
    data = proc.stdout
    with open(REF_WAV, "wb") as f:
        f.write(data)
    print("recorded %d bytes" % len(data), flush=True)
    return data


def main():
    from sherpa_ctypes import SherpaStreaming

    if not os.path.exists(REF_WAV):
        raw = record_reference()
    else:
        with open(REF_WAV, "rb") as f:
            raw = f.read()
        print("using existing reference %d bytes" % len(raw), flush=True)
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

    print("loading ASR...", flush=True)
    rec = SherpaStreaming(MODEL_DIR, threads=4)

    # sanity: what does the reference decode to
    t0 = time.time()
    ref_text = rec.recognize_segment(pcm)
    print("RESULT ref_text=%r ref_asr_s=%.2f" % (ref_text, time.time() - t0), flush=True)

    print("loading vision...", flush=True)
    from PIL import Image
    from perception.florence import Florence2Detector
    t0 = time.time()
    det = Florence2Detector()
    print("RESULT vision_load_s=%.1f" % (time.time() - t0), flush=True)
    image = Image.open(str(ROOT / "demo" / "images" / "06_room_2.jpg")).convert("RGB")

    def asr_rounds(n):
        times = []
        for _ in range(n):
            t0 = time.time()
            rec.recognize_segment(pcm)
            times.append(time.time() - t0)
        return times

    def vision_round():
        t0 = time.time()
        det.detect(image)
        return time.time() - t0

    # ---- phase A: baselines ----
    a_asr = asr_rounds(3)
    print("RESULT A_asr_alone=%s" % ",".join("%.2f" % t for t in a_asr), flush=True)
    a_vis = vision_round()
    print("RESULT A_vision_alone=%.1f" % a_vis, flush=True)

    # ---- phase B: concurrent ----
    vis_times = []
    stop = threading.Event()

    def vision_loop():
        while not stop.is_set():
            vis_times.append(vision_round())

    th = threading.Thread(target=vision_loop, daemon=True)
    th.start()
    b_asr = asr_rounds(3)
    stop.set()
    th.join(timeout=120)
    print("RESULT B_asr_concurrent=%s" % ",".join("%.2f" % t for t in b_asr), flush=True)
    print("RESULT B_vision_concurrent=%s" % ",".join("%.1f" % t for t in vis_times), flush=True)

    def avg(xs):
        return sum(xs) / len(xs) if xs else 0.0
    print("RESULT SUMMARY asr_alone=%.2f asr_concurrent=%.2f slowdown=%.1fx "
          "vision_alone=%.1f vision_concurrent=%.1f slowdown=%.1fx" % (
              avg(a_asr), avg(b_asr), avg(b_asr) / max(avg(a_asr), 0.01),
              a_vis, avg(vis_times), avg(vis_times) / max(a_vis, 0.01)), flush=True)


if __name__ == "__main__":
    main()
