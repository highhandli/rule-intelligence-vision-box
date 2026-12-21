# -*- coding: utf-8 -*-
"""VAD-driven voice pipeline v2 — utterance segmentation owned by OUR VAD.

arecord capture → VadSegmenter (T113-proven constants) → ctypes persistent
zipformer recognizer (one fresh stream per segment, enable_endpoint=0) →
home_voice_rules engine → device action JSON to stdout.

Noise floor is auto-calibrated at startup: first 2 s assumed quiet, threshold
set to floor * 2.5 (bounded [300, 1500]). Per-frame RMS + decisions go to
/tmp/pipe.dbg so every segment boundary is auditable.
"""
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from voice.vad import VadSegmenter, FRAME_SAMPLES, RATE
from voice.sherpa_ctypes import SherpaStreaming

MIC = os.environ.get("PIPE_MIC", "plughw:2,0")
MODEL_DIR = os.environ.get("PIPE_MODEL",
                           "/home/admin/models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20")
HOTWORDS = os.environ.get("PIPE_HOTWORDS", "/home/admin/voice-hotwords.txt")
OUT_PATH = os.environ.get("PIPE_OUT", "/tmp/pipe.out")
DBG_PATH = os.environ.get("PIPE_DBG", "/tmp/pipe.dbg")

dbg = open(DBG_PATH, "w", buffering=1)
out = open(OUT_PATH, "w", buffering=1)


def logd(msg):
    dbg.write("%.3f %s\n" % (time.time(), msg))


def emit(obj):
    out.write(json.dumps(obj, ensure_ascii=False) + "\n")


def main():
    logd("pipeline_vad starting")
    rec = SherpaStreaming(MODEL_DIR, threads=4,
                          hotwords_file=HOTWORDS if os.path.exists(HOTWORDS) else None,
                          hotwords_score=2.0)
    logd("recognizer loaded")

    try:
        here = os.path.dirname(os.path.abspath(__file__))
        sys.path.insert(0, os.path.join(here, '..', 'engine'))
        sys.path.insert(0, here)
        import home_voice_rules
        engine = home_voice_rules.HomeVoiceRuleEngine(
            config_path=os.path.join(here, 'home_voice_rules.json'))
    except Exception as e:
        engine = None
        logd("engine import failed: %r" % e)
    logd("engine=%s" % ("up" if engine else "none"))

    proc = subprocess.Popen(
        ["arecord", "-D", MIC, "-f", "S16_LE", "-c", "1", "-r", str(RATE), "-t", "raw"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    logd("arecord pid=%d" % proc.pid)

    # ---- noise floor calibration: first 2 s assumed quiet ----
    calib = []
    while sum(len(c) for c in calib) < 2 * RATE:
        chunk = proc.stdout.read(FRAME_SAMPLES * 2)
        if not chunk:
            break
        calib.append(np.frombuffer(chunk, dtype=np.int16))
    floor = float(np.sqrt(np.mean(np.concatenate(calib).astype(np.float32) ** 2)))
    threshold = min(1500.0, max(300.0, floor * 2.5))
    logd("noise_floor=%.1f threshold=%.1f" % (floor, threshold))
    emit({"type": "calibration", "noise_floor": round(floor, 1), "threshold": round(threshold, 1)})

    seg = VadSegmenter(energy_threshold=threshold)
    frame_bytes = FRAME_SAMPLES * 2
    nseg = 0
    while True:
        raw = proc.stdout.read(frame_bytes)
        if len(raw) < frame_bytes:
            logd("capture EOF/short (%d)" % len(raw))
            time.sleep(0.05)
            continue
        frame = np.frombuffer(raw, dtype=np.int16)
        closed = seg.feed(frame)
        if closed is not None:
            nseg += 1
            pcm = VadSegmenter.segment_to_f32(closed)
            dur = len(pcm) / RATE
            t0 = time.time()
            text = rec.recognize_segment(pcm)
            logd("seg%d dur=%.2fs asr=%.2fs text=%r" % (nseg, dur, time.time() - t0, text))
            if not text:
                continue
            item = {"type": "utterance", "text": text, "dur": round(dur, 2)}
            if engine is not None:
                try:
                    res = engine.process(text)
                    if res:
                        item["engine"] = res
                except Exception as e:
                    item["engine_error"] = repr(e)
                    logd("engine error: %r" % e)
            emit(item)


if __name__ == "__main__":
    main()
