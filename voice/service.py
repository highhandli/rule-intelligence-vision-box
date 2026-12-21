"""Voice service: capture -> VAD -> zipformer ASR -> text interface.

The text output plugs into the engine's existing text session
(ROADMAP: voice integration is text-interface plug-and-play — the voice
layer never needs to know anything about vision).

Usage on Pi:
    python3 -m voice.service --model-dir /opt/models/sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23

Without --engine, recognized text is printed as JSONL (smoke mode).
With --engine, text is forwarded to the rule-intelligence session and
the engine's answer is printed (TTS hook point).
"""
import argparse
import json
import subprocess
import sys
import threading
import time

import numpy as np

from voice.vad import VadSegmenter, RATE, FRAME_SAMPLES
from voice.asr_zipformer import StreamingAsr, MODEL_DIR_DEFAULT

CAPTURE_RATE = 16000  # use hw-plugged rate if the mic is 48k-only; see --capture-rate


def capture_frames(capture_rate, device=None):
    """Yield int16 frames from arecord (ALSA). Zero-copy numpy path."""
    frame_bytes = int(capture_rate * 2 * FRAME_SAMPLES / RATE)
    cmd = ["arecord", "-q", "-f", "S16_LE", "-c", "1", "-r", str(capture_rate), "-t", "raw"]
    if device:
        cmd[1:1] = ["-D", device]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    # resample ratio if capture_rate != RATE
    while True:
        buf = proc.stdout.read(frame_bytes)
        if not buf or len(buf) < frame_bytes:
            break
        frame = np.frombuffer(buf, dtype=np.int16)
        if capture_rate != RATE:
            idx = np.linspace(0, len(frame) - 1, FRAME_SAMPLES).astype(np.int64)
            frame = frame[idx]
        yield frame


def run(model_dir, device=None, capture_rate=CAPTURE_RATE, engine=None, threshold=500.0):
    vad = VadSegmenter(energy_threshold=threshold)
    for frame in capture_frames(capture_rate, device):
        frames = vad.feed(frame)
        if frames is None:
            continue
        pcm = VadSegmenter.segment_to_f32(frames)
        asr = StreamingAsr(model_dir)
        asr.feed(pcm)
        text = asr.finish()
        rec = {"ts": round(time.time(), 3), "text": text, "refused": not bool(text)}
        if engine is None or not text:
            print(json.dumps(rec, ensure_ascii=False), flush=True)
            continue
        answer = engine.ask(text) if hasattr(engine, "ask") else engine.process(text)
        rec["answer"] = getattr(answer, "text", None) or getattr(answer, "message", None) or str(answer)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        # TTS hook point: feed rec["answer"] to the voice-box TTS line when it lands


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default=MODEL_DIR_DEFAULT)
    p.add_argument("--device", default=None, help="ALSA device, e.g. plughw:1,0")
    p.add_argument("--capture-rate", type=int, default=CAPTURE_RATE)
    p.add_argument("--threshold", type=float, default=500.0)
    p.add_argument("--engine", action="store_true", help="forward text to rule-intelligence session")
    args = p.parse_args()

    engine = None
    if args.engine:
        sys.path.insert(0, "engine")
        try:
            from ruleintel import RuleIntelligenceSystem
            engine = RuleIntelligenceSystem()
        except Exception as e:
            print("engine-init-error: %s" % e, file=sys.stderr, flush=True)
            sys.exit(2)
    run(args.model_dir, args.device, args.capture_rate, engine, args.threshold)


if __name__ == "__main__":
    main()
