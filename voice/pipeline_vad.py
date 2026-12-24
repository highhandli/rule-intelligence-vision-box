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
HOTWORDS = os.environ.get("PIPE_HOTWORDS", "/home/admin/hotwords.txt")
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

    speaker = None
    if os.environ.get("PIPE_TTS", "1") == "1":
        try:
            from voice.tts_piper import PiperSpeaker
            speaker = PiperSpeaker.from_env()
            logd("tts=%s" % speaker.status())
        except Exception as e:
            speaker = None
            logd("tts init failed: %r" % e)

    # scene bridge: vision-ingested counts -> r7 session engine.
    # Created when a counts file is given (static replay) OR when the live
    # camera is enabled; camera frames ingest continuously in a daemon thread.
    import threading
    bridge = None
    bridge_lock = threading.Lock()
    camera_on = os.environ.get("PIPE_CAMERA", "0") == "1"
    counts_path = os.environ.get("PIPE_SCENE_COUNTS")
    if camera_on or (counts_path and os.path.exists(counts_path)):
        try:
            from ruleintel.system import RuleIntelligenceSystem
            from scene_bridge import SceneBridge
            sys.path.insert(0, os.path.join(here, '..'))
            from normalize.render import render_declaration
            r7 = RuleIntelligenceSystem()
            bridge = SceneBridge(r7)
            if counts_path and os.path.exists(counts_path):
                with open(counts_path, encoding="utf-8") as f:
                    payload = json.load(f)
                if isinstance(payload, list):
                    # frame timeline: replay frame by frame (video semantics)
                    total = 0
                    for frame_counts in payload:
                        total += len(bridge.ingest_counts(frame_counts, render_declaration))
                    logd("scene bridge replayed %d frames, %d props from %s" % (
                        len(payload), total, counts_path))
                    props = []
                else:
                    props = bridge.ingest_counts(payload, render_declaration)
                    logd("scene bridge ingested %d props from %s" % (len(props), counts_path))
                emit({"type": "scene_ingest", "propositions": props,
                      "frame_no": bridge.frame_no})
        except Exception as e:
            bridge = None
            logd("scene bridge failed: %r" % e)

    meter_channel = None
    if camera_on and bridge is not None and os.environ.get("PIPE_METER", "1") == "1":
        try:
            from voice.meter_query import MeterRequestChannel
            meter_channel = MeterRequestChannel()
        except Exception as e:
            meter_channel = None
            logd("meter channel failed: %r" % e)

    if camera_on and bridge is not None:
        try:
            from camera_daemon import start_camera_thread
            start_camera_thread(bridge, bridge_lock, logd, meter_channel=meter_channel)
            logd("camera thread started meter=%s" % ("on" if meter_channel else "off"))
        except Exception as e:
            logd("camera thread failed: %r" % e)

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
    threshold = min(1500.0, max(80.0, floor * 2.5))
    logd("noise_floor=%.1f threshold=%.1f" % (floor, threshold))
    emit({"type": "calibration", "noise_floor": round(floor, 1), "threshold": round(threshold, 1)})

    seg = VadSegmenter(energy_threshold=threshold)
    frame_bytes = FRAME_SAMPLES * 2
    nseg = 0
    suppress_frames = 0
    while True:
        raw = proc.stdout.read(frame_bytes)
        if len(raw) < frame_bytes:
            logd("capture EOF/short (%d)" % len(raw))
            time.sleep(0.05)
            continue
        if suppress_frames > 0:
            suppress_frames -= 1
            if suppress_frames == 0:
                logd("tts echo suppression window complete")
            continue
        frame = np.frombuffer(raw, dtype=np.int16)
        closed = seg.feed(frame)
        if closed is not None:
            nseg += 1
            pcm = VadSegmenter.segment_to_f32(closed)
            dur = len(pcm) / RATE
            # AGC: zipformer goes deaf on low-level input (empirically empty
            # decodes at peak-frame RMS ~500). Normalize peak frame to ~2500,
            # gain capped at 8x so pure-noise segments do not amplify into
            # hallucinations.
            nf = len(pcm) // 1600
            if nf > 0:
                frames = pcm[:nf * 1600].reshape(nf, 1600)
                frms = np.sqrt((frames ** 2).mean(axis=1))
                peak = float(frms.max())
                # steadiness filter: speech is bursty (peak/mean ~2.7-4),
                # sustained room noise is flat (peak/mean ~1.26). Segments
                # dominated by steady noise are skipped before burning ASR.
                mean_r = float(frms.mean())
                ratio = peak / mean_r if mean_r > 1e-6 else 0.0
                if ratio < 1.6 and dur > 1.0:
                    logd("seg%d dur=%.2fs SKIP steady-noise ratio=%.2f" % (nseg, dur, ratio))
                    continue
                if peak > 1e-6:
                    gain = min(8.0, max(1.0, 2500.0 / (peak * 32768.0)))
                    if gain > 1.0:
                        pcm = np.clip(pcm * gain, -1.0, 1.0).astype(np.float32)
            else:
                gain = 1.0
            t0 = time.time()
            text = rec.recognize_segment(pcm)
            logd("seg%d dur=%.2fs gain=%.1f asr=%.2fs text=%r" % (nseg, dur, gain, time.time() - t0, text))
            try:
                (pcm * 32768.0).astype(np.int16).tofile("/tmp/seg%d.raw" % nseg)
            except Exception:
                pass
            if not text:
                continue
            item = {"type": "utterance", "text": text, "dur": round(dur, 2)}
            try:
                from voice.meter_query import is_meter_query, format_meter_response
                meter_query = is_meter_query(text)
            except Exception as e:
                meter_query = False
                logd("meter query matcher error: %r" % e)
            if meter_query:
                logd("seg%d meter query" % nseg)
                if meter_channel is None:
                    result = {
                        "type": "meter_reading",
                        "status": "unavailable",
                        "refused": True,
                        "refusal_reason": "camera meter channel is not running",
                    }
                else:
                    timeout = float(os.environ.get("PIPE_METER_TIMEOUT", "60"))
                    result = meter_channel.request(timeout=timeout)
                response_text = format_meter_response(result)
                item["meter"] = result
                item["response_text"] = response_text
                if speaker is not None:
                    item["tts"] = speaker.speak(response_text)
                    if item["tts"].get("spoken"):
                        suppress_s = float(item["tts"].get("elapsed_s") or 0.0) + 0.8
                        suppress_frames = int((RATE / FRAME_SAMPLES) * suppress_s)
                        logd("tts echo suppression frames=%d seconds=%.1f" % (suppress_frames, suppress_s))
                emit(item)
                continue
            if bridge is not None and bridge.is_scene_query(text):
                try:
                    with bridge_lock:
                        ans = bridge.answer(text)
                    if ans:
                        item["scene"] = ans
                        emit(item)
                        continue
                except Exception as e:
                    item["scene_error"] = repr(e)
                    logd("scene error: %r" % e)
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
