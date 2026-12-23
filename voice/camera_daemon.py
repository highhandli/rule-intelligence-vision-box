# -*- coding: utf-8 -*-
"""Live camera ingestion daemon thread for pipeline_vad.

Loop: capture one UVC frame -> Florence-2 OD -> normalized counts ->
bridge.ingest_counts into the SAME r7 engine instance the voice queries hit,
under the caller-supplied lock. First inference runs immediately at startup;
subsequent frames at `interval` seconds after the previous inference ends.

Resource doctrine (measured 2026-12-21): Florence inference peaks ~1.6GB RSS
and ~3.2 cores for 15-60s per frame; voice ASR degrades ~2x under contention
but stays realtime-viable. Interval default 90s keeps vision duty ~30-50%.
"""
from __future__ import annotations

import os
import threading
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def camera_loop(bridge, lock, logd, device=0, width=640, height=480,
                interval=90.0, stop_event=None):
    import cv2
    import numpy as np
    from PIL import Image

    logd("camera: loading florence (lazy, voice already live)")
    t0 = time.time()
    try:
        from perception.florence import Florence2Detector
        det = Florence2Detector()
    except Exception as e:
        logd("camera: florence load failed: %r" % e)
        return
    logd("camera: florence loaded in %.1fs" % (time.time() - t0))

    cap = cv2.VideoCapture(device)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        logd("camera: cannot open device %s" % device)
        return

    from normalize.render import map_label, count_entities, render_declaration

    def reopen():
        nonlocal cap
        try:
            cap.release()
        except Exception:
            pass
        time.sleep(1.0)
        cap = cv2.VideoCapture(device)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        logd("camera: device reopened")

    frame_no = 0
    last_fp = None
    while stop_event is None or not stop_event.is_set():
        ok, frame = cap.read()
        if not ok:
            logd("camera: capture failed, reopening")
            reopen()
            time.sleep(4.0)
            continue
        # frozen-handle detection: after unplug/replug the v4l2 handle can
        # return the last buffered frame forever with ok=True. A live feed
        # is never byte-identical across 90s; reopen on exact repeat.
        fp = hash(frame.data.tobytes()[::997])
        if fp == last_fp:
            logd("camera: frozen frame detected, reopening device")
            reopen()
            time.sleep(4.0)
            continue
        last_fp = fp
        frame_no += 1
        try:
            cv2.imwrite("/tmp/cam_latest.jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        except Exception:
            pass
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        brightness = float(np.asarray(image).mean())
        t0 = time.time()
        try:
            out = det.detect(image)
        except Exception as e:
            logd("camera: inference error: %r" % e)
            time.sleep(interval)
            continue
        infer_s = time.time() - t0
        zh = [map_label(lb) for lb in out["labels"]]
        counts = count_entities(zh)
        logd("camera: frame%d brightness=%.1f ndet=%d raw=%s" % (
            frame_no, brightness, len(out["labels"]), ",".join(out["labels"])[:140]))
        with lock:
            try:
                props = bridge.ingest_counts(counts, render_declaration)
                logd("camera: frame%d ingested %d props (%d entities) infer=%.1fs counts=%s" % (
                    frame_no, len(props), len(counts), infer_s,
                    ",".join("%s=%d" % kv for kv in sorted(counts.items()))[:120]))
            except Exception as e:
                logd("camera: ingest error: %r" % e)
        time.sleep(interval)
    cap.release()


def start_camera_thread(bridge, lock, logd):
    device = int(os.environ.get("PIPE_CAMERA_DEV", "0"))
    interval = float(os.environ.get("PIPE_CAMERA_INTERVAL", "90"))
    width = int(os.environ.get("PIPE_CAMERA_WIDTH", "640"))
    height = int(os.environ.get("PIPE_CAMERA_HEIGHT", "480"))
    stop = threading.Event()
    t = threading.Thread(target=camera_loop,
                         args=(bridge, lock, logd),
                         kwargs={"device": device, "interval": interval, "width": width, "height": height, "stop_event": stop},
                         daemon=True)
    t.start()
    return t, stop
