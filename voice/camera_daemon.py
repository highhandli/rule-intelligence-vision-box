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
import subprocess
import threading
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def video_device_node(device):
    if isinstance(device, int):
        return "/dev/video%d" % device
    text = str(device)
    if text.isdigit():
        return "/dev/video%s" % text
    return text


def apply_v4l2_controls(device, controls, logd):
    if not controls:
        return
    video_dev = video_device_node(device)
    for item in controls.split(","):
        if "=" not in item:
            continue
        key, value = [x.strip() for x in item.split("=", 1)]
        if not key or not value:
            continue
        try:
            cp = subprocess.run(
                ["v4l2-ctl", "-d", video_dev, "--set-ctrl", "%s=%s" % (key, value)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=5)
            if cp.returncode == 0:
                logd("camera: v4l2 %s=%s" % (key, value))
            else:
                logd("camera: v4l2 %s=%s failed: %s" % (
                    key, value, cp.stderr.decode("utf-8", "replace")[:120]))
        except Exception as e:
            logd("camera: v4l2 %s=%s error: %r" % (key, value, e))


def camera_loop(bridge, lock, logd, device=0, width=640, height=480,
                interval=90.0, stop_event=None, meter_channel=None,
                meter_strip_box=None, meter_rotations=(0, 90, 180, 270),
                meter_decimal_places=0, camera_controls=None,
                meter_consensus=False, meter_expected_digits=None,
                meter_quad=None, meter_ocr_backend=None,
                meter_reference_path=None, meter_reference_quad=None,
                meter_multiframe=False, meter_wheel_model=None):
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

    apply_v4l2_controls(device, camera_controls, logd)
    cap = cv2.VideoCapture(device)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        logd("camera: cannot open device %s" % device)
        return

    digit_reader = None
    if meter_ocr_backend == "rapidocr":
        try:
            from perception.meter_reading import RapidOcrLineReader
            digit_reader = RapidOcrLineReader()
            logd("camera: rapidocr meter reader loaded")
        except Exception as e:
            logd("camera: rapidocr meter reader failed: %r" % e)
    elif meter_ocr_backend == "wheelnet":
        try:
            from perception.wheel_reading import GearWheelReader
            if not meter_wheel_model:
                raise ValueError("meter wheel model path is empty")
            digit_reader = GearWheelReader(meter_wheel_model)
            logd("camera: wheelnet meter reader loaded model=%s" % meter_wheel_model)
        except Exception as e:
            logd("camera: wheelnet meter reader failed: %r" % e)

    meter_locator = None
    meter_locator_error = None
    if meter_reference_path and meter_reference_quad:
        try:
            from perception.meter_localization import OrbReferenceMeterLocator
            meter_locator = OrbReferenceMeterLocator.from_file(
                meter_reference_path, meter_reference_quad)
            logd("camera: orb meter locator loaded ref=%s" % meter_reference_path)
        except Exception as e:
            meter_locator_error = repr(e)
            logd("camera: orb meter locator failed: %r" % e)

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

    def wait_interval():
        deadline = time.monotonic() + interval
        while True:
            if stop_event is not None and stop_event.is_set():
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            if meter_channel is not None:
                if meter_channel.request_event.wait(min(0.5, remaining)):
                    return
            else:
                time.sleep(min(0.5, remaining))

    frame_no = 0
    last_fp = None
    while stop_event is None or not stop_event.is_set():
        ok, frame = cap.read()
        if not ok:
            logd("camera: capture failed, reopening")
            reopen()
            time.sleep(4.0)
            continue
        meter_requested = meter_channel is not None and meter_channel.request_event.is_set()
        meter_frames_used = 1
        if meter_requested:
            fresh_frames = []
            flush_count = 5 if meter_multiframe else 3
            for _ in range(flush_count):
                ok_fresh, fresh = cap.read()
                if not ok_fresh:
                    break
                fresh_frames.append(fresh)
                frame = fresh
            if meter_multiframe and len(fresh_frames) >= 3:
                frame = np.median(np.stack(fresh_frames, axis=0), axis=0).astype(np.uint8)
                meter_frames_used = len(fresh_frames)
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

        if meter_requested:
            meter_channel.request_event.clear()
            mt0 = time.time()
            try:
                cv2.imwrite("/tmp/meter_last.png", frame)
            except Exception:
                pass
            try:
                active_quad = meter_quad
                localization = None
                localization_error = None
                if meter_reference_path:
                    if meter_locator is not None:
                        localization = meter_locator.locate(image)
                        if localization.accepted:
                            active_quad = localization.quad
                        else:
                            localization_error = "meter localization failed: " + (
                                localization.refusal_reason or "unknown localization failure")
                    else:
                        localization_error = "meter reference locator unavailable"
                        if meter_locator_error:
                            localization_error += ": " + meter_locator_error

                if localization_error:
                    payload = {
                        "type": "meter_reading",
                        "status": "refused",
                        "value": None,
                        "unit": "m3",
                        "refused": True,
                        "refusal_reason": localization_error,
                        "orientation": 0,
                        "raw_ocr": "",
                        "confidence_gates": {"parse": "meter_localization"},
                        "meter_frames_used": meter_frames_used,
                        "frame_no": frame_no,
                        "captured_at": time.time(),
                        "elapsed_s": round(time.time() - mt0, 2),
                    }
                else:
                    from perception.meter_reading import read_water_meter
                    reading = read_water_meter(
                        det, image, strip_box=meter_strip_box,
                        rotations=meter_rotations,
                        decimal_places=meter_decimal_places,
                        calibrated_consensus=meter_consensus,
                        expected_digits=meter_expected_digits,
                        meter_quad=active_quad,
                        digit_reader=digit_reader)
                    quad_report = None
                    if active_quad:
                        quad_report = [[round(float(x), 2), round(float(y), 2)] for x, y in active_quad]
                    payload = {
                        "type": "meter_reading",
                        "status": "refused" if reading.refused else "answered",
                        "value": reading.value,
                        "unit": reading.unit,
                        "refused": reading.refused,
                        "refusal_reason": reading.refusal_reason,
                        "orientation": reading.orientation,
                        "raw_ocr": reading.raw_ocr,
                        "confidence_gates": reading.confidence_gates,
                        "meter_quad_used": quad_report,
                        "meter_frames_used": meter_frames_used,
                        "frame_no": frame_no,
                        "captured_at": time.time(),
                        "elapsed_s": round(time.time() - mt0, 2),
                    }
                if localization is not None:
                    payload["localization"] = localization.as_dict()
                elif meter_reference_path:
                    payload["localization"] = {
                        "method": "orb_homography",
                        "accepted": False,
                        "refusal_reason": meter_locator_error or "locator unavailable",
                    }
                logd("camera: meter frame%d value=%r refused=%r elapsed=%.1fs" % (
                    frame_no, payload.get("value"), payload.get("refused"), time.time() - mt0))
            except Exception as e:
                payload = {
                    "type": "meter_reading",
                    "status": "error",
                    "refused": True,
                    "refusal_reason": "meter reader exception",
                    "error": repr(e),
                    "frame_no": frame_no,
                    "captured_at": time.time(),
                    "elapsed_s": round(time.time() - mt0, 2),
                }
                logd("camera: meter frame%d error: %r" % (frame_no, e))
            meter_channel.publish(payload)

        t0 = time.time()
        try:
            out = det.detect(image)
        except Exception as e:
            logd("camera: inference error: %r" % e)
            wait_interval()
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
        wait_interval()
    cap.release()


def start_camera_thread(bridge, lock, logd, meter_channel=None):
    try:
        from voice.meter_query import parse_box, parse_rotations, parse_quad
    except ImportError:
        from meter_query import parse_box, parse_rotations, parse_quad

    device_text = os.environ.get("PIPE_CAMERA_DEV", "0")
    try:
        device = int(device_text)
    except ValueError:
        device = device_text
    interval = float(os.environ.get("PIPE_CAMERA_INTERVAL", "90"))
    width = int(os.environ.get("PIPE_CAMERA_WIDTH", "640"))
    height = int(os.environ.get("PIPE_CAMERA_HEIGHT", "480"))
    controls = os.environ.get("PIPE_CAMERA_CONTROLS", "")
    try:
        meter_strip_box = parse_box(os.environ.get("PIPE_METER_STRIP"))
    except Exception as e:
        meter_strip_box = None
        logd("camera: invalid PIPE_METER_STRIP: %r" % e)
    try:
        meter_quad = parse_quad(os.environ.get("PIPE_METER_QUAD"))
    except Exception as e:
        meter_quad = None
        logd("camera: invalid PIPE_METER_QUAD: %r" % e)
    meter_reference_path = None
    meter_reference_quad = None
    if os.environ.get("PIPE_METER_LOCATOR", "fixed").strip().lower() == "orb":
        meter_reference_path = os.environ.get("PIPE_METER_REFERENCE", "").strip() or None
        try:
            meter_reference_quad = parse_quad(os.environ.get("PIPE_METER_REFERENCE_QUAD"))
        except Exception as e:
            meter_reference_quad = None
            logd("camera: invalid PIPE_METER_REFERENCE_QUAD: %r" % e)
        if not meter_reference_path or not meter_reference_quad:
            logd("camera: orb meter locator requested but reference path/quad is incomplete")
    meter_ocr_backend = os.environ.get("PIPE_METER_OCR", "florence").strip().lower()
    meter_wheel_model = os.environ.get("PIPE_METER_WHEEL_MODEL", "").strip() or None
    rot_text = os.environ.get("PIPE_METER_ROTATIONS")
    if rot_text is None and meter_strip_box is not None:
        meter_rotations = (0,)
    else:
        try:
            meter_rotations = parse_rotations(rot_text)
        except Exception as e:
            meter_rotations = (0, 90, 180, 270)
            logd("camera: invalid PIPE_METER_ROTATIONS: %r" % e)
    meter_decimal_places = int(os.environ.get("PIPE_METER_DECIMAL_PLACES", "0"))
    meter_expected_text = os.environ.get("PIPE_METER_EXPECTED_DIGITS", "").strip()
    meter_expected_digits = int(meter_expected_text) if meter_expected_text else None
    meter_consensus = os.environ.get(
        "PIPE_METER_CONSENSUS", "1" if meter_expected_digits else "0") == "1"
    meter_multiframe = os.environ.get("PIPE_METER_MULTIFRAME", "0") == "1"
    stop = threading.Event()
    t = threading.Thread(target=camera_loop,
                         args=(bridge, lock, logd),
                         kwargs={
                             "device": device,
                             "interval": interval,
                             "width": width,
                             "height": height,
                             "stop_event": stop,
                             "meter_channel": meter_channel,
                             "meter_strip_box": meter_strip_box,
                             "meter_rotations": meter_rotations,
                             "meter_decimal_places": meter_decimal_places,
                             "camera_controls": controls,
                             "meter_consensus": meter_consensus,
                             "meter_expected_digits": meter_expected_digits,
                             "meter_quad": meter_quad,
                             "meter_ocr_backend": meter_ocr_backend,
                             "meter_reference_path": meter_reference_path,
                             "meter_reference_quad": meter_reference_quad,
                             "meter_multiframe": meter_multiframe,
                             "meter_wheel_model": meter_wheel_model,
                         },
                         daemon=True)
    t.start()
    return t, stop
