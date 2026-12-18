# -*- coding: utf-8 -*-
"""UVC camera capture adapter (phase 3). Plug-in replacement for static image input.

Design rules for this project's change-detection semantics:
- lock exposure and gain (auto exposure flicker creates phantom scene changes)
- low resolution is fine: inference is the bottleneck, not capture
"""
from __future__ import annotations


def open_camera(index: int = 0, width: int = 640, height: int = 480):
    import cv2

    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)  # CAP_DSHOW on Windows; plain index works on Linux v4l2
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    # lock exposure where the driver honors it
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # 0.25 = manual mode on many UVC drivers
    if not cap.isOpened():
        raise RuntimeError("cannot open UVC camera index %d" % index)
    return cap


def lock_exposure_linux(device: str = "/dev/video0"):
    """On Pi OS, prefer v4l2-ctl for reliable manual exposure:

    v4l2-ctl -d /dev/video0 --set-ctrl auto_exposure=1   # 1 = manual
    v4l2-ctl -d /dev/video0 --set-ctrl exposure_time_absolute=200
    v4l2-ctl -d /dev/video0 --set-ctrl gain=0
    v4l2-ctl -d /dev/video0 --set-ctrl white_balance_automatic=0

    Values are camera-specific; find ranges with:
    v4l2-ctl -d /dev/video0 --list-ctrls
    """
    raise NotImplementedError("use v4l2-ctl commands documented in this docstring")
