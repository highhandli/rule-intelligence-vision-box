# -*- coding: utf-8 -*-
"""Video input adapter: sample frames from a video file into an image sequence.

The video source is just another serialization of the world. Sampling policy
follows the project's rhythm: the engine consumes change, not frame rate.

Usage:
    python perception/video_frames.py input.mp4 --interval 30 --out demo/vidframes
    python demo/run_demo.py demo/vidframes
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def extract_frames(video_path: str, out_dir: str, interval_sec: float = 30.0,
                   width: int = 960) -> int:
    import cv2

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(fps * interval_sec)))
    written = 0
    idx = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            h, w = frame.shape[:2]
            if w > width:
                nh = int(h * width / w)
                frame = cv2.resize(frame, (width, nh))
            path = out / f"frame_{written:04d}.jpg"
            cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            written += 1
        idx += 1
    cap.release()
    return written


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--interval", type=float, default=30.0,
                    help="seconds between sampled frames (align with inference latency)")
    ap.add_argument("--out", default="demo/vidframes")
    ap.add_argument("--width", type=int, default=960)
    args = ap.parse_args()
    n = extract_frames(args.video, args.out, args.interval, args.width)
    print(f"extracted {n} frames to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
