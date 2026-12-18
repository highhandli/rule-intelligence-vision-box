# -*- coding: utf-8 -*-
"""Fast iteration probe: run Florence-2 detection on a single image."""
import sys
import io
import time
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PIL import Image
from perception.florence import Florence2Detector

img_path = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "demo" / "images" / "01_livingroom.jpg")
t0 = time.time()
det = Florence2Detector()
print("model load", round(time.time() - t0, 1), "s")
t0 = time.time()
out = det.detect(Image.open(img_path).convert("RGB"))
print("infer", round(time.time() - t0, 1), "s")
for box, lb in zip(out["bboxes"], out["labels"]):
    print(f"  {lb} @ {[round(v) for v in box]}")
print("total", len(out["labels"]), "objects")
