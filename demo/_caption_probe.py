# -*- coding: utf-8 -*-
"""Probe: Florence-2 caption quality on the demo images.

Compares the three caption task levels to decide what is worth wiring
into the perception layer as a scene-sketch proposition source.
Captions complement <OD> counting: holistic scene gist and visible
actions vs. verifiable hard counts.

Usage:
    python demo/_caption_probe.py
"""
import sys
import os
import io
import time
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from PIL import Image

TASKS = ["<CAPTION>", "<DETAILED_CAPTION>", "<MORE_DETAILED_CAPTION>"]
IMAGES_DIR = Path(__file__).resolve().parent / "images"


def main():
    from perception.florence import Florence2Detector, MODEL_ID

    det = Florence2Detector()
    torch = det.torch
    processor, model = det.processor, det.model

    for path in sorted(IMAGES_DIR.glob("*.jpg")):
        image = Image.open(path).convert("RGB")
        print(f"\n== {path.name} ==")
        for task in TASKS:
            inputs = processor(text=task, images=image, return_tensors="pt")
            t0 = time.time()
            with torch.no_grad():
                ids = model.generate(
                    input_ids=inputs["input_ids"],
                    pixel_values=inputs["pixel_values"],
                    max_new_tokens=256,
                    num_beams=3,
                )
            dt = time.time() - t0
            text = processor.batch_decode(ids, skip_special_tokens=False)[0]
            parsed = processor.post_process_generation(
                text, task=task, image_size=(image.width, image.height)
            )
            print(f"[{task}] ({dt:.1f}s)")
            print(" ", parsed.get(task, parsed))


if __name__ == "__main__":
    sys.exit(main())
