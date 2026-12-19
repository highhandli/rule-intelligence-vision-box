# -*- coding: utf-8 -*-
"""Pi per-frame cost probe: decode / OD / DETAILED_CAPTION timing per image.

Runs ON the Pi, offline HF mode. Prints structured RESULT lines:
  RESULT img=xx decode_ms=N od_ms=N ndet=N cap_ms=N labels=...
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

IMAGES_DIR = ROOT / "demo" / "images"


def main():
    import torch
    from PIL import Image
    from transformers import AutoModelForCausalLM, AutoProcessor

    model_id = "microsoft/Florence-2-base"
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True).eval()
    print(f"LOAD model_ms={int((time.time()-t0)*1000)}", flush=True)

    def infer(image, task, max_tokens):
        inputs = processor(text=task, images=image, return_tensors="pt")
        t0 = time.time()
        with torch.no_grad():
            ids = model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=max_tokens,
                num_beams=3,
            )
        dt = time.time() - t0
        text = processor.batch_decode(ids, skip_special_tokens=False)[0]
        parsed = processor.post_process_generation(
            text, task=task, image_size=(image.width, image.height)
        )
        return parsed.get(task, {}), dt

    for path in sorted(IMAGES_DIR.glob("*.jpg")):
        t0 = time.time()
        image = Image.open(path).convert("RGB")
        decode_ms = int((time.time() - t0) * 1000)

        od, od_dt = infer(image, "<OD>", 1024)
        labels = od.get("labels", [])
        cap, cap_dt = infer(image, "<DETAILED_CAPTION>", 256)

        uniq = len(set(labels))
        print(
            f"RESULT img={path.name} decode_ms={decode_ms} "
            f"od_ms={int(od_dt*1000)} ndet={len(labels)} nuniq={uniq} "
            f"cap_ms={int(cap_dt*1000)}",
            flush=True,
        )
        print(f"  labels={sorted(set(labels))}", flush=True)
        print(f"  caption={cap}", flush=True)

    print("PROBE_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
