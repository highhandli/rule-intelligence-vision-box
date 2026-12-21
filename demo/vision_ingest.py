# -*- coding: utf-8 -*-
"""Vision ingest step (runs on Pi): detect one image, write counts JSON.

The counts file is the contract between the vision pass and the voice
pipeline's scene bridge (PIPE_SCENE_COUNTS). Offline HF mode.
Prints structured RESULT lines with timing for the concurrency report.
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main():
    img = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "demo" / "images" / "06_room_2.jpg")
    out_path = sys.argv[2] if len(sys.argv) > 2 else "/tmp/scene_counts.json"

    from PIL import Image
    from perception.florence import Florence2Detector
    from normalize.render import map_label, count_entities

    t0 = time.time()
    det = Florence2Detector()
    print("RESULT load_s=%.1f" % (time.time() - t0), flush=True)

    image = Image.open(img).convert("RGB")
    t0 = time.time()
    out = det.detect(image)
    infer_s = time.time() - t0
    labels_en = out["labels"]
    zh = [map_label(lb) for lb in labels_en]
    counts = count_entities(zh)
    print("RESULT infer_s=%.1f ndet=%d" % (infer_s, len(labels_en)), flush=True)
    print("RESULT labels_en=%s" % ",".join(labels_en), flush=True)
    print("RESULT counts=%s" % json.dumps(counts, ensure_ascii=False), flush=True)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(counts, f, ensure_ascii=False)
    print("RESULT written=%s" % out_path, flush=True)


if __name__ == "__main__":
    main()
