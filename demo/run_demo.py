# -*- coding: utf-8 -*-
"""Phase-1 end-to-end demo: static image sequence -> perception -> normalize -> r7 engine.

Usage:
    python demo/run_demo.py [images_dir]

Prints the full transcript: per-frame detections, emitted propositions,
engine responses, plus scripted interrogatives after each frame showing
recall-with-provenance and change semantics.
"""
import sys
import os
import io
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine"))
sys.path.insert(0, str(ROOT))

from PIL import Image

from perception.florence import Florence2Detector
from normalize.render import ChangeGate, map_label
from ruleintel.system import RuleIntelligenceSystem


def question_for(entity: str) -> str:
    return f"{entity}的数量是多少？"


def main() -> int:
    images_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "demo" / "images"
    frames = sorted(
        p for p in images_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    if not frames:
        print("no images found in", images_dir)
        return 1

    print("== loading perception (Florence-2-base, CPU) ==")
    detector = Florence2Detector()
    engine = RuleIntelligenceSystem()
    gate = ChangeGate()

    asked_entities = set()
    for idx, frame in enumerate(frames, 1):
        image = Image.open(frame).convert("RGB")
        det = detector.detect(image)
        zh = [map_label(lb) for lb in det["labels"]]
        print(f"\n== frame {idx}: {frame.name} ==")
        print("detections:", list(zip(det["labels"],)) if det["labels"] else "(none)")
        props = gate.propositions_for_frame(zh)
        if not props:
            print("[gate] 场景计数无变化，不发射命题")
            continue
        for prop in props:
            r = engine.ask(prop)
            print(f"[emit] {prop}")
            print(f"       -> [{r.status.value}] {r.render()[:100]}")
        # scripted interrogatives: ask about every entity currently tracked
        for ent in sorted({lb for lb in zh}):
            q = question_for(ent)
            r = engine.ask(q)
            print(f"[ask ] {q}")
            print(f"       -> [{r.status.value}] {r.render()[:120]}")
            asked_entities.add(ent)
    print("\n== demo complete ==")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
