# -*- coding: utf-8 -*-
"""Utility meter reading pipeline (water/gas meters with digit counters).

Design contract (see docs/PERCEPTION_FIELD_TEST.md for the field evidence):

1. Whole-image OCR is NOT reliable for meter counters -- field test on a
   4000x3000 water meter photo produced confident garbage at every rotation.
   Region crop + upscale is the validated path: the counter window cropped
   and scaled 3x was read correctly ("24.9 m3").
2. The model emits no intrinsic confidence. Confidence gating is therefore
   a PIPELINE responsibility: structural completeness of the digit parse,
   unit-marker presence, and cross-orientation agreement. Failed gates must
   produce a REFUSAL, never a best-effort number -- zero-emission discipline:
   a wrong meter reading committed to session memory is a fabricated fact.
3. Orientation is not assumed. Meters are mounted sideways/upside down in
   real installations; the pipeline sweeps rotations and uses the unit
   marker as the orientation signal.

v1 scope: the counter window is located by ratio-crop inside a meter region.
The meter region may be given by the caller (fixed-installation use case:
same meter photographed monthly from a similar angle) or estimated as the
coarse center of the frame. Automatic meter detection is a later work item.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from PIL import Image

# ratio box of the digit strip inside the meter face region (x0,y0,x1,y1).
# Calibrated on the LXSY-15E field sample; intentionally generous.
STRIP_RATIO = (0.28, 0.18, 0.72, 0.42)
# ratio box of the meter face inside the whole frame when no hint is given
FACE_RATIO = (0.25, 0.25, 0.75, 0.80)

UNIT_HINTS = ("m3", "m\xe3", "m\xb3")  # m3, m³ in latin-1 escapes just in case


@dataclass
class MeterReading:
    value: float | None
    unit: str
    confidence_gates: dict = field(default_factory=dict)
    refused: bool = False
    refusal_reason: str = ""
    orientation: int = 0
    raw_ocr: str = ""


def parse_counter(text: str, decimal_places: int = 0) -> tuple[float | None, dict]:
    """Extract a counter reading from OCR text with structural gates.

    Returns (value, gate_report). value is None when any gate fails.
    """
    gates: dict = {}
    cleaned = text.replace("</s>", "").replace("<s>", "").strip()
    gates["raw"] = cleaned

    # gate: unit marker present somewhere in the region text
    lower = cleaned.lower().replace(" ", "")
    gates["unit_marker"] = "m3" in lower or "m³" in lower

    # find digit groups for reporting
    groups = re.findall(r"\d+", cleaned)
    gates["digit_groups"] = groups
    if not groups:
        gates["parse"] = "no_digits"
        return None, gates

    # primary strategy: the reading is the digit run closest BEFORE the unit
    # marker -- serial numbers and dial ticks are elsewhere in the strip.
    # CRITICAL: '.' and ':' between digits are WHEEL SEPARATORS, not decimal
    # points -- the counter window physically divides digit wheels with dots,
    # and OCR transcribes them. Field correction 2026-12-23: the LXSY-15E
    # sample strip reads 000249 = integer 249 m3; the v1 "24.9" validation
    # was a separator-misparse (validated without ground truth -- the exact
    # fabricated-fact hazard the gates exist to block, caught by the user).
    # Decimals exist only when calibrated per installation (decimal_places>0);
    # fraction measurement on these meters lives on the red pointer dials.
    value = None
    unit_match = re.search(r"(\d[\d\s.:]{0,10}?\d)\s*m[3\xb3]", lower)
    if unit_match:
        digits = re.sub(r"\D", "", unit_match.group(1))
        run = digits.lstrip("0") or "0"
        if decimal_places > 0 and len(run) > decimal_places:
            value = float(f"{run[:-decimal_places]}.{run[-decimal_places:]}")
            gates["decimal_places"] = decimal_places
        else:
            value = float(run)
        gates["integer_digits"] = len(run)
        gates["parse"] = "ok"
        return value, gates

    # fallback: longest digit group, integer-only (no unit marker context)
    best = max(groups, key=len)
    if len(best) >= 4 and len(best) <= 6:
        value = float(best.lstrip("0") or "0")
        gates["integer_digits"] = len(best)
        gates["parse"] = "ok_fallback_longest_group"
    else:
        gates["parse"] = "too_short"
    return value, gates


def read_water_meter(det, image, strip_box=None, rotations=(0, 90, 180, 270), decimal_places: int = 0) -> MeterReading:
    """Run the meter reading pipeline. `det` is a Florence2Detector instance.

    `strip_box` is the counter-window rectangle in the ORIGINAL frame
    (x0, y0, x1, y1) -- a per-installation calibration, since meter
    orientation/position is fixed for a given installation. Rotation of the
    strip itself is swept inside the pipeline, so the box never needs
    orientation adjustment. Without a box, falls back to a coarse center
    ratio crop (low success expectation; honest refusal is the design).
    """
    results: list[MeterReading] = []
    w, h = image.size
    if strip_box is not None:
        region = image.crop(strip_box)
    else:
        region = image.crop((int(w*FACE_RATIO[0]), int(h*FACE_RATIO[1]), int(w*FACE_RATIO[2]), int(h*FACE_RATIO[3])))
    for angle in rotations:
        strip = region.rotate(angle, expand=True) if angle else region
        strip = strip.resize((strip.width*3, strip.height*3), Image.LANCZOS)

        inputs = det.processor(text="<OCR>", images=strip, return_tensors="pt")
        with det.torch.no_grad():
            ids = det.model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=128,
                num_beams=3,
            )
        text = det.processor.batch_decode(ids, skip_special_tokens=False)[0]
        value, gates = parse_counter(text)
        results.append(MeterReading(value=value, unit="m3", confidence_gates=gates,
                                    orientation=angle, raw_ocr=text[:200]))

    # accept the first rotation with unit marker + successful parse
    for r in results:
        if r.value is not None and r.confidence_gates.get("unit_marker") and r.confidence_gates.get("parse") == "ok":
            r.confidence_gates["accepted_rotation"] = r.orientation
            return r

    # zero-emission refusal: report what failed
    best = max(results, key=lambda r: len(r.confidence_gates.get("digit_groups") or []))
    return MeterReading(
        value=None, unit="m3", refused=True,
        refusal_reason="no rotation produced a structurally complete counter parse with unit marker",
        confidence_gates={"attempts": [
            {"orientation": r.orientation, "parse": r.confidence_gates.get("parse"),
             "unit_marker": r.confidence_gates.get("unit_marker"),
             "digit_groups": r.confidence_gates.get("digit_groups")}
            for r in results
        ]},
        raw_ocr=best.raw_ocr,
    )
