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


def parse_calibrated_digit_run(text: str, expected_digits: int) -> tuple[str | None, dict]:
    """Extract the fixed-width counter digit run for a calibrated installation.

    Unlike parse_counter, the unit glyph is not mandatory: in a fixed mounting,
    crop geometry and expected digit width are themselves installation evidence.
    The unit marker is still used as the primary anchor when OCR does emit it.
    """
    gates: dict = {}
    cleaned = text.replace("</s>", "").replace("<s>", "").strip()
    lower = cleaned.lower().replace(" ", "")
    groups = re.findall(r"\d+", cleaned)
    gates.update({"raw": cleaned, "digit_groups": groups, "expected_digits": expected_digits})
    candidates = []
    unit_match = re.search(r"(\d[\d\s.:]{0,10}?\d)\s*m[3\xb3]", lower)
    if unit_match:
        candidates.append(("unit_anchored", re.sub(r"\D", "", unit_match.group(1))))
    candidates.append(("all_digit_groups", "".join(groups)))
    if groups:
        candidates.append(("longest_group", max(groups, key=len)))
    for source, candidate in candidates:
        if len(candidate) == expected_digits:
            gates["parse"] = "ok_calibrated_fixed_width"
            gates["digit_run"] = candidate
            gates["source"] = source
            return candidate, gates
    gates["parse"] = "wrong_width"
    gates["candidates"] = {source: candidate for source, candidate in candidates}
    return None, gates


class RapidOcrLineReader:
    """Lazy recognition-only RapidOCR adapter for pre-cropped text lines."""

    def __init__(self):
        from rapidocr import RapidOCR
        self.engine = RapidOCR()

    def recognize(self, image_bgr) -> tuple[str, float]:
        result = self.engine(image_bgr, use_det=False, use_cls=False, use_rec=True)
        txts = getattr(result, "txts", None) or ()
        scores = getattr(result, "scores", None) or ()
        text = txts[0] if txts else ""
        score = float(scores[0]) if scores else 0.0
        return text, score


def parse_rapidocr_digit_run(text: str, expected_digits: int) -> tuple[str | None, dict]:
    cleaned = text.replace("</s>", "").replace("<s>", "").strip()
    digits = re.sub(r"\D", "", cleaned)
    gates = {"raw": cleaned, "digits": digits, "expected_digits": expected_digits}
    if len(digits) == expected_digits:
        gates["parse"] = "ok_rapidocr_fixed_width"
        return digits, gates
    gates["parse"] = "wrong_width"
    return None, gates


def _warp_meter_quad(image: Image.Image, quad, size=(240, 60)):
    import cv2
    import numpy as np

    arr = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    target = np.array([[0, size[1] - 1], [0, 0], [size[0] - 1, 0], [size[0] - 1, size[1] - 1]], dtype=np.float32)
    src = np.array(quad, dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(src, target)
    return cv2.warpPerspective(arr, matrix, size, flags=cv2.INTER_CUBIC)


def _rapidocr_preprocess(image_bgr, kind: str):
    import cv2

    if kind == "color":
        return image_bgr
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    if kind == "otsu":
        gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    elif kind == "blur_otsu":
        gray = cv2.threshold(cv2.GaussianBlur(gray, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    elif kind == "adapt":
        gray = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 7)
    elif kind == "clahe":
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 2)).apply(gray)
    elif kind != "gray":
        raise ValueError("unknown rapidocr preprocess kind: %s" % kind)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


# Crop/preprocess perturbations used as independent evidence probes.  The
# horizontal crops deliberately start after the counter frame edge: in low-quality
# frames that edge can masquerade as a leading digit and shift the whole string.
RAPIDOCR_CONSENSUS_VARIANTS = (
    ((10, 8, 188, 52), "adapt"),
    ((10, 8, 188, 52), "clahe"),
    ((10, 8, 188, 52), "otsu"),
    ((12, 6, 192, 54), "adapt"),
    ((12, 6, 192, 54), "clahe"),
    ((12, 6, 192, 54), "otsu"),
    ((16, 4, 196, 56), "adapt"),
    ((16, 4, 196, 56), "clahe"),
    ((16, 4, 196, 56), "otsu"),
    ((18, 6, 192, 54), "adapt"),
    ((18, 6, 192, 54), "clahe"),
    ((18, 6, 192, 54), "otsu"),
)


def read_water_meter_rapidocr(reader, image: Image.Image, meter_quad, expected_digits: int,
                              decimal_places: int = 0) -> MeterReading:
    """Read a calibrated counter strip with recognition-only RapidOCR.

    Acceptance requires at least three valid fixed-width OCR hypotheses and no
    disagreement among valid hypotheses. Invalid-width hypotheses are evidence
    of border/noise contamination, not votes for a competing reading.
    """
    warped = _warp_meter_quad(image, meter_quad)
    attempts = []
    for crop, prep in RAPIDOCR_CONSENSUS_VARIANTS:
        x0, y0, x1, y1 = crop
        piece = warped[y0:y1, x0:x1]
        if piece.size == 0:
            attempts.append({"crop": crop, "preprocess": prep, "parse": "empty_crop"})
            continue
        text, score = reader.recognize(_rapidocr_preprocess(piece, prep))
        digit_run, gates = parse_rapidocr_digit_run(text, expected_digits)
        attempts.append({
            "crop": crop,
            "preprocess": prep,
            "raw": text,
            "score": round(score, 4),
            "digit_run": digit_run,
            "digits": gates.get("digits"),
            "parse": gates.get("parse"),
        })

    valid = [a for a in attempts if a.get("digit_run")]
    runs = sorted({a["digit_run"] for a in valid})
    counts = {run: sum(1 for a in valid if a["digit_run"] == run) for run in runs}
    run_stats = {}
    for run in runs:
        items = [a for a in valid if a["digit_run"] == run]
        scores = [float(a.get("score") or 0.0) for a in items]
        families = sorted({a.get("preprocess") for a in items})
        run_stats[run] = {
            "count": len(items),
            "families": families,
            "family_count": len(families),
            "min_score": round(min(scores), 4),
            "mean_score": round(sum(scores) / len(scores), 4),
            "score_sum": round(sum(scores), 4),
        }
    ranked = sorted(run_stats, key=lambda run: (run_stats[run]["count"], run_stats[run]["score_sum"]), reverse=True)
    best_run = ranked[0] if ranked else None
    runner_run = ranked[1] if len(ranked) > 1 else None
    best_stats = run_stats.get(best_run, {}) if best_run else {}
    runner_stats = run_stats.get(runner_run, {}) if runner_run else {}

    acceptance = {
        "min_support": best_stats.get("count", 0) >= 3,
        "family_support": best_stats.get("family_count", 0) >= 2,
        "mean_confidence": best_stats.get("mean_score", 0.0) >= 0.85,
        "min_confidence": best_stats.get("min_score", 0.0) >= 0.70,
        "vote_margin": best_stats.get("count", 0) >= runner_stats.get("count", 0) + 2,
        "score_margin": best_stats.get("score_sum", 0.0) >= runner_stats.get("score_sum", 0.0) * 1.8,
    }
    accepted = bool(best_run) and all(acceptance.values())
    gates = {
        "parse": "rapidocr_calibrated_consensus",
        "rapidocr_consensus": True,
        "expected_digits": expected_digits,
        "valid_count": len(valid),
        "digit_counts": counts,
        "run_stats": run_stats,
        "winner": best_run,
        "runner_up": runner_run,
        "acceptance": acceptance,
        "attempts": attempts,
    }
    if accepted:
        if decimal_places > 0 and len(best_run) > decimal_places:
            value = float(f"{best_run[:-decimal_places]}.{best_run[-decimal_places:]}")
        else:
            value = float(int(best_run))
        gates.update({
            "digit_run": best_run,
            "decimal_places": decimal_places,
        })
        return MeterReading(
            value=value, unit="m3", orientation=0,
            confidence_gates=gates,
            raw_ocr=attempts[0].get("raw", "") if attempts else "",
        )

    return MeterReading(
        value=None, unit="m3", refused=True,
        refusal_reason="rapidocr calibrated variants did not produce a dominant fixed-width reading",
        confidence_gates=gates,
        raw_ocr=attempts[0].get("raw", "") if attempts else "",
    )


def _clamp_box(box, width, height):
    x0, y0, x1, y1 = box
    return (max(0, x0), max(0, y0), min(width, x1), min(height, y1))


def _consensus_boxes(box, width, height):
    x0, y0, x1, y1 = box
    variants = [
        box,
        (x0 - 2, y0 - 2, x1 + 2, y1 + 2),
        (x0 + 3, y0 + 3, x1 - 3, y1 - 3),
    ]
    out = []
    for item in variants:
        item = _clamp_box(item, width, height)
        if item[2] - item[0] >= 8 and item[3] - item[1] >= 8 and item not in out:
            out.append(item)
    return out


def read_water_meter(det, image, strip_box=None, rotations=(0, 90, 180, 270), decimal_places: int = 0,
                     calibrated_consensus: bool = False, expected_digits: int | None = None,
                     consensus_upscale: int = 5, meter_quad=None, digit_reader=None) -> MeterReading:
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

    if calibrated_consensus and digit_reader is not None and meter_quad is not None and expected_digits:
        if hasattr(digit_reader, "read_water_meter"):
            return digit_reader.read_water_meter(
                image, meter_quad,
                expected_digits=expected_digits,
                decimal_places=decimal_places)
        return read_water_meter_rapidocr(
            digit_reader, image, meter_quad,
            expected_digits=expected_digits,
            decimal_places=decimal_places)

    if calibrated_consensus and strip_box is not None and expected_digits:
        boxes = _consensus_boxes(strip_box, w, h)
        consensus_attempts = []
        for angle in rotations:
            attempts = []
            for box in boxes:
                region = image.crop(box)
                strip = region.rotate(angle, expand=True) if angle else region
                strip = strip.resize((strip.width*consensus_upscale, strip.height*consensus_upscale), Image.LANCZOS)
                inputs = det.processor(text="<OCR>", images=strip, return_tensors="pt")
                with det.torch.no_grad():
                    ids = det.model.generate(
                        input_ids=inputs["input_ids"],
                        pixel_values=inputs["pixel_values"],
                        max_new_tokens=128,
                        num_beams=3,
                    )
                text = det.processor.batch_decode(ids, skip_special_tokens=False)[0]
                digit_run, gates = parse_calibrated_digit_run(text, expected_digits)
                attempts.append({
                    "orientation": angle,
                    "box": box,
                    "digit_run": digit_run,
                    "parse": gates.get("parse"),
                    "source": gates.get("source"),
                    "digit_groups": gates.get("digit_groups"),
                    "raw": text[:200],
                })
            consensus_attempts.extend(attempts)
            runs = [a["digit_run"] for a in attempts if a.get("digit_run")]
            if boxes and len(runs) == len(boxes) and len(set(runs)) == 1:
                run = runs[0]
                if decimal_places > 0 and len(run) > decimal_places:
                    value = float(f"{run[:-decimal_places]}.{run[-decimal_places:]}")
                else:
                    value = float(int(run))
                return MeterReading(
                    value=value, unit="m3", orientation=angle,
                    confidence_gates={
                        "parse": "ok_calibrated_consensus",
                        "calibrated_consensus": True,
                        "expected_digits": expected_digits,
                        "digit_run": run,
                        "decimal_places": decimal_places,
                        "variant_count": len(boxes),
                        "attempts": attempts,
                    },
                    raw_ocr=attempts[0]["raw"] if attempts else "",
                )

        return MeterReading(
            value=None, unit="m3", refused=True,
            refusal_reason="calibrated crop perturbations did not unanimously agree on the fixed-width counter reading",
            confidence_gates={
                "calibrated_consensus": True,
                "expected_digits": expected_digits,
                "attempts": consensus_attempts,
            },
            raw_ocr=consensus_attempts[0]["raw"] if consensus_attempts else "",
        )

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
