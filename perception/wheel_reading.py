# -*- coding: utf-8 -*-
"""Gear-wheel counter reader for continuously rolling meter digits.

Unlike line OCR, this reader treats each counter wheel as a digit plus a
vertical rolling phase. It is intended for fixed installations after the
counter strip has been localized and rectified. The bundled/model-loaded
network is installation-calibrated; low evidence must still produce refusal,
not a best-effort number.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from perception.meter_reading import MeterReading, _warp_meter_quad

# Calibrated in the normalized 240x60 counter-strip coordinate system from
# the clearest reference frame. These are not the OCR crop coordinates used
# by the older whole-line reader.
WHEEL_CENTERS = (30, 66, 103, 138, 174)
WHEEL_CROP_Y = (6, 42)
WHEEL_CROP_HALF_WIDTH = 16


def _build_wheel_net():
    import torch
    from torch import nn

    class WheelNet(nn.Module):
        def __init__(self, nphase=10):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            )
            self.fc = nn.Sequential(
                nn.Flatten(), nn.Linear(64 * 4 * 4, 128), nn.ReLU(), nn.Dropout(0.15))
            self.digit = nn.Linear(128, 10)
            self.phase = nn.Linear(128, nphase)

        def forward(self, x):
            z = self.fc(self.features(x))
            return self.digit(z), self.phase(z)

    return WheelNet


class GearWheelReader:
    """Recognize five rolling digit wheels in a rectified meter strip."""

    def __init__(self, model_path: str, device: str = "cpu"):
        import torch

        self.torch = torch
        self.device = torch.device(device)
        model_path = os.path.expanduser(model_path)
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)
        WheelNet = _build_wheel_net()
        self.model = WheelNet(nphase=int(checkpoint.get("nphase", 10)))
        self.model.load_state_dict(checkpoint["model"])
        self.model.to(self.device)
        self.model.eval()
        self.model_path = model_path
        self.nphase = int(checkpoint.get("nphase", 10))

    def crop_wheels(self, warped_bgr):
        y0, y1 = WHEEL_CROP_Y
        crops = []
        for center in WHEEL_CENTERS:
            x0 = max(0, center - WHEEL_CROP_HALF_WIDTH)
            x1 = min(warped_bgr.shape[1], center + WHEEL_CROP_HALF_WIDTH)
            crop = warped_bgr[y0:y1, x0:x1]
            if crop.shape[0] != (y1 - y0) or crop.shape[1] != WHEEL_CROP_HALF_WIDTH * 2:
                raise ValueError("wheel crop outside rectified strip")
            crops.append(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
        return crops

    def infer_crops(self, crops):
        arr = np.asarray(crops, dtype=np.float32) / 255.0
        x = self.torch.tensor(arr, dtype=self.torch.float32).unsqueeze(1).to(self.device)
        with self.torch.no_grad():
            digit_logits, phase_logits = self.model(x)
            digit_probs = digit_logits.softmax(1).cpu().numpy()
            phase_probs = phase_logits.softmax(1).cpu().numpy()
        return digit_probs, phase_probs

    def read(self, image: Image.Image, meter_quad, expected_digits: int = 5,
             decimal_places: int = 0) -> MeterReading:
        if expected_digits != len(WHEEL_CENTERS):
            return MeterReading(
                value=None, unit="m3", refused=True,
                refusal_reason="wheel reader currently requires exactly five digit wheels",
                confidence_gates={"parse": "wheelnet_geometry", "expected_digits": expected_digits})

        warped = _warp_meter_quad(image, meter_quad)
        try:
            crops = self.crop_wheels(warped)
        except ValueError as e:
            return MeterReading(
                value=None, unit="m3", refused=True,
                refusal_reason=str(e),
                confidence_gates={"parse": "wheelnet_geometry"})

        digit_probs, phase_probs = self.infer_crops(crops)
        wheel_reports = []
        digits = []
        digit_confidences = []
        digit_margins = []
        for idx, (dp, pp) in enumerate(zip(digit_probs, phase_probs)):
            order = np.argsort(dp)[::-1]
            digit = int(order[0])
            conf = float(dp[order[0]])
            second = float(dp[order[1]])
            phase_order = np.argsort(pp)[::-1]
            phase_bin = int(phase_order[0])
            phase_conf = float(pp[phase_order[0]])
            phase_expect = float(sum(pp[i] * ((i + 0.5) / self.nphase) for i in range(self.nphase)))
            digits.append(digit)
            digit_confidences.append(conf)
            digit_margins.append(conf - second)
            wheel_reports.append({
                "position": idx,
                "digit": digit,
                "digit_confidence": round(conf, 4),
                "digit_margin": round(conf - second, 4),
                "runner_up_digit": int(order[1]),
                "runner_up_confidence": round(second, 4),
                "phase_bin": phase_bin,
                "phase_confidence": round(phase_conf, 4),
                "phase_estimate": round(phase_expect, 4),
                "top3": [[int(order[j]), round(float(dp[order[j]]), 4)] for j in range(3)],
            })

        min_digit_conf = min(digit_confidences)
        mean_digit_conf = sum(digit_confidences) / len(digit_confidences)
        min_margin = min(digit_margins)
        acceptance = {
            "min_digit_confidence": min_digit_conf >= 0.55,
            "mean_digit_confidence": mean_digit_conf >= 0.75,
            "min_digit_margin": min_margin >= 0.12,
        }
        accepted = all(acceptance.values())
        digit_run = "".join(str(d) for d in digits)
        integer_value = int(digit_run)
        phase_est = wheel_reports[-1]["phase_estimate"]
        value_float = integer_value + phase_est
        if decimal_places > 0:
            value = round(value_float, decimal_places)
        else:
            value = float(integer_value)

        gates = {
            "parse": "wheelnet_digit_phase",
            "wheelnet": True,
            "model_path": os.path.basename(self.model_path),
            "calibration_scope": "installation-calibrated gear-wheel reader",
            "digit_run": digit_run,
            "integer_value": integer_value,
            "fraction_estimate": round(phase_est, 4),
            "decimal_places": decimal_places,
            "wheel_reports": wheel_reports,
            "acceptance": acceptance,
            "min_digit_confidence": round(min_digit_conf, 4),
            "mean_digit_confidence": round(mean_digit_conf, 4),
            "min_digit_margin": round(min_margin, 4),
        }
        if accepted:
            return MeterReading(
                value=value, unit="m3", orientation=0,
                confidence_gates=gates, raw_ocr=digit_run)
        return MeterReading(
            value=None, unit="m3", refused=True,
            refusal_reason="wheel digit evidence did not meet confidence/margin gates",
            confidence_gates=gates, raw_ocr=digit_run)

    def read_water_meter(self, image: Image.Image, meter_quad, expected_digits: int = 5,
                         decimal_places: int = 0) -> MeterReading:
        return self.read(image, meter_quad, expected_digits=expected_digits,
                         decimal_places=decimal_places)
