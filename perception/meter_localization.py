# -*- coding: utf-8 -*-
"""Reference-feature localization for fixed utility-meter installations.

The locator answers a narrower question than generic object detection: "where
did the calibrated meter face go in this frame?"  It matches texture features
from a reference view of the physical meter, estimates a homography, and maps
the reference counter quadrilateral into the current frame.  The result is
accepted only when geometric evidence is strong; otherwise the caller must
refuse rather than fall back to a stale fixed crop.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image


@dataclass
class MeterLocalization:
    quad: tuple[tuple[float, float], ...] | None
    accepted: bool
    method: str = "orb_homography"
    matches: int = 0
    inliers: int = 0
    inlier_ratio: float = 0.0
    mean_reprojection_error: float = 0.0
    refusal_reason: str = ""
    diagnostics: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "method": self.method,
            "accepted": self.accepted,
            "quad": [[round(x, 2), round(y, 2)] for x, y in self.quad] if self.quad else None,
            "matches": self.matches,
            "inliers": self.inliers,
            "inlier_ratio": round(self.inlier_ratio, 4),
            "mean_reprojection_error": round(self.mean_reprojection_error, 3),
            "refusal_reason": self.refusal_reason,
            "diagnostics": self.diagnostics,
        }


def _pil_gray(image: Image.Image):
    return cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)


def _edge_lengths(quad):
    pts = np.asarray(quad, dtype=np.float32)
    return [float(np.linalg.norm(pts[(i + 1) % 4] - pts[i])) for i in range(4)]


def _is_convex_in_order(quad) -> bool:
    pts = np.asarray(quad, dtype=np.float32)
    signs = []
    for i in range(4):
        a = pts[(i + 1) % 4] - pts[i]
        b = pts[(i + 2) % 4] - pts[(i + 1) % 4]
        cross = float(a[0] * b[1] - a[1] * b[0])
        if abs(cross) < 1e-6:
            return False
        signs.append(cross > 0)
    return all(signs) or not any(signs)


class OrbReferenceMeterLocator:
    """Map a reference counter quad into the current frame using ORB+RANSAC."""

    def __init__(self, reference_image: Image.Image, reference_quad,
                 min_inliers: int = 16, min_inlier_ratio: float = 0.35,
                 max_mean_reprojection_error: float = 3.0):
        self.reference_quad = np.asarray(reference_quad, dtype=np.float32).reshape(-1, 1, 2)
        self.min_inliers = min_inliers
        self.min_inlier_ratio = min_inlier_ratio
        self.max_mean_reprojection_error = max_mean_reprojection_error
        self.detector = cv2.ORB_create(nfeatures=1500, scaleFactor=1.2, nlevels=8)
        gray = _pil_gray(reference_image)
        self.reference_size = gray.shape[::-1]
        self.reference_keypoints, self.reference_descriptors = self.detector.detectAndCompute(gray, None)
        if self.reference_descriptors is None or len(self.reference_keypoints) < 20:
            raise ValueError("reference image does not contain enough ORB texture")
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.reference_edges = _edge_lengths(np.asarray(reference_quad, dtype=np.float32))

    @classmethod
    def from_file(cls, path: str, reference_quad, **kwargs):
        with Image.open(path) as im:
            return cls(im.convert("RGB"), reference_quad, **kwargs)

    def _reject(self, reason: str, matches: int = 0, inliers: int = 0,
                inlier_ratio: float = 0.0, mean_error: float = 0.0,
                diagnostics: dict | None = None) -> MeterLocalization:
        return MeterLocalization(
            quad=None, accepted=False, matches=matches, inliers=inliers,
            inlier_ratio=inlier_ratio, mean_reprojection_error=mean_error,
            refusal_reason=reason, diagnostics=diagnostics or {},
        )

    def locate(self, image: Image.Image) -> MeterLocalization:
        gray = _pil_gray(image)
        frame_h, frame_w = gray.shape[:2]
        keypoints, descriptors = self.detector.detectAndCompute(gray, None)
        if descriptors is None or len(keypoints) < 10:
            return self._reject("not enough ORB texture in current frame")

        good = []
        for pair in self.matcher.knnMatch(self.reference_descriptors, descriptors, k=2):
            if len(pair) != 2:
                continue
            m, n = pair
            if m.distance < 0.75 * n.distance:
                good.append(m)
        if len(good) < 8:
            return self._reject("not enough reference feature matches", matches=len(good))

        src = np.float32([self.reference_keypoints[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([keypoints[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        homography, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if homography is None or mask is None:
            return self._reject("homography estimation failed", matches=len(good))

        inlier_mask = mask.ravel().astype(bool)
        inliers = int(inlier_mask.sum())
        ratio = inliers / float(len(good)) if good else 0.0
        projected = cv2.perspectiveTransform(src, homography)
        errors = np.linalg.norm((projected - dst).reshape(-1, 2), axis=1)
        mean_error = float(errors[inlier_mask].mean()) if inliers else 0.0
        diagnostics = {
            "reference_keypoints": len(self.reference_keypoints),
            "frame_keypoints": len(keypoints),
        }
        if inliers < self.min_inliers:
            return self._reject("homography inlier count too low", len(good), inliers, ratio, mean_error, diagnostics)
        if ratio < self.min_inlier_ratio:
            return self._reject("homography inlier ratio too low", len(good), inliers, ratio, mean_error, diagnostics)
        if mean_error > self.max_mean_reprojection_error:
            return self._reject("homography reprojection error too high", len(good), inliers, ratio, mean_error, diagnostics)

        quad = cv2.perspectiveTransform(self.reference_quad, homography).reshape(-1, 2)
        if not _is_convex_in_order(quad):
            return self._reject("localized counter quadrilateral is not convex", len(good), inliers, ratio, mean_error, diagnostics)
        min_x, min_y = quad.min(axis=0)
        max_x, max_y = quad.max(axis=0)
        if min_x < 0 or min_y < 0 or max_x >= frame_w or max_y >= frame_h:
            return self._reject("localized counter is outside the frame", len(good), inliers, ratio, mean_error, diagnostics)

        edges = _edge_lengths(quad)
        scale_ratios = [cur / max(ref, 1.0) for cur, ref in zip(edges, self.reference_edges)]
        width_scale = (scale_ratios[1] + scale_ratios[3]) / 2.0
        height_scale = (scale_ratios[0] + scale_ratios[2]) / 2.0
        diagnostics.update({
            "quad_edges": [round(x, 2) for x in edges],
            "width_scale": round(width_scale, 4),
            "height_scale": round(height_scale, 4),
        })
        if not (0.45 <= width_scale <= 2.2 and 0.45 <= height_scale <= 2.2):
            return self._reject("localized counter scale is implausible", len(good), inliers, ratio, mean_error, diagnostics)
        if min(edges) < 12.0:
            return self._reject("localized counter is too small for reliable OCR", len(good), inliers, ratio, mean_error, diagnostics)

        ordered = tuple((float(x), float(y)) for x, y in quad)
        return MeterLocalization(
            quad=ordered, accepted=True, matches=len(good), inliers=inliers,
            inlier_ratio=ratio, mean_reprojection_error=mean_error,
            diagnostics=diagnostics,
        )
