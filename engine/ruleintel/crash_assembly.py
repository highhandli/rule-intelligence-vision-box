"""Crash-evidence comparison assembly utilities.

The utilities are deliberately small and total: a missing or zero-count post
phase is evidence unavailability, not an exception and not a fabricated zero
behavior delta.  They are used by local dry-run fixtures; they do not alter the
semantics of sealed crash checkpoints.
"""
from __future__ import annotations

from typing import Any


def assemble_behavior_delta(row_id: str, baseline_count: int | None, post_count: int | None) -> dict[str, Any]:
    """Assemble one machine-readable baseline/post count delta row.

    ``post_count_zero`` means the post side has no durable rows to compare.  The
    row still exists so downstream auditors can see the missingness explicitly.
    """

    fixture = {"row_id": row_id, "baseline_count": baseline_count, "post_count": post_count}
    if post_count in (None, 0):
        return {
            **fixture,
            "delta_status": "unavailable_because_post_count_zero",
            "delta": None,
            "comparison_available": False,
            "reason": "post phase has no durable rows; a numeric behavioral delta would be fabricated",
        }
    if baseline_count is None:
        return {
            **fixture,
            "delta_status": "unavailable_because_baseline_count_missing",
            "delta": None,
            "comparison_available": False,
            "reason": "baseline count is missing",
        }
    return {
        **fixture,
        "delta_status": "available",
        "delta": post_count - baseline_count,
        "comparison_available": True,
        "reason": "both sides have durable counts",
    }
