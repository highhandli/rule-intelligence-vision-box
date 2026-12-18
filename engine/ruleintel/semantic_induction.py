"""Historical r9 module, superseded by oracle-selected hypothesis spaces.

The original r9 experiment embedded family-specific formulas and scale constants.
That path is deliberately retired: relation induction now lives in
``hypothesis_induction.py`` and may only enumerate uncertain hypotheses for an
oracle to select.  This module remains only as a compatibility shim so old
imports fail safe instead of silently reintroducing prior knowledge.
"""
from __future__ import annotations

from .hypothesis_induction import RelationShape, relation_shape


def semantic_shape(text: str) -> RelationShape:
    """Return the generic r10 shape; no family-specific semantics are attached."""

    return relation_shape(text)


class SemanticInducer:  # pragma: no cover - defensive compatibility surface
    def __init__(self, *_args, **_kwargs):
        raise RuntimeError("r9 hard-coded semantic induction is superseded; use HypothesisInducer")
