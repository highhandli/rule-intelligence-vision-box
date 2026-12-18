"""Compositional scalar-orientation semantics.

This module does not store sentence patterns or task-specific phrases.  It
stores polarity features of productive scalar morphemes and composes them with
negation.  Sentence-level structure is extracted elsewhere; this resolver only
answers the narrower question "is this scalar/change predicate oriented up or
down?".  Unknown morphology returns unknown so callers can remain silent.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OrientationResult:
    orientation: str
    confidence: str
    positive_evidence: tuple[str, ...]
    inverse_evidence: tuple[str, ...]
    negated: bool
    normalized_predicate: str


class CompositionalPolarityResolver:
    """Compose scalar direction from morpheme-level semantic features.

    The finite feature inventory is lexical semantics, not a list of accepted
    sentence forms.  Productive compounds such as low+small or rise+to are not
    enumerated; their polarity is computed from the features below.  This still
    cannot magically understand unrelated novel synonyms, which is an explicit
    boundary rather than a hidden default.
    """

    scalar_positive_morphemes = (
        "高", "多", "大", "长", "重", "快", "远", "强", "深", "浓", "热", "宽", "厚", "硬", "装", "耗", "贵", "甜", "咸", "稠", "浊", "韧",
    )
    scalar_inverse_morphemes = (
        "便宜", "低", "少", "小", "短", "轻", "慢", "近", "弱", "浅", "冷", "窄", "薄", "软", "矮", "幼", "淡", "稀", "清", "脆",
    )
    change_positive_morphemes = (
        "增", "升", "涨", "提", "扩", "进", "盈", "旺", "高", "加", "上", "弹",
    )
    change_inverse_morphemes = (
        "减", "降", "跌", "缩", "退", "落", "亏", "衰", "滑", "低", "少", "弱", "下",
    )
    interrogative_fragments = ("多少钱", "多少", "多大", "几何", "几多", "几", "呢", "吗")
    aspect_fragments = ("了", "呢", "吗")
    negation_markers = ("不", "非", "未")

    def normalize_predicate(self, predicate: str) -> str:
        core = predicate.strip()
        changed = True
        while changed and core:
            changed = False
            for fragment in self.interrogative_fragments:
                if core.endswith(fragment) and len(core) > len(fragment):
                    core = core[:-len(fragment)]
                    changed = True
            for fragment in self.aspect_fragments:
                if core.endswith(fragment) and len(core) > len(fragment):
                    core = core[:-len(fragment)]
                    changed = True
        for fragment in sorted(self.interrogative_fragments, key=len, reverse=True):
            core = core.replace(fragment, "")
        return core

    def _orientation(self, predicate: str, positive_morphemes: tuple[str, ...], inverse_morphemes: tuple[str, ...]) -> OrientationResult:
        core = self.normalize_predicate(predicate)
        negated = False
        changed = True
        while changed and core:
            changed = False
            for marker in self.negation_markers:
                if core.startswith(marker) and len(core) > len(marker):
                    core = core[len(marker):]
                    negated = not negated
                    changed = True
        positive = tuple(morpheme for morpheme in positive_morphemes if morpheme in core)
        inverse = tuple(morpheme for morpheme in inverse_morphemes if morpheme in core)
        positive_weight = sum(len(morpheme) for morpheme in positive)
        inverse_weight = sum(len(morpheme) for morpheme in inverse)
        if core.startswith("多") and len(core) > 1:
            positive_weight += 1
        elif core.startswith("少") and len(core) > 1:
            inverse_weight += 1
        if positive_weight > inverse_weight:
            orientation = "positive"
        elif inverse_weight > positive_weight:
            orientation = "inverse"
        else:
            orientation = "unknown"
        if negated and orientation != "unknown":
            orientation = "inverse" if orientation == "positive" else "positive"
        confidence = "morpheme_composition" if orientation != "unknown" else "unresolved"
        return OrientationResult(orientation, confidence, positive, inverse, negated, core)

    def scalar(self, predicate: str) -> OrientationResult:
        return self._orientation(predicate, self.scalar_positive_morphemes, self.scalar_inverse_morphemes)

    def change(self, predicate: str) -> OrientationResult:
        return self._orientation(predicate, self.change_positive_morphemes, self.change_inverse_morphemes)
