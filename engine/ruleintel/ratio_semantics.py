"""First-class ratio relation semantics.

Ratio is a semantic species in its own right, not an accidental activation of
``divide`` and not a residual part-whole form.  The classifier in this module
consumes already extracted numeric/compositional semantics and returns a
four-way structural verdict: pure ratio, part-whole ratio, part-whole
violation, or incompatible dimensions/roles.  It deliberately has no knowledge
of benchmark rows, answer keys, or entity vocabulary.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import re
from typing import Any

from .units import UnitConversionResolver


class RatioSpecies(str, Enum):
    PURE_RATIO = "pure_ratio"
    PARTWHOLE_RATIO = "partwhole_ratio"
    PARTWHOLE_VIOLATION = "partwhole_violation"
    INCOMPATIBLE = "incompatible_dimensions_or_roles"
    UNRESOLVED = "unresolved_ratio_binding"


@dataclass(frozen=True)
class RatioClassification:
    species: RatioSpecies
    ratio_intent: bool
    surface_form: str = ""
    numerator_entity: str = ""
    denominator_entity: str = ""
    numerator_position: int | None = None
    denominator_position: int | None = None
    numerator_unit: str = ""
    denominator_unit: str = ""
    direction_relative_to_input_order: str = "unresolved"  # forward / reverse / unresolved
    containment_evidence: str = ""
    compatibility: str = "unresolved"  # compatible / incompatible / unresolved
    violation_reason: str = ""
    binding_basis: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "species": self.species.value,
            "ratio_intent": self.ratio_intent,
            "surface_form": self.surface_form,
            "numerator_entity": self.numerator_entity,
            "denominator_entity": self.denominator_entity,
            "numerator_position": self.numerator_position,
            "denominator_position": self.denominator_position,
            "numerator_unit": self.numerator_unit,
            "denominator_unit": self.denominator_unit,
            "direction_relative_to_input_order": self.direction_relative_to_input_order,
            "containment_evidence": self.containment_evidence,
            "compatibility": self.compatibility,
            "violation_reason": self.violation_reason,
            "binding_basis": self.binding_basis,
            "details": dict(self.details),
        }


def ratio_intent_present(text: str) -> bool:
    fraction_marker = "几分之" + "几"
    percent_marker = "百分" + "之几"
    return bool(
        re.search(r"几倍|多少倍|倍数|占比|比重|比值|比率|比例", text)
        or fraction_marker in text
        or percent_marker in text
        or re.search(r"相当于[^，。；;？?]{0,16}(?:倍|比例)", text)
        or re.search(r"相对于[^，。；;？?]{0,16}(?:倍|比例)", text)
    )


def ratio_surface_form(text: str) -> str:
    if "前者" in text and "后者" in text:
        return "two_quantities_then_anaphoric_question"
    if "相对于" in text:
        return "explicit_entity_relative_ratio"
    if re.search(r"[与和跟][^，。；;？?]{0,12}(?:比值|比率)", text):
        return "ordered_quotient_question"
    if "相当于" in text:
        return "explicit_equivalence_ratio"
    if re.search(r"是[^，。；;？?]{1,16}(?:几倍|多少倍)", text):
        return "explicit_copula_ratio"
    fraction_marker = "几分之" + "几"
    percent_marker = "百分" + "之几"
    if re.search(r"占[^，。；;？?]{0,16}多少", text) or ("占" in text and (fraction_marker in text or percent_marker in text)):
        return "share_or_containment_ratio"
    return "ratio_marker_unclassified_surface"


def _mention_rows(semantics: Any) -> dict[str, Any]:
    return {mention.entity: mention for mention in getattr(semantics, "numeric_mentions", ())}


def _normalized_pair(resolver: UnitConversionResolver, left_value: float, left_unit: str, right_value: float, right_unit: str) -> tuple[float, float, str] | None:
    if not resolver.compatible(left_unit, right_unit):
        return None
    if left_unit == right_unit:
        return float(left_value), float(right_value), left_unit
    target = resolver.canonical_target([left_unit, right_unit])
    if target is None:
        return None
    canonical, _dimension = target
    left = resolver.normalize(float(left_value), left_unit, canonical)
    right = resolver.normalize(float(right_value), right_unit, canonical)
    if left is None or right is None:
        return None
    return left[0], right[0], canonical


def _direction(numerator_position: int | None, denominator_position: int | None) -> str:
    if numerator_position is None or denominator_position is None:
        return "unresolved"
    if numerator_position < denominator_position:
        return "forward"
    if numerator_position > denominator_position:
        return "reverse"
    return "unresolved"


def classify_ratio_relation(text: str, slots: Any = None, semantics: Any = None) -> RatioClassification | None:
    """Classify ratio-like input without deciding that division is licensed.

    ``UNRESOLVED`` means ratio intent is visible but numerator/denominator or
    containment roles are not.  It is a boundary outcome, never permission to
    use number order as a hidden semantic binding.
    """

    if not ratio_intent_present(text):
        return None
    if semantics is None:
        from .premise_truth import ComparisonSemanticsExtractor
        semantics = ComparisonSemanticsExtractor().extract(text)
    resolver = UnitConversionResolver(text)
    surface_form = ratio_surface_form(text)
    partwholes = tuple(getattr(semantics, "part_whole_assertions", ()) or ())

    if len(partwholes) == 1:
        row = partwholes[0]
        compatibility = "compatible" if getattr(row, "units_compatible", True) and resolver.compatible(row.whole_unit or row.unit, row.part_unit or row.unit) else "incompatible"
        if compatibility == "incompatible":
            return RatioClassification(
                species=RatioSpecies.INCOMPATIBLE,
                ratio_intent=True,
                surface_form=surface_form,
                numerator_entity=row.part,
                denominator_entity=row.whole,
                numerator_position=row.end,
                denominator_position=row.start,
                numerator_unit=row.part_unit or row.unit,
                denominator_unit=row.whole_unit or row.unit,
                direction_relative_to_input_order=_direction(row.end, row.start),
                containment_evidence=row.evidence,
                compatibility=compatibility,
                violation_reason="part-whole ratio requires a common auditable dimension",
                binding_basis="partwhole_argument_structure",
            )
        normalized = _normalized_pair(resolver, float(row.part_value), row.part_unit or row.unit, float(row.whole_value), row.whole_unit or row.unit)
        if normalized is not None and normalized[0] > normalized[1]:
            return RatioClassification(
                species=RatioSpecies.PARTWHOLE_VIOLATION,
                ratio_intent=True,
                surface_form=surface_form,
                numerator_entity=row.part,
                denominator_entity=row.whole,
                numerator_position=row.end,
                denominator_position=row.start,
                numerator_unit=row.part_unit or row.unit,
                denominator_unit=row.whole_unit or row.unit,
                direction_relative_to_input_order=_direction(row.end, row.start),
                containment_evidence=row.evidence,
                compatibility="compatible",
                violation_reason="part magnitude exceeds whole magnitude under audited normalization",
                binding_basis="partwhole_argument_structure",
                details={"normalized_part": normalized[0], "normalized_whole": normalized[1], "canonical_unit": normalized[2]},
            )
        return RatioClassification(
            species=RatioSpecies.PARTWHOLE_RATIO,
            ratio_intent=True,
            surface_form=surface_form,
            numerator_entity=row.part,
            denominator_entity=row.whole,
            numerator_position=row.end,
            denominator_position=row.start,
            numerator_unit=row.part_unit or row.unit,
            denominator_unit=row.whole_unit or row.unit,
            direction_relative_to_input_order=_direction(row.end, row.start),
            containment_evidence=row.evidence,
            compatibility="compatible",
            binding_basis="partwhole_argument_structure",
        )
    if len(partwholes) > 1:
        return RatioClassification(
            species=RatioSpecies.UNRESOLVED,
            ratio_intent=True,
            surface_form=surface_form,
            compatibility="unresolved",
            violation_reason="multiple candidate part-whole bindings",
            binding_basis="ambiguous_partwhole_candidates",
            details={"candidate_count": len(partwholes)},
        )

    ratio_assertions = [
        assertion for assertion in getattr(semantics, "comparative_assertions", ()) or ()
        if assertion.asserted_order == "subject_ratio_of_object"
    ]
    if len(ratio_assertions) == 1:
        assertion = ratio_assertions[0]
        mentions = _mention_rows(semantics)
        subject = mentions.get(assertion.subject)
        obj = mentions.get(assertion.object)
        if subject is not None and obj is not None:
            compatible = resolver.compatible(subject.unit, obj.unit)
            species = RatioSpecies.PURE_RATIO if compatible else RatioSpecies.INCOMPATIBLE
            return RatioClassification(
                species=species,
                ratio_intent=True,
                surface_form=surface_form,
                numerator_entity=assertion.subject,
                denominator_entity=assertion.object,
                numerator_position=subject.position,
                denominator_position=obj.position,
                numerator_unit=subject.unit,
                denominator_unit=obj.unit,
                direction_relative_to_input_order=_direction(subject.position, obj.position),
                compatibility="compatible" if compatible else "incompatible",
                violation_reason="" if compatible else "pure ratio requires same or reducible dimension",
                binding_basis=assertion.direction_source,
                details={"assertion_span": [assertion.start, assertion.end], "predicate": assertion.predicate},
            )

    return RatioClassification(
        species=RatioSpecies.UNRESOLVED,
        ratio_intent=True,
        surface_form=surface_form,
        compatibility="unresolved",
        violation_reason="ratio intent lacks an auditable numerator/denominator semantic binding",
        binding_basis="missing_semantic_role_binding",
    )
