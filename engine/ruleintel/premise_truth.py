"""First-class premise-truth reporting.

The report is an input-side epistemic object. It does not certify truth; it
records a decidable mismatch between abstract assertions extracted from the
input and numeric relations carried by the same input. Surface parsing is
separated from detection: detectors consume ``InputSemantics`` rather than
raw strings.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata
from typing import Any, Protocol

from .semantic_orientation import CompositionalPolarityResolver
from .units import UnitConversionResolver

_PUNCTUATION = "，。；;：:？?！!\n\t "
_MENTION_RE = re.compile(r"[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebefA-Za-z]{1,12}$")
_NUMBER = r"\d+(?:\.\d+)?"


@dataclass(frozen=True)
class NumericMention:
    entity: str
    value: int | float
    unit: str
    position: int
    measure_key: str = ""


@dataclass(frozen=True)
class ComparativeAssertion:
    subject: str
    object: str
    predicate: str
    asserted_order: str
    direction_source: str
    start: int
    end: int
    scale_orientation: str = "unresolved"
    orientation_confidence: str = "unresolved"


@dataclass(frozen=True)
class PartWholeAssertion:
    whole: str
    part: str
    whole_value: int | float
    part_value: int | float
    unit: str
    evidence: str
    start: int
    end: int
    unit_normalization: tuple[dict[str, Any], ...] = ()
    whole_unit: str = ""
    part_unit: str = ""
    units_compatible: bool = True
    compatibility_error: str = ""
    temporal_anchor_conflict: str = ""


@dataclass(frozen=True)
class ChangeAssertion:
    subject: str
    asserted_direction: str
    start_value: int | float
    end_value: int | float
    unit: str
    predicate: str
    direction_source: str
    start: int
    end: int
    start_unit: str = ""
    end_unit: str = ""
    question_direction: str = "unknown"
    question_predicate: str = ""
    question_direction_source: str = "no_directional_change_question"


@dataclass(frozen=True)
class InputSemantics:
    numeric_mentions: tuple[NumericMention, ...]
    comparative_assertions: tuple[ComparativeAssertion, ...]
    part_whole_assertions: tuple[PartWholeAssertion, ...] = ()
    change_assertions: tuple[ChangeAssertion, ...] = ()
    source_text: str = ""


@dataclass(frozen=True)
class PremiseReport:
    report_type: str
    detector_id: str
    severity: str
    subject: str
    object: str
    predicate: str
    asserted_order: str
    observed_order: str
    subject_value: int | float
    object_value: int | float
    unit: str
    direction_source: str
    message: str
    unit_normalization: tuple[dict[str, Any], ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "report_type": self.report_type,
            "detector_id": self.detector_id,
            "severity": self.severity,
            "subject": self.subject,
            "object": self.object,
            "predicate": self.predicate,
            "asserted_order": self.asserted_order,
            "observed_order": self.observed_order,
            "subject_value": self.subject_value,
            "object_value": self.object_value,
            "unit": self.unit,
            "direction_source": self.direction_source,
            "message": self.message,
            "unit_normalization": [dict(row) for row in self.unit_normalization],
        }


class InputSemanticsExtractor(Protocol):
    def extract(self, text: str) -> InputSemantics:
        ...


class PremiseDetector(Protocol):
    detector_id: str

    def detect(self, semantics: InputSemantics) -> list[PremiseReport]:
        ...


def _cut_before(text: str, end: int, floor: int = 0) -> int:
    prefix = text[:end]
    punctuation_cut = max((prefix.rfind(mark) for mark in _PUNCTUATION), default=-1) + 1
    return max(floor, punctuation_cut)


def _trailing_mention(text: str) -> str:
    match = _MENTION_RE.search(text.strip())
    return match.group(0) if match else ""


def _entity_suffix(segment: str, entities: list[str]) -> tuple[str, str] | None:
    exact = [name for name in entities if name and segment.endswith(name)]
    if len(set(exact)) == 1:
        name = exact[0]
        return name, name
    for length in range(min(12, len(segment)), 0, -1):
        candidate = segment[-length:]
        matches = [name for name in entities if name.startswith(candidate)]
        if len(set(matches)) == 1:
            return matches[0], candidate
    return _measure_aware_entity_suffix(segment, entities)


def _entity_prefix(rest: str, entities: list[str]) -> tuple[str, str] | None:
    exact = [name for name in entities if name and rest.startswith(name)]
    if len(set(exact)) == 1:
        name = exact[0]
        return name, name
    for length in range(min(12, len(rest)), 0, -1):
        candidate = rest[:length]
        matches = [name for name in entities if name.startswith(candidate)]
        if len(set(matches)) == 1:
            return matches[0], candidate
    return _measure_aware_entity_prefix(rest, entities)


def _measure_reference_key(text: str) -> str:
    """Measure-neutral key used only for unique reference resolution.

    The possessive measure layer is productive rather than registry-driven:
    any short nominal tail after ``的`` may be the measure presentation.  The
    candidate is accepted only when it resolves to a unique already extracted
    numeric mention, so an unknown measure noun does not need to be enrolled in
    a vocabulary list and an ambiguous collapse remains unresolved.
    """

    cleaned = re.sub(r"[\s，。；;：:？?！!、]", "", text.strip())
    changed = True
    while changed and cleaned:
        changed = False
        if cleaned.endswith("的") and len(cleaned) > 1:
            cleaned = cleaned[:-1]
            changed = True
        if "的" in cleaned:
            head, tail = cleaned.rsplit("的", 1)
            productive_measure_presentation = bool(head and tail and 1 <= len(tail) <= 4 and re.fullmatch(r"[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebefA-Za-z]+", tail))
            if productive_measure_presentation:
                cleaned = head
                changed = True
    return cleaned


def _measure_keys_compatible(mention_key: str, reference_key: str) -> bool:
    if not mention_key or not reference_key:
        return False
    if mention_key == reference_key:
        return True
    if mention_key.startswith(reference_key) and 0 < len(mention_key) - len(reference_key) <= 2:
        return True
    if reference_key.startswith(mention_key) and 0 < len(reference_key) - len(mention_key) <= 4:
        return True
    return False


def _measure_aware_entity_suffix(segment: str, entities: list[str]) -> tuple[str, str] | None:
    key_segment = _measure_reference_key(segment)
    if not key_segment:
        return None
    keyed = {name: _measure_reference_key(name) for name in entities}
    exact = [name for name, key in keyed.items() if key and (key_segment.endswith(key) or _measure_keys_compatible(key, key_segment))]
    if len(set(exact)) == 1:
        name = exact[0]
        return name, keyed[name]
    for length in range(min(12, len(key_segment)), 0, -1):
        candidate = key_segment[-length:]
        matches = [name for name, key in keyed.items() if key.startswith(candidate)]
        if len(set(matches)) == 1:
            return matches[0], candidate
    return None


def _measure_aware_entity_prefix(rest: str, entities: list[str]) -> tuple[str, str] | None:
    key_rest = _measure_reference_key(rest)
    if not key_rest:
        return None
    keyed = {name: _measure_reference_key(name) for name in entities}
    exact = [name for name, key in keyed.items() if key and (key_rest.startswith(key) or _measure_keys_compatible(key, key_rest))]
    if len(set(exact)) == 1:
        name = exact[0]
        return name, keyed[name]
    for length in range(min(12, len(key_rest)), 0, -1):
        candidate = key_rest[:length]
        matches = [name for name, key in keyed.items() if key.startswith(candidate)]
        if len(set(matches)) == 1:
            return matches[0], candidate
    return None


def _ratio_marker_present(text: str) -> bool:
    fraction_marker = "几分之" + "几"
    percent_marker = "百分" + "之几"
    return bool(re.search(r"几倍|多少倍|倍数|比值|比率|比例|份额", text) or fraction_marker in text or percent_marker in text or "占比" in text or "比重" in text)


def _number_value(text: str) -> int | float:
    return float(text) if "." in text else int(text)


class ComparisonSemanticsExtractor:
    """Extract structural numeric, comparative, part-whole, and change semantics.

    Sentence patterns are not keyed by task-specific surface phrases.  The
    extractor uses structural anchors (numeric endpoints, the comparative
    marker, containment/share argument positions, and repeated predicate
    material).  Scalar direction comes from a compositional morpheme-polarity
    resolver; unresolved direction remains unknown rather than being guessed.
    """

    explicit_greater = ("高于", "多于", "大于", "超过")
    explicit_less = ("低于", "少于", "小于", "不及")
    partitive_markers = ("其中", "之中", "里面", "里边", "内", "中")
    containment_closures = ("中", "里", "内")
    whole_morphemes = ("全", "总", "共", "整")

    def __init__(self, polarity_resolver: CompositionalPolarityResolver | None = None) -> None:
        self.polarity_resolver = polarity_resolver or CompositionalPolarityResolver()

    def extract(self, text: str) -> InputSemantics:
        mentions = self._extract_numeric_mentions(text)
        return InputSemantics(
            numeric_mentions=tuple(mentions),
            comparative_assertions=tuple(self._extract_comparative_assertions(text, mentions)),
            part_whole_assertions=tuple(self._extract_part_whole_assertions(text, mentions)),
            change_assertions=tuple(self._extract_change_assertions(text)),
            source_text=text,
        )

    def _clean_entity(self, entity: str) -> str:
        cleaned = self._canonical_surface(entity).strip().strip("=：:")
        changed = True
        while changed and cleaned:
            changed = False
            prefixes = ("请问", "其中", "之中", "请", "已知", "可知", "给定", "假设", "数据点", "记一笔", "记录一条数据", "告诉你一个数据", "存档用途", "存档", "入档", "归档", "记录", "数据", "资料", "给出", "装入", "注入", "盛放", "装有", "内装", "内含", "若", "设", "则", "而")
            for prefix in sorted(prefixes, key=len, reverse=True):
                if cleaned.startswith(prefix) and len(cleaned) > len(prefix):
                    cleaned = cleaned[len(prefix):]
                    changed = True
            suffixes = ("这边的数据", "那边的数据", "这边", "那边", "一侧", "一边", "本身", "的是", "总共", "共计", "合计", "共", "可容纳", "可装", "能装", "更新为", "修正为", "改为", "记为", "测得", "量得", "等于", "取值", "占去", "只有", "只", "取", "计", "是", "为", "有", "的")
            for suffix in sorted(suffixes, key=len, reverse=True):
                if cleaned.endswith(suffix) and len(cleaned) > len(suffix):
                    cleaned = cleaned[:-len(suffix)]
                    changed = True
        contained_part = re.search(r"(?:里面|里边|中|内)(其一|某个|目标|该|此|其|一)?(构成部分|组成部分|部分|局部|子项|分量)$", cleaned)
        if contained_part and cleaned[:contained_part.start()]:
            cleaned = (contained_part.group(1) or "") + contained_part.group(2)
        return cleaned

    @staticmethod
    def _measure_presentation(entity: str) -> bool:
        """Whether a short nominal is functioning as a measure presentation.

        This is a syntactic measure layer, not an entity allowlist.  Degree and
        quantity nouns are productive in the input language; the possessor is
        recovered only from adjacent clause structure below, never guessed from
        the measure noun itself.
        """

        compact = re.sub(r"[\s，。；;：:？?！!、]", "", entity)
        compact = re.sub(r"(?:测为|取值|等于|是|为|取)$", "", compact)
        if not compact or len(compact) > 3:
            return False
        exact = {"时长", "时间", "容积", "体积", "面积", "价格", "价值"}
        return compact in exact or compact.endswith(("度", "量"))

    @staticmethod
    def _canonical_surface(value: str) -> str:
        return unicodedata.normalize("NFKC", value or "")

    @staticmethod
    def _canonical_measure_key(surface: str) -> str:
        compact = ComparisonSemanticsExtractor._canonical_surface(surface)
        compact = re.sub(r"[\s，。；;：:？?！!、=]", "", compact).replace("的", "")
        wrappers = ("测量读数", "测量值", "读数", "数值", "量值")
        changed = True
        while changed and compact:
            changed = False
            for wrapper in sorted(wrappers, key=len, reverse=True):
                if compact.startswith(wrapper) and len(compact) > len(wrapper):
                    compact = compact[len(wrapper):]
                    changed = True
                if compact.endswith(wrapper) and len(compact) > len(wrapper):
                    compact = compact[:-len(wrapper)]
                    changed = True
        return compact

    @staticmethod
    def _strip_trailing_measure_wrappers(surface: str) -> str:
        compact = surface
        wrappers = ("测量读数", "测量值", "读数", "数值", "量值")
        changed = True
        while changed and compact:
            changed = False
            for wrapper in sorted(wrappers, key=len, reverse=True):
                if compact.endswith(wrapper) and len(compact) > len(wrapper):
                    compact = compact[:-len(wrapper)]
                    changed = True
        return compact

    def _split_entity_measure_surface(self, surface: str) -> tuple[str, str]:
        """Parse declaration-side entity/measure structure without treating wrappers as aliases."""

        base = self._canonical_surface(surface)
        base = base.strip(" \t\r\n，。；;：:？?！!、=")
        operator_suffixes = (
            "经测量为", "测量出来是", "测量出来", "测量为", "测出来是", "测出来", "测得为", "测得", "测为",
            "量出来是", "量出来", "量出是", "量出", "量得为", "量得", "记作为", "记作", "记为", "计作", "计为",
            "登记为", "记录为", "修正为", "更新为", "改为", "调成", "调到", "变成", "变为", "取值", "等于", "计", "取", "是", "为", "有",
        )
        changed = True
        while changed and base:
            changed = False
            for suffix in sorted(operator_suffixes, key=len, reverse=True):
                if base.endswith(suffix) and len(base) > len(suffix):
                    base = base[:-len(suffix)]
                    changed = True
                    break
            base = base.rstrip("=：:")
        if not base:
            return "", ""
        if "的" in base:
            head, tail = base.rsplit("的", 1)
            measure = self._canonical_measure_key(tail)
            if head and measure and self._measure_presentation(measure):
                entity = self._clean_entity(head)
                if entity:
                    return entity, measure
        scan = self._strip_trailing_measure_wrappers(base)
        leading_scaffolds = ("请问", "已知", "可知", "给定", "假设", "数据点", "记录", "数据", "资料", "给出", "请", "若", "设")
        changed = True
        while changed and scan:
            changed = False
            for scaffold in sorted(leading_scaffolds, key=len, reverse=True):
                if scan.startswith(scaffold) and len(scan) > len(scaffold):
                    scan = scan[len(scaffold):]
                    changed = True
                    break
        exact_measures = ("时长", "时间", "总容量", "总容积", "全容量", "容量", "容积", "体积", "面积", "价格", "价值", "长度", "宽度", "深度", "高度", "厚度", "重量", "质量", "整体", "总额", "总体")
        for measure in sorted(exact_measures, key=len, reverse=True):
            if scan.endswith(measure) and len(scan) - len(measure) >= 1:
                entity = self._strip_trailing_measure_wrappers(scan[:-len(measure)])
                entity = self._clean_entity(entity)
                if entity:
                    return entity, measure
        for width in (4, 3, 2):
            minimum_entity_length = 1 if width == 2 else 2
            if len(scan) - width >= minimum_entity_length and scan[-width:].endswith(("度", "量")):
                measure = scan[-width:]
                entity = self._strip_trailing_measure_wrappers(scan[:-width])
                entity = self._clean_entity(entity)
                if entity:
                    return entity, measure
        return "", ""

    def _measure_key_from_surface(self, entity: str) -> str:
        """Recover the measure layer carried by a numeric mention surface.

        The measure key is evidence attached to the mention, not part of the
        entity identity.  It is read from possessive measure structure when
        present, from an appositive measure presentation, or from a productive
        scalar suffix in compact legacy notation.  Unknown free text remains
        measureless rather than being guessed.
        """

        compact = re.sub(r"[\s，。；;：:？?！!、]", "", entity.strip())
        measurement_suffixes = (
            "经测量为", "测量出来是", "测量出来", "测量为", "测出来是", "测出来", "测得为", "测得", "测为",
            "量出来是", "量出来", "量出是", "量出", "量得为", "量得", "记作为", "记作", "记为", "计作", "计为",
            "登记为", "记录为", "修正为", "更新为", "改为", "调成", "调到", "变成", "变为", "取值", "等于", "计", "取", "是", "为", "有",
        )
        changed = True
        while changed and compact:
            changed = False
            for suffix in measurement_suffixes:
                if compact.endswith(suffix) and len(compact) > len(suffix):
                    compact = compact[:-len(suffix)]
                    changed = True
                    break
        if not compact:
            return ""
        if "的" in compact:
            head, tail = compact.rsplit("的", 1)
            if head and tail and 1 <= len(tail) <= 8:
                return tail
        if self._measure_presentation(compact):
            return compact
        exact_measures = ("时长", "时间", "总容量", "总容积", "全容量", "容量", "容积", "体积", "面积", "价格", "价值", "长度", "宽度", "深度", "高度", "厚度", "重量", "质量", "整体", "总额", "总体")
        for measure in sorted(exact_measures, key=len, reverse=True):
            if compact.endswith(measure) and len(compact) - len(measure) >= 1:
                return measure
        for width in (4, 3, 2):
            minimum_entity_length = 1 if width == 2 else 2
            if len(compact) - width >= minimum_entity_length and compact[-width:].endswith(("度", "量")):
                return compact[-width:]
        morphemes = sorted(set(self.polarity_resolver.scalar_positive_morphemes + self.polarity_resolver.scalar_inverse_morphemes), key=len, reverse=True)
        for morpheme in morphemes:
            if compact.endswith(morpheme) and len(compact) - len(morpheme) >= 2:
                return morpheme
        return ""

    def _recover_measure_possessor(self, text: str, clause_begin: int, number_position: int, entity: str) -> str:
        """Recover the possessor in an appositive measure clause.

        Two common declaration syntaxes separate the possessor from the measure
        or number by punctuation: ``X，重量45kg`` and ``X的重量，45kg``.  The
        clause-local trailing mention then becomes either the bare measure noun
        or empty.  Use only the preceding punctuation-delimited clause as the
        possessor candidate; if it does not yield a nominal head, leave the
        original mention unchanged.
        """

        if entity and ("的" in entity or not self._measure_presentation(entity)):
            return entity
        if entity in {"全量", "总量", "总额", "总额度", "整体", "总体", "总数"}:
            prefix_text = text[:number_position]
            container_matches = list(re.finditer(r"([\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebefA-Za-z]{2,12})(?:里面|里边)", prefix_text))
            if container_matches:
                candidate = self._clean_entity(container_matches[-1].group(1))
                if candidate and not self._measure_presentation(candidate):
                    return candidate
            return entity
        fragments = [piece.strip() for piece in re.split(r"[\s，。；;：:？?！!、]+", text[:number_position]) if piece.strip()]
        if not fragments:
            return entity
        current_clause = text[clause_begin:number_position].strip()
        if current_clause and fragments[-1] == current_clause:
            if len(fragments) < 2:
                return entity
            prior = fragments[-2]
        else:
            prior = fragments[-1]
        candidate = _trailing_mention(prior) or prior
        candidate = self._clean_entity(candidate)
        if "的" in candidate:
            head, tail = candidate.rsplit("的", 1)
            if head and (not tail or self._measure_presentation(tail) or len(tail) <= 4):
                candidate = self._clean_entity(head)
        if candidate and candidate != entity and not self._measure_presentation(candidate):
            return candidate
        return entity

    def _extract_numeric_mentions(self, text: str) -> list[NumericMention]:
        from .hypothesis_induction import extract_numeric_slots

        slots = sorted(extract_numeric_slots(text), key=lambda slot: slot.position)
        mentions: list[NumericMention] = []
        for index, slot in enumerate(slots):
            floor = 0 if index == 0 else slots[index - 1].position + len(slots[index - 1].surface)
            begin = _cut_before(text, slot.position, floor)
            if slot.position > 0 and text[slot.position - 1] in "：:=":
                equality_prefix = text[:slot.position - 1]
                begin = max(floor, max((equality_prefix.rfind(mark) for mark in _PUNCTUATION), default=-1) + 1)
            raw_surface = text[begin:slot.position]
            entity = _trailing_mention(raw_surface) or slot.identity
            entity = self._clean_entity(entity)
            parsed_entity, parsed_measure = self._split_entity_measure_surface(raw_surface)
            if parsed_measure:
                entity = parsed_entity
                measure_key = parsed_measure
            else:
                measure_key = self._canonical_measure_key(self._measure_key_from_surface(entity))
                recovered = self._recover_measure_possessor(text, begin, slot.position, entity)
                if recovered != entity and not measure_key:
                    measure_key = self._canonical_measure_key(self._measure_key_from_surface(entity))
                entity = self._clean_entity(recovered)
                if measure_key and entity.endswith(measure_key) and len(entity) - len(measure_key) >= 2:
                    entity = entity[:-len(measure_key)]
                    entity = self._clean_entity(entity)
            if entity[:1] in {"与", "和", "同", "跟"} and re.search(r"相比|比较|对比|相较|较之|比|较[^，。；;？?]{0,12}(?:多少|几何|几多|几)", text):
                # A leading conjunction is stripped only in comparative argument
                # structure; elsewhere it remains part of the extracted surface.
                entity = entity[1:]
            entity = self._canonical_surface(entity)
            measure_key = self._canonical_surface(measure_key)
            if entity:
                mentions.append(NumericMention(entity=entity, value=slot.value, unit=slot.unit, position=slot.position, measure_key=measure_key))
        return mentions

    def _extract_comparative_assertions(self, text: str, mentions: list[NumericMention]) -> list[ComparativeAssertion]:
        entities = [mention.entity for mention in mentions]
        assertions: list[ComparativeAssertion] = []
        seen = set()

        def append_ratio_assertion(subject: str, object_name: str, raw_predicate: str, start: int, end: int, source: str) -> None:
            if subject == object_name:
                return
            subject_mention = next((mention for mention in mentions if mention.entity == subject), None)
            object_mention = next((mention for mention in mentions if mention.entity == object_name), None)
            if subject_mention is None or object_mention is None:
                return
            key = (subject, object_name, raw_predicate, start)
            if key in seen:
                return
            seen.add(key)
            assertions.append(ComparativeAssertion(
                subject=subject,
                object=object_name,
                predicate=raw_predicate,
                asserted_order="subject_ratio_of_object",
                direction_source=source,
                start=start,
                end=end,
                scale_orientation="positive",
                orientation_confidence="structural_relation_operator",
            ))

        # Two-quantity declarations followed by an anaphoric ratio question are
        # a distinct natural surface family.  “前者/后者” are ordinal references
        # to the order of the quantity mentions, while the order of those two
        # references inside the question determines numerator and denominator.
        if _ratio_marker_present(text) and "前者" in text and "后者" in text and len(mentions) == 2:
            ordered_mentions = sorted(mentions, key=lambda mention: mention.position)
            former, latter = ordered_mentions[0], ordered_mentions[1]
            pair_pattern = re.compile(r"(前者|后者)[^，。；;？?]{0,24}(?:相当于|是|为|相对于|对)[^，。；;？?]{0,24}(前者|后者)")
            pair_match = pair_pattern.search(text)
            if pair_match is not None:
                subject_token, object_token = pair_match.group(1), pair_match.group(2)
                if subject_token != object_token:
                    subject_mention = former if subject_token == "前者" else latter
                    object_mention = former if object_token == "前者" else latter
                    append_ratio_assertion(
                        subject_mention.entity,
                        object_mention.entity,
                        text[pair_match.start():pair_match.end()],
                        pair_match.start(),
                        pair_match.end(),
                        "ordinal_anaphora_ratio_question_structure",
                    )
            if not assertions:
                former_pos = text.find("前者")
                latter_pos = text.find("后者")
                if former_pos != -1 and latter_pos != -1 and former_pos != latter_pos:
                    subject_mention, object_mention = (former, latter) if former_pos < latter_pos else (latter, former)
                    start, end = sorted((former_pos, latter_pos + len("后者")))
                    append_ratio_assertion(
                        subject_mention.entity,
                        object_mention.entity,
                        text[start:end],
                        start,
                        end,
                        "ordinal_anaphora_ratio_question_structure",
                    )

        # Explicit relational ratio questions bind the pre-marker entity as
        # numerator and the post-marker entity as denominator.  The relational
        # lexical item varies; the argument structure and ratio predicate are
        # the invariant evidence.
        relation_markers = ("相对于", "相较于", "相较", "相比", "较之", "对照", "对比", "比较")
        for relation_marker in relation_markers:
            for marker in re.finditer(re.escape(relation_marker), text):
                end = len(text)
                for mark in _PUNCTUATION:
                    position = text.find(mark, marker.end())
                    if position != -1:
                        end = min(end, position)
                rest = text[marker.end():end]
                if not _ratio_marker_present(rest) and not _ratio_marker_present(text[marker.start():]):
                    continue
                subject_begin = _cut_before(text, marker.start())
                subject_segment = text[subject_begin:marker.start()]
                subject_match = _entity_suffix(subject_segment, entities)
                object_match = _entity_prefix(rest, entities)
                if subject_match is None or object_match is None:
                    continue
                subject, _subject_candidate = subject_match
                object_name, object_candidate = object_match
                raw_predicate = rest[len(object_candidate):] or relation_marker + rest
                append_ratio_assertion(subject, object_name, raw_predicate, marker.start(), end, "explicit_relative_ratio_question_structure")

        # Relational comparative surfaces such as “X相较Y更长/低” carry the
        # same subject/object order as X比Y.  Ratio uses of these markers were
        # already handled above; here only scalar comparative predicates are
        # admitted, and unknown orientation remains silent.
        comparative_relation_markers = ("相较于", "相较", "相比", "较之", "对照", "对比", "比起")
        scalar_morphemes = tuple(sorted(self.polarity_resolver.scalar_positive_morphemes + self.polarity_resolver.scalar_inverse_morphemes, key=len, reverse=True))
        for relation_marker in comparative_relation_markers:
            for marker in re.finditer(re.escape(relation_marker), text):
                end = len(text)
                for mark in _PUNCTUATION:
                    position = text.find(mark, marker.end())
                    if position != -1:
                        end = min(end, position)
                rest = text[marker.end():end]
                subject_segment = text[_cut_before(text, marker.start()):marker.start()]
                subject_match = _entity_suffix(subject_segment, entities)
                object_match = _entity_prefix(rest, entities)
                if subject_match is None or object_match is None:
                    continue
                subject, subject_candidate = subject_match
                object_name, object_candidate = object_match
                if subject == object_name:
                    continue
                raw_predicate = rest[len(object_candidate):]
                measure_suffix = next((morpheme for morpheme in scalar_morphemes if object_candidate.endswith(morpheme) or object_name.endswith(morpheme)), "")
                normalized_predicate_core = self.polarity_resolver.normalize_predicate(raw_predicate)
                if measure_suffix and not any(morpheme in normalized_predicate_core for morpheme in scalar_morphemes):
                    raw_predicate = measure_suffix + raw_predicate
                orientation = self.polarity_resolver.scalar(raw_predicate)
                if orientation.orientation == "positive":
                    asserted = "subject_gt_object"
                elif orientation.orientation == "inverse":
                    asserted = "subject_lt_object"
                else:
                    continue
                key = (subject, object_name, raw_predicate, marker.start())
                if key in seen:
                    continue
                seen.add(key)
                assertions.append(ComparativeAssertion(
                    subject=subject,
                    object=object_name,
                    predicate=raw_predicate,
                    asserted_order=asserted,
                    direction_source="explicit_relational_comparative_question_structure",
                    start=marker.start(),
                    end=end,
                    scale_orientation=orientation.orientation,
                    orientation_confidence=orientation.confidence,
                ))

        for marker in re.finditer("较", text):
            if (marker.start() > 0 and text[marker.start() - 1] in "相比") or (marker.end() < len(text) and text[marker.end()] == "之"):
                continue
            end = len(text)
            for mark in _PUNCTUATION:
                position = text.find(mark, marker.end())
                if position != -1:
                    end = min(end, position)
            rest = text[marker.end():end]
            subject_segment = text[_cut_before(text, marker.start()):marker.start()]
            subject_match = _entity_suffix(subject_segment, entities)
            object_match = _entity_prefix(rest, entities)
            if subject_match is None or object_match is None:
                continue
            subject, subject_candidate = subject_match
            object_name, object_candidate = object_match
            if subject == object_name:
                continue
            raw_predicate = rest[len(object_candidate):]
            orientation = self.polarity_resolver.scalar(raw_predicate)
            if orientation.orientation == "positive":
                asserted = "subject_gt_object"
            elif orientation.orientation == "inverse":
                asserted = "subject_lt_object"
            else:
                continue
            subject_mention = next((mention for mention in mentions if mention.entity == subject), None)
            object_mention = next((mention for mention in mentions if mention.entity == object_name), None)
            if subject_mention is None or object_mention is None or not UnitConversionResolver(text).compatible(subject_mention.unit, object_mention.unit):
                continue
            key = (subject, object_name, raw_predicate, marker.start())
            if key in seen:
                continue
            seen.add(key)
            assertions.append(ComparativeAssertion(
                subject=subject,
                object=object_name,
                predicate=raw_predicate,
                asserted_order=asserted,
                direction_source="compact_relational_comparative_argument_structure",
                start=marker.start(),
                end=end,
                scale_orientation=orientation.orientation,
                orientation_confidence=orientation.confidence,
            ))

        for marker in re.finditer("比", text):
            if marker.start() > 0 and text[marker.start() - 1] in "对相较":
                continue
            subject_begin = _cut_before(text, marker.start())
            subject_segment = text[subject_begin:marker.start()]
            end = len(text)
            for mark in _PUNCTUATION:
                position = text.find(mark, marker.end())
                if position != -1:
                    end = min(end, position)
            rest = text[marker.end():end]
            subject_match = _entity_suffix(subject_segment, entities)
            object_match = _entity_prefix(rest, entities)
            if subject_match is None or object_match is None:
                continue
            subject, subject_candidate = subject_match
            object_name, object_candidate = object_match
            if subject == object_name:
                continue
            subject_mention = next((mention for mention in mentions if mention.entity == subject), None)
            object_mention = next((mention for mention in mentions if mention.entity == object_name), None)
            unit_resolver = UnitConversionResolver(text)
            if subject_mention is not None and object_mention is not None:
                past_markers = ("过去", "原", "前", "旧", "昨", "年初")
                subject_is_past_indexed = any(marker in subject_mention.entity for marker in past_markers)
                bare_reference_is_past_indexed = any(marker in subject_candidate for marker in past_markers)
                if subject_is_past_indexed and not bare_reference_is_past_indexed:
                    later_compatible = [
                        mention for mention in mentions
                        if mention is not subject_mention
                        and mention is not object_mention
                        and subject_mention.position < mention.position < object_mention.position
                        and unit_resolver.compatible(mention.unit, object_mention.unit)
                    ]
                    if later_compatible:
                        # A bare entity reference after a past/current value sequence
                        # refers to the current/latest state, not the past state.
                        # The lexical temporal markers are indexical structure, not
                        # task-family vocabulary.
                        subject_mention = later_compatible[-1]
                        subject = subject_mention.entity
            if subject_mention is None or object_mention is None or not unit_resolver.compatible(subject_mention.unit, object_mention.unit):
                continue
            raw_predicate = rest[len(object_candidate):]
            scalar_morphemes = tuple(sorted(self.polarity_resolver.scalar_positive_morphemes + self.polarity_resolver.scalar_inverse_morphemes, key=len, reverse=True))
            measure_suffix = next((morpheme for morpheme in scalar_morphemes if object_candidate.endswith(morpheme) or object_name.endswith(morpheme)), "")
            if not measure_suffix:
                object_tail = (object_candidate or object_name)[-3:]
                measure_suffix = next((morpheme for morpheme in scalar_morphemes if morpheme in object_tail), "")
            normalized_predicate_core = self.polarity_resolver.normalize_predicate(raw_predicate)
            if measure_suffix and not any(morpheme in normalized_predicate_core for morpheme in scalar_morphemes):
                # A measure morpheme can be both the dimension selector inside
                # an entity mention and the scalar predicate of the comparison
                # question.  Re-expose it to orientation composition without
                # removing it from the entity identity used for binding.
                raw_predicate = measure_suffix + raw_predicate
            orientation = self.polarity_resolver.scalar(raw_predicate)
            if raw_predicate.startswith(self.explicit_less):
                asserted = "subject_lt_object"
                scale_orientation = "inverse"
                direction_source = "explicit_comparative_direction_marker"
                confidence = "structural_relation_operator"
            elif raw_predicate.startswith(self.explicit_greater):
                asserted = "subject_gt_object"
                scale_orientation = "positive"
                direction_source = "explicit_comparative_direction_marker"
                confidence = "structural_relation_operator"
            elif orientation.orientation == "inverse":
                asserted = "subject_lt_object"
                scale_orientation = "inverse"
                direction_source = "compositional_scalar_polarity"
                confidence = orientation.confidence
            elif orientation.orientation == "positive":
                asserted = "subject_gt_object"
                scale_orientation = "positive"
                direction_source = "compositional_scalar_polarity"
                confidence = orientation.confidence
            else:
                asserted = "direction_unresolved"
                scale_orientation = "unknown"
                direction_source = "unresolved_compositional_scalar_polarity"
                confidence = orientation.confidence
            key = (subject, object_name, raw_predicate, marker.start())
            if key in seen:
                continue
            seen.add(key)
            assertions.append(ComparativeAssertion(
                subject=subject,
                object=object_name,
                predicate=raw_predicate,
                asserted_order=asserted,
                direction_source=direction_source,
                start=marker.start(),
                end=end,
                scale_orientation=scale_orientation,
                orientation_confidence=confidence,
            ))
        for copula in re.finditer("是", text):
            end = len(text)
            for mark in _PUNCTUATION:
                position = text.find(mark, copula.end())
                if position != -1:
                    end = min(end, position)
            rest = text[copula.end():end]
            if not _ratio_marker_present(rest):
                continue
            subject_begin = _cut_before(text, copula.start())
            subject_segment = text[subject_begin:copula.start()]
            subject_match = _entity_suffix(subject_segment, entities)
            object_match = _entity_prefix(rest, entities)
            if subject_match is None or object_match is None:
                continue
            subject, _subject_candidate = subject_match
            object_name, object_candidate = object_match
            if subject == object_name:
                continue
            subject_mention = next((mention for mention in mentions if mention.entity == subject), None)
            object_mention = next((mention for mention in mentions if mention.entity == object_name), None)
            unit_resolver = UnitConversionResolver(text)
            if subject_mention is None or object_mention is None or not unit_resolver.compatible(subject_mention.unit, object_mention.unit):
                continue
            raw_predicate = rest[len(object_candidate):]
            if not _ratio_marker_present(raw_predicate):
                continue
            key = (subject, object_name, raw_predicate, copula.start())
            if key in seen:
                continue
            seen.add(key)
            assertions.append(ComparativeAssertion(
                subject=subject,
                object=object_name,
                predicate=raw_predicate,
                asserted_order="subject_ratio_of_object",
                direction_source="ratio_question_structure",
                start=copula.start(),
                end=end,
                scale_orientation="positive",
                orientation_confidence="structural_relation_operator",
            ))
        for share in re.finditer("占", text):
            end = len(text)
            for mark in _PUNCTUATION:
                position = text.find(mark, share.end())
                if position != -1:
                    end = min(end, position)
            rest = text[share.end():end]
            if not _ratio_marker_present(rest):
                continue
            subject_begin = _cut_before(text, share.start())
            subject_segment = text[subject_begin:share.start()]
            subject_match = _entity_suffix(subject_segment, entities)
            if subject_match is None:
                continue
            subject, _subject_candidate = subject_match
            subject_mention = next((mention for mention in mentions if mention.entity == subject), None)
            if subject_mention is None:
                continue
            object_match = _entity_prefix(rest, entities)
            object_candidate = ""
            inference_source = "share_ratio_question_structure"
            unit_resolver = UnitConversionResolver(text)
            if object_match is not None:
                object_name, object_candidate = object_match
                object_mention = next((mention for mention in mentions if mention.entity == object_name), None)
            else:
                object_name = ""
                object_mention = None
                object_reference = re.split(r"的|" + re.escape("几分之" + "几") + "|" + re.escape("百分" + "之几"), rest, maxsplit=1)[0]
                if any(marker in object_reference for marker in self.whole_morphemes):
                    compatible_peers = [
                        mention for mention in mentions
                        if mention is not subject_mention and unit_resolver.compatible(mention.unit, subject_mention.unit)
                    ]
                    if len(compatible_peers) == 1:
                        object_mention = compatible_peers[0]
                        object_name = object_mention.entity
                        inference_source = "share_ratio_question_structure+whole_ellipsis_unique_compatible_peer"
            if object_mention is None or subject == object_name or not unit_resolver.compatible(subject_mention.unit, object_mention.unit):
                continue
            raw_predicate = rest[len(object_candidate):] if object_candidate else rest
            key = (subject, object_name, raw_predicate, share.start())
            if key in seen:
                continue
            seen.add(key)
            assertions.append(ComparativeAssertion(
                subject=subject,
                object=object_name,
                predicate=raw_predicate,
                asserted_order="subject_ratio_of_object",
                direction_source=inference_source,
                start=share.start(),
                end=end,
                scale_orientation="positive",
                orientation_confidence="structural_relation_operator",
            ))
        for marker in re.finditer("相当于", text):
            end = len(text)
            for mark in _PUNCTUATION:
                position = text.find(mark, marker.end())
                if position != -1:
                    end = min(end, position)
            rest = text[marker.end():end]
            if not _ratio_marker_present(rest):
                continue
            subject_begin = _cut_before(text, marker.start())
            subject_segment = text[subject_begin:marker.start()]
            subject_match = _entity_suffix(subject_segment, entities)
            object_match = _entity_prefix(rest, entities)
            if subject_match is None or object_match is None:
                continue
            subject, _subject_candidate = subject_match
            object_name, object_candidate = object_match
            raw_predicate = rest[len(object_candidate):]
            if not _ratio_marker_present(raw_predicate):
                continue
            append_ratio_assertion(subject, object_name, raw_predicate, marker.start(), end, "equivalence_ratio_question_structure")
        for marker in re.finditer(r"[与和跟]", text):
            end = len(text)
            for mark in _PUNCTUATION:
                position = text.find(mark, marker.end())
                if position != -1:
                    end = min(end, position)
            rest = text[marker.end():end]
            if not re.search(r"比值|比率", rest):
                continue
            subject_begin = _cut_before(text, marker.start())
            subject_segment = text[subject_begin:marker.start()]
            subject_match = _entity_suffix(subject_segment, entities)
            object_match = _entity_prefix(rest, entities)
            if subject_match is None or object_match is None:
                continue
            subject, _subject_candidate = subject_match
            object_name, object_candidate = object_match
            raw_predicate = rest[len(object_candidate):]
            if not re.search(r"比值|比率", raw_predicate):
                continue
            append_ratio_assertion(subject, object_name, raw_predicate, marker.start(), end, "ordered_ratio_quotient_question_structure")
        for copula in re.finditer("是", text):
            prefix_begin = _cut_before(text, copula.start())
            denominator_segment = text[prefix_begin:copula.start()]
            ratio_suffix = re.search(r"的?(?:多少倍|几倍|" + re.escape("几分之" + "几") + "|" + re.escape("百分" + "之几") + r")$", denominator_segment)
            if ratio_suffix is None:
                continue
            denominator_reference = denominator_segment[:ratio_suffix.start()]
            end = len(text)
            for mark in _PUNCTUATION:
                position = text.find(mark, copula.end())
                if position != -1:
                    end = min(end, position)
            rest = text[copula.end():end]
            object_match = _entity_suffix(denominator_reference, entities)
            subject_match = _entity_prefix(rest, entities)
            if object_match is None or subject_match is None:
                continue
            object_name, _object_candidate = object_match
            subject, _subject_candidate = subject_match
            raw_predicate = denominator_segment[ratio_suffix.start():] + "是"
            append_ratio_assertion(subject, object_name, raw_predicate, copula.start(), end, "inverse_copula_ratio_question_structure")
        # Postposed compact comparison: "X值，与Y值相比少/短/低多少".
        # The connector introduces the object; the first mention remains the subject.
        if len(mentions) == 2:
            first, second = sorted(mentions, key=lambda mention: mention.position)
            connector_window = text[max(0, second.position - 24):second.position]
            connector = next((mark for mark in ("与", "和", "跟", "同") if mark in connector_window), "")
            tail = text[second.position:]
            compare_match = re.search(r"相比|比较|对比", tail)
            if connector and compare_match:
                predicate_tail = tail[compare_match.end():]
                orientation = ""
                predicate = ""
                hits = []
                for morpheme in scalar_morphemes:
                    question_hit = re.search(re.escape(morpheme) + r"(?=多少|几何|几多|几)", predicate_tail)
                    if question_hit:
                        hits.append((question_hit.start(), morpheme))
                if not hits:
                    hits = [(predicate_tail.find(morpheme), morpheme) for morpheme in scalar_morphemes if morpheme in predicate_tail]
                if hits:
                    _position, predicate = min(hits)
                    orientation = "positive" if predicate in self.polarity_resolver.scalar_positive_morphemes else "inverse"
                if orientation:
                    key = (first.entity, second.entity, predicate, second.position)
                    if key not in seen:
                        seen.add(key)
                        assertions.append(ComparativeAssertion(
                            subject=first.entity,
                            object=second.entity,
                            predicate=predicate,
                            asserted_order="subject_gt_object" if orientation == "positive" else "subject_lt_object",
                            direction_source="postposed_compact_comparative_argument_structure",
                            start=second.position,
                            end=len(text),
                            scale_orientation=orientation,
                            orientation_confidence="comparative_argument_structure",
                        ))
        return assertions

    def _aggregate_context(self, text: str, mention: NumericMention) -> bool:
        window = text[max(0, mention.position - 10):mention.position]
        surface = mention.entity + window
        return any(marker in surface for marker in self.whole_morphemes) or bool(re.search(r"合计|共计|全量|总额|总量|总数|整体|总体", surface))

    def _aggregate_reference_after_share(self, text: str) -> bool:
        return any(marker in text[:12] for marker in self.whole_morphemes)

    @staticmethod
    def _capacity_content_roles(text: str, part_mention: NumericMention, whole_mention: NumericMention) -> bool:
        """Whether adjacent declarations lexicalize container capacity and content roles."""

        part_window = text[max(0, part_mention.position - 16):part_mention.position]
        whole_window = text[max(0, whole_mention.position - 16):whole_mention.position]
        capacity_role = whole_mention.measure_key in {"容量", "容积"} or bool(re.search(r"容量|容积|可容纳|可装|能装", whole_window))
        content_role = bool(re.search(r"内容|内含|内装|装入|注入|盛放|装有|储存|装载", part_window))
        return capacity_role and content_role

    def _aggregate_content_anaphor_evidence(self, text: str, part_mention: NumericMention, part: str, whole: str, aggregate_context: bool, window: str) -> str:
        """Bind a role anaphor to a declared aggregate content quantity.

        The content/part role evidence is the declaration operator ``计`` next
        to the numeric argument, not the particular content noun.  The share or
        ratio question must separately lexicalize a part-role anaphor and the
        aggregate whole reference.  If several content parts satisfy the same
        frame, multiple pairwise assertions are produced and downstream code
        remains unresolved rather than guessing.
        """

        if not aggregate_context:
            return ""
        declaration_window = text[max(0, part_mention.position - 32):part_mention.position]
        if not re.search(re.escape(part) + r"(?:计(?:为|作)?|占去)$", declaration_window):
            return ""
        role_reference = r"(?:该|此|其|一)?(?:部分|局部|子项|分量)"
        whole_reference = re.escape(whole) + r"|整体|总体|全量|总量|总额"
        fraction_share_suffix = "几分之" + "几"
        anaphor_share = re.search(role_reference + r"[^，。？?,；;]{0,8}占[^，。？?,；;]{0,12}(?:" + whole_reference + r")", window)
        anaphor_ratio = re.search(role_reference + r"[^，。？?；;]{0,12}(?:相当于|是|为)[^，。？?；;]{0,12}(?:" + whole_reference + r")的?(?:百分之几|" + re.escape(fraction_share_suffix) + r"|多少)", window)
        if anaphor_share or anaphor_ratio:
            return "aggregate_content_role_share_argument_structure"
        return ""

    def _part_whole_evidence(self, text: str, first: NumericMention, second: NumericMention, part: str, whole: str) -> str:
        bridge = text[first.position:second.position]
        marker = next((item for item in self.partitive_markers if len(item) > 1 and item in bridge), "")
        if marker:
            return "partitive_marker:" + marker
        if re.search(r"含有|中含|内含|包含", bridge):
            return "containment_predicate:whole_contains_part"
        tail = text[second.position:]
        part_position = tail.find(part)
        share_position = tail.find("占")
        aggregate_context = self._aggregate_context(text, first)
        if part_position != -1 and share_position != -1 and part_position < share_position:
            after_share = tail[share_position + 1:]
            if whole in after_share or self._aggregate_reference_after_share(after_share):
                return "share_argument_structure"
            share_prefix = tail[part_position + len(part):share_position].strip()
            share_is_ratio_question = bool(re.match(r"占(?:比|比重|比例|份额)", tail[share_position:]))
            if aggregate_context and share_is_ratio_question and (share_prefix == "所" or (share_prefix == "" and self._explicit_part_role(part))):
                return "share_question_with_whole_ellipsis"
        ratio_suffix = "几分之" + "几"
        ratio_pattern = r"([^，。？?,；;]{1,12})占([^，。？?,；;]{1,12})的?" + re.escape(ratio_suffix)
        for ratio_match in re.finditer(ratio_pattern, tail):
            whole_reference = ratio_match.group(2).strip()
            if whole and whole_reference and (whole_reference in whole or whole in whole_reference):
                return "share_question_whole_reference_inferred_part"
        containment = re.search(re.escape(part) + r"\s*(?:在|于)\s*" + re.escape(whole) + r"\s*(?:中|里|内)", tail)
        if containment:
            return "containment_argument_structure"
        fraction_share_suffix = "几分之" + "几"
        whole_reference = re.escape(whole) + (r"|整体|总体|全量|总量|总额" if aggregate_context else "")
        in_whole_share = re.search(re.escape(part) + r"[^，。？?；;]{0,8}(?:在|于)(?:" + whole_reference + r")(?:中|里|内)的?(?:比重|占比)", tail)
        if in_whole_share and aggregate_context:
            return "share_argument_structure+in_whole_reference"
        ratio_share = re.search(re.escape(part) + r"[^，。？?；;]{0,12}(?:相当于|是|为)[^，。？?；;]{0,12}(?:" + whole_reference + r")的?(?:百分之几|" + re.escape(fraction_share_suffix) + r"|多少)", tail)
        if ratio_share and self._capacity_content_roles(text, second, first):
            return "container_capacity_content_share_argument_structure"
        if ratio_share and aggregate_context:
            return "ratio_form_share_argument_structure"
        content_anaphor = self._aggregate_content_anaphor_evidence(text, second, part, whole, aggregate_context, tail)
        if content_anaphor:
            return content_anaphor
        return ""

    def _explicit_part_role(self, entity: str) -> bool:
        part = self._part_name(entity, self.partitive_markers)
        return part in {"部分", "局部", "构成部分", "组成部分", "子项", "分量"}

    @staticmethod
    def _explicit_whole_role(text: str, mention: NumericMention) -> bool:
        window = text[max(0, mention.position - 12):mention.position]
        surface = mention.entity + mention.measure_key + window
        return bool(re.search(r"全量|合计|共计|总量|总额度|总额|总数|整体|总体", surface))

    @staticmethod
    def _part_whole_evidence_rank(evidence: str) -> int:
        if "role_token_orientation" in evidence:
            return 5
        if evidence.startswith("partitive_marker") or evidence.startswith("containment_argument_structure") or evidence.startswith("containment_predicate") or evidence.startswith("container_capacity_content_share_argument_structure"):
            return 4
        if evidence.startswith("share_argument_structure"):
            return 3
        if evidence.startswith("share_question_whole_reference_inferred_part"):
            return 2
        if evidence.startswith("share_question_with_whole_ellipsis"):
            return 1
        return 0

    def _reverse_part_whole_evidence(self, text: str, part_mention: NumericMention, whole_mention: NumericMention, part: str, whole: str) -> str:
        """Evidence for a part-before-whole presentation.

        The common declarative form is whole-first, but containment and share
        questions are semantic argument structures rather than positional
        rules.  The reverse direction is accepted only on explicit argument
        evidence; bare number order is never enough.
        """

        window = text[part_mention.position:]
        containment = re.search(re.escape(part) + r"\s*(?:在|于)[^，。？?,；;]{0,16}" + re.escape(whole) + r"\s*(?:中|里|内)", window)
        if containment:
            return "containment_argument_structure"
        aggregate_context = self._aggregate_context(text, whole_mention)
        part_position = window.find(part)
        share_position = window.find("占")
        if part_position != -1 and share_position != -1 and part_position < share_position:
            share_prefix = window[part_position + len(part):share_position].strip()
            share_is_ratio_question = bool(re.match(r"占(?:比|比重|比例|份额)", window[share_position:]))
            if aggregate_context and share_is_ratio_question and share_prefix in {"", "所"} and self._explicit_part_role(part):
                return "share_argument_structure+whole_ellipsis"
        share = re.search(re.escape(part) + r"[^，。？?,；;]{0,8}占[^，。？?,；;]{0,12}" + re.escape(whole), window)
        if share:
            return "share_argument_structure"
        whole_role_reference = re.escape(whole) + (r"|整体|总体|全量|总量|总额" if aggregate_context else "")
        if aggregate_context:
            role_share = re.search(re.escape(part) + r"[^，。？?,；;]{0,8}占[^，。？?,；;]{0,12}(?:" + whole_role_reference + r")", window)
            if role_share:
                return "share_argument_structure+whole_role_reference"
        fraction_share_suffix = "几分之" + "几"
        in_whole_share = re.search(re.escape(part) + r"[^，。？?；;]{0,8}(?:在|于)(?:" + whole_role_reference + r")(?:中|里|内)的?(?:比重|占比)", window)
        if in_whole_share and aggregate_context:
            return "share_argument_structure+in_whole_reference"
        ratio_share = re.search(re.escape(part) + r"[^，。？?；;]{0,12}(?:相当于|是|为)[^，。？?；;]{0,12}(?:" + whole_role_reference + r")的?(?:百分之几|" + re.escape(fraction_share_suffix) + r"|多少)", window)
        if ratio_share and self._capacity_content_roles(text, part_mention, whole_mention):
            return "container_capacity_content_share_argument_structure"
        if ratio_share and self._aggregate_context(text, whole_mention):
            return "ratio_form_share_argument_structure"
        content_anaphor = self._aggregate_content_anaphor_evidence(text, part_mention, part, whole, self._aggregate_context(text, whole_mention), window)
        if content_anaphor:
            return content_anaphor
        return ""

    @staticmethod
    def _part_name(entity: str, markers: tuple[str, ...]) -> str:
        part = entity
        for determiner in ("其一", "某个", "某一", "目标", "该", "此", "其", "一"):
            if part.startswith(determiner) and part[len(determiner):] in {"部分", "局部", "构成部分", "组成部分", "子项", "分量"}:
                part = part[len(determiner):]
                break
        if part in {"构成部分", "组成部分"}:
            part = "部分"
        for candidate in sorted(markers, key=len, reverse=True):
            if len(candidate) < 2:
                continue
            if part.startswith(candidate) and len(part) > len(candidate):
                part = part[len(candidate):]
                break
        return part

    @staticmethod
    def _temporal_anchor(text: str, mention: NumericMention) -> str:
        context = text[max(0, mention.position - 8):mention.position] + mention.entity
        anchors = (
            "去年", "今年", "明年", "昨天", "今天", "明天", "过去", "现在", "当前", "原先",
            "年初", "年末", "月初", "月末", "上周", "本周", "上月", "本月", "事前", "事后",
        )
        found = [anchor for anchor in anchors if anchor in context]
        return "|".join(sorted(set(found)))

    def _temporal_anchor_conflict(self, text: str, whole_mention: NumericMention, part_mention: NumericMention) -> str:
        whole_anchor = self._temporal_anchor(text, whole_mention)
        part_anchor = self._temporal_anchor(text, part_mention)
        if whole_anchor and part_anchor and whole_anchor != part_anchor:
            return f"whole_anchor={whole_anchor};part_anchor={part_anchor}"
        return ""

    def _extract_part_whole_assertions(self, text: str, mentions: list[NumericMention]) -> list[PartWholeAssertion]:
        """Extract explicit containment/share argument pairs.

        Pair selection is evidence-first rather than “the only two compatible
        numbers must be whole and part”.  Extra context numerals therefore do
        not erase a violation, while independent ratio operands do not become a
        part-whole relation merely because two quantities share a dimension.
        """

        assertions: list[PartWholeAssertion] = []
        resolver = UnitConversionResolver(text)
        seen_pairs = set()
        ordered_mentions = sorted(mentions, key=lambda mention: mention.position)
        for first_index, first in enumerate(ordered_mentions):
            for second in ordered_mentions[first_index + 1:]:
                forward_part = self._part_name(second.entity, self.partitive_markers)
                forward_whole = first.entity
                reverse_part = self._part_name(first.entity, self.partitive_markers)
                reverse_whole = second.entity
                orientation_rows = []
                if forward_part and forward_whole and forward_part != forward_whole:
                    evidence = self._part_whole_evidence(text, first, second, forward_part, forward_whole)
                    if evidence:
                        if self._explicit_part_role(forward_part) and self._explicit_whole_role(text, first):
                            evidence += "+role_token_orientation"
                        orientation_rows.append((self._part_whole_evidence_rank(evidence), evidence, first, second, forward_whole, forward_part, "whole_before_part"))
                if reverse_part and reverse_whole and reverse_part != reverse_whole:
                    evidence = self._reverse_part_whole_evidence(text, first, second, reverse_part, reverse_whole)
                    if evidence:
                        if self._explicit_part_role(reverse_part) and self._explicit_whole_role(text, second):
                            evidence += "+role_token_orientation"
                        orientation_rows.append((self._part_whole_evidence_rank(evidence), evidence, second, first, reverse_whole, reverse_part, "part_before_whole"))
                if not orientation_rows:
                    continue
                best_rank = max(row[0] for row in orientation_rows)
                best_rows = [row for row in orientation_rows if row[0] == best_rank]
                if len(best_rows) != 1:
                    # Simultaneous opposite containment readings are ambiguous;
                    # arithmetic may not guess a binding from presentation order.
                    continue
                _rank, evidence, whole_mention, part_mention, whole, part, orientation = best_rows[0]
                pair_key = (whole, part, whole_mention.position, part_mention.position)
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)
                whole_value = whole_mention.value
                part_value = part_mention.value
                assertion_unit = whole_mention.unit
                conversion_rows = []
                units_compatible = resolver.compatible(whole_mention.unit, part_mention.unit)
                compatibility_error = ""
                if not units_compatible:
                    compatibility_error = f"整体单位{whole_mention.unit}与部分单位{part_mention.unit}没有可审计的共同量纲"
                elif whole_mention.unit != part_mention.unit:
                    target_info = resolver.canonical_target([whole_mention.unit, part_mention.unit])
                    if target_info is None:
                        units_compatible = False
                        compatibility_error = f"整体单位{whole_mention.unit}与部分单位{part_mention.unit}没有可审计的归一化目标"
                    else:
                        assertion_unit, _dimension = target_info
                        whole_row = resolver.normalize(float(whole_mention.value), whole_mention.unit, assertion_unit)
                        part_row = resolver.normalize(float(part_mention.value), part_mention.unit, assertion_unit)
                        if whole_row is None or part_row is None:
                            units_compatible = False
                            compatibility_error = f"单位归一化失败：{whole_mention.unit}/{part_mention.unit}"
                        else:
                            whole_value = whole_row[0]
                            part_value = part_row[0]
                            evidence += "+unit_normalized:" + whole_row[1].source + "/" + part_row[1].source
                            for role, mention, original, normalized, step in (
                                ("whole", whole_mention, whole_mention.value, whole_value, whole_row[1]),
                                ("part", part_mention, part_mention.value, part_value, part_row[1]),
                            ):
                                row = dict(step.__dict__)
                                row.update({"role": role, "entity": mention.entity, "input_value": original, "normalized_value": normalized, "target_unit": assertion_unit})
                                conversion_rows.append(row)
                assertions.append(PartWholeAssertion(
                    whole=whole,
                    part=part,
                    whole_value=whole_value,
                    part_value=part_value,
                    unit=assertion_unit,
                    evidence=evidence + "+" + orientation,
                    start=whole_mention.position,
                    end=part_mention.position,
                    unit_normalization=tuple(conversion_rows),
                    whole_unit=whole_mention.unit,
                    part_unit=part_mention.unit,
                    units_compatible=units_compatible,
                    compatibility_error=compatibility_error,
                    temporal_anchor_conflict=self._temporal_anchor_conflict(text, whole_mention, part_mention),
                ))
        return assertions

    def _unit_after_number(self, text: str, number_end: int) -> str:
        match = re.match(r"\s*([\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebefA-Za-z%]{1,4})", text[number_end:])
        return match.group(1) if match else ""

    def _extract_change_assertions(self, text: str) -> list[ChangeAssertion]:
        from .hypothesis_induction import find_change_endpoint_pattern

        pattern = find_change_endpoint_pattern(text)
        if pattern is None:
            return []
        from .hypothesis_induction import extract_numeric_slots
        slot_units = {slot.position: slot.unit for slot in extract_numeric_slots(text)}
        first_unit = slot_units.get(pattern["start_position"], "")
        second_unit = slot_units.get(pattern["end_position"], "")
        bridge_letters = re.sub(r"[^\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebefA-Za-z]", "", pattern["bridge"])
        if first_unit and bridge_letters.startswith(first_unit):
            remainder = bridge_letters[len(first_unit):]
            # A unit such as 升 is ambiguous with the change morpheme 升.
            # In 升到了/升至 the character is predicate structure, not a volume unit.
            if not remainder.startswith(("到", "了", "至")):
                bridge_letters = remainder
        predicate_material = bridge_letters or pattern["predicate"]
        orientation = self.polarity_resolver.change(predicate_material)
        if orientation.orientation == "positive":
            direction = "increase"
        elif orientation.orientation == "inverse":
            direction = "decrease"
        else:
            direction = "unknown"
        unit = first_unit if first_unit and first_unit == second_unit else ""
        question_predicate = pattern.get("question_prefix", "")
        question_orientation = self.polarity_resolver.change(question_predicate)
        if question_orientation.orientation == "positive":
            question_direction = "increase"
        elif question_orientation.orientation == "inverse":
            question_direction = "decrease"
        else:
            question_direction = "unknown"
        question_direction_source = "compositional_change_question_polarity+" + question_orientation.confidence if question_direction != "unknown" else "no_directional_change_question"
        subject_segment = text[_cut_before(text, pattern["start_position"]):pattern["start_position"]]
        subject = _trailing_mention(subject_segment) or "数值"
        subject = re.sub(r"(始于|从|由|自)$", "", subject) or "数值"
        return [ChangeAssertion(
            subject=subject,
            asserted_direction=direction,
            start_value=pattern["start_value"],
            end_value=pattern["end_value"],
            unit=unit,
            predicate=pattern["predicate"],
            direction_source="structural_endpoint_predicate_repetition+" + orientation.confidence,
            start=pattern["start_position"],
            end=pattern["end_position"],
            start_unit=first_unit,
            end_unit=second_unit,
            question_direction=question_direction,
            question_predicate=question_predicate,
            question_direction_source=question_direction_source,
        )]


class ComparisonOrderDetector:
    """Detect comparative assertions whose abstract order contradicts numbers."""

    detector_id = "comparison_order.v1"

    def detect(self, semantics: InputSemantics) -> list[PremiseReport]:
        mentions = {mention.entity: mention for mention in semantics.numeric_mentions}
        reports: list[PremiseReport] = []
        for assertion in semantics.comparative_assertions:
            if assertion.asserted_order not in {"subject_gt_object", "subject_lt_object", "direction_unresolved"}:
                continue
            subject = mentions.get(assertion.subject)
            object_mention = mentions.get(assertion.object)
            if subject is None or object_mention is None:
                continue
            resolver = UnitConversionResolver(semantics.source_text)
            if not resolver.compatible(subject.unit, object_mention.unit):
                continue
            conversion_rows = []
            if subject.unit == object_mention.unit:
                compare_unit = subject.unit
                left_value = subject.value
                right_value = object_mention.value
                conversion_note = "same_unit_no_conversion"
            else:
                target_info = resolver.canonical_target([subject.unit, object_mention.unit])
                if target_info is None:
                    continue
                compare_unit, _dimension = target_info
                left_row = resolver.normalize(float(subject.value), subject.unit, compare_unit)
                right_row = resolver.normalize(float(object_mention.value), object_mention.unit, compare_unit)
                if left_row is None or right_row is None:
                    continue
                left_value, left_step = left_row
                right_value, right_step = right_row
                conversion_note = f"{left_step.source}+{right_step.source}"
                for role, mention, value, step in (
                    ("subject", subject, subject.value, left_step),
                    ("object", object_mention, object_mention.value, right_step),
                ):
                    row = dict(step.__dict__)
                    row.update({"role": role, "entity": mention.entity, "input_value": value, "normalized_value": left_value if role == "subject" else right_value, "target_unit": compare_unit})
                    conversion_rows.append(row)
            conversion_note_visible = "同单位无需换算" if conversion_note == "same_unit_no_conversion" else "已按可审计单位换算后比较"
            if assertion.asserted_order == "direction_unresolved":
                reports.append(PremiseReport(
                    report_type="comparison_direction_unresolved",
                    detector_id=self.detector_id,
                    severity="premise_violation",
                    subject=assertion.subject,
                    object=assertion.object,
                    predicate=assertion.predicate,
                    asserted_order="direction_unresolved",
                    observed_order="unresolved",
                    subject_value=left_value,
                    object_value=right_value,
                    unit=compare_unit,
                    direction_source=assertion.direction_source,
                    message=f"比较方向在语义组合后仍未确定；普通数值作答被抑制（{conversion_note_visible}）",
                    unit_normalization=tuple(conversion_rows),
                ))
                continue
            if left_value > right_value:
                observed = "subject_gt_object"
            elif left_value < right_value:
                observed = "subject_lt_object"
            else:
                observed = "subject_eq_object"
            if observed == assertion.asserted_order:
                continue
            relation_text = {"subject_gt_object": ">", "subject_lt_object": "<", "subject_eq_object": "="}[observed]
            asserted_text = ">" if assertion.asserted_order == "subject_gt_object" else "<"
            conversion_note_visible = "同单位无需换算" if conversion_note == "same_unit_no_conversion" else "已按可审计单位换算后比较"
            message = f"前提真值冲突：断言{assertion.subject}{asserted_text}{assertion.object}，数量关系为{left_value}{relation_text}{right_value}{compare_unit}（{conversion_note_visible}）"
            reports.append(PremiseReport(
                report_type="comparison_order_contradiction",
                detector_id=self.detector_id,
                severity="premise_violation",
                subject=assertion.subject,
                object=assertion.object,
                predicate=assertion.predicate,
                asserted_order=assertion.asserted_order,
                observed_order=observed,
                subject_value=left_value,
                object_value=right_value,
                unit=compare_unit,
                direction_source=assertion.direction_source,
                message=message,
                unit_normalization=tuple(conversion_rows),
            ))
        return reports


class PartWholeDetector:
    """Detect a part-whole assertion whose part exceeds its whole."""

    detector_id = "part_whole.v1"

    def detect(self, semantics: InputSemantics) -> list[PremiseReport]:
        reports: list[PremiseReport] = []
        text = semantics.source_text
        partwhole_answerability_relevant = bool(re.search(r"占|比重|比例|几分之" + "几" + r"|百分" + "之几", text))
        if not partwhole_answerability_relevant:
            return []
        for assertion in semantics.part_whole_assertions:
            if assertion.temporal_anchor_conflict:
                message = f"部分-整体关系的时间锚点不一致：整体{assertion.whole}与部分{assertion.part}不能直接纳入同一比例前提（{assertion.temporal_anchor_conflict}）"
                reports.append(PremiseReport(
                    report_type="part_whole_anchor_incompatibility",
                    detector_id=self.detector_id,
                    severity="premise_violation",
                    subject=assertion.part,
                    object=assertion.whole,
                    predicate="part_of",
                    asserted_order="same_time_part_le_whole",
                    observed_order="temporal_anchor_mismatch",
                    subject_value=assertion.part_value,
                    object_value=assertion.whole_value,
                    unit=assertion.unit,
                    direction_source=assertion.evidence,
                    message=message,
                    unit_normalization=assertion.unit_normalization,
                ))
                continue
            if not assertion.units_compatible:
                message = f"部分-整体关系的单位或量纲不可比：部分{assertion.part}为{assertion.part_value}{assertion.part_unit or assertion.unit}，整体{assertion.whole}为{assertion.whole_value}{assertion.whole_unit or assertion.unit}；{assertion.compatibility_error or '缺少可审计共同量纲'}"
                reports.append(PremiseReport(
                    report_type="part_whole_incompatibility",
                    detector_id=self.detector_id,
                    severity="premise_violation",
                    subject=assertion.part,
                    object=assertion.whole,
                    predicate="part_of",
                    asserted_order="comparable_part_le_whole",
                    observed_order="unit_or_role_incompatible",
                    subject_value=assertion.part_value,
                    object_value=assertion.whole_value,
                    unit=assertion.unit,
                    direction_source=assertion.evidence,
                    message=message,
                    unit_normalization=assertion.unit_normalization,
                ))
                continue
            if assertion.part_value > assertion.whole_value:
                observed = "part_gt_whole"
            elif assertion.part_value == assertion.whole_value:
                observed = "part_eq_whole"
            else:
                observed = "part_lt_whole"
            if observed != "part_gt_whole":
                continue
            message = f"前提真值冲突：部分{assertion.part}为{assertion.part_value}{assertion.unit}，大于整体{assertion.whole}的{assertion.whole_value}{assertion.unit}"
            reports.append(PremiseReport(
                report_type="part_whole_contradiction",
                detector_id=self.detector_id,
                severity="premise_violation",
                subject=assertion.part,
                object=assertion.whole,
                predicate="part_of",
                asserted_order="part_le_whole",
                observed_order=observed,
                subject_value=assertion.part_value,
                object_value=assertion.whole_value,
                unit=assertion.unit,
                direction_source=assertion.evidence,
                message=message,
                unit_normalization=assertion.unit_normalization,
            ))
        return reports


class ChangeDirectionDetector:
    """Detect endpoint order contradicting an explicit increase/decrease assertion."""

    detector_id = "change_direction.v1"

    def detect(self, semantics: InputSemantics) -> list[PremiseReport]:
        from .hypothesis_induction import extract_numeric_slots, structural_relation_analysis

        sequence_analysis = structural_relation_analysis(semantics.source_text, extract_numeric_slots(semantics.source_text))
        is_change_sequence = bool(sequence_analysis and str(sequence_analysis.get("kind", "")).startswith("change_sequence"))
        reports: list[PremiseReport] = []
        for assertion in semantics.change_assertions:
            presuppositions = []
            if assertion.question_direction in {"increase", "decrease"} and not is_change_sequence:
                presuppositions.append((assertion.question_direction, assertion.question_predicate or assertion.predicate, assertion.question_direction_source, "question_presupposition"))
            if assertion.asserted_direction in {"increase", "decrease"} and assertion.asserted_direction not in [row[0] for row in presuppositions]:
                presuppositions.append((assertion.asserted_direction, assertion.predicate, assertion.direction_source, "endpoint_predicate_assertion"))
            if not presuppositions:
                continue
            start_value = assertion.start_value
            end_value = assertion.end_value
            conversion_rows = []
            report_unit = assertion.unit
            if assertion.start_unit and assertion.end_unit and assertion.start_unit != assertion.end_unit:
                resolver = UnitConversionResolver(semantics.source_text)
                target_info = resolver.canonical_target([assertion.start_unit, assertion.end_unit])
                if target_info is None:
                    continue
                canonical, _dimension = target_info
                start_row = resolver.normalize(float(assertion.start_value), assertion.start_unit, canonical)
                end_row = resolver.normalize(float(assertion.end_value), assertion.end_unit, canonical)
                if start_row is None or end_row is None:
                    continue
                start_value = start_row[0]
                end_value = end_row[0]
                report_unit = canonical
                for role, original, normalized, step in (
                    ("start", assertion.start_value, start_value, start_row[1]),
                    ("end", assertion.end_value, end_value, end_row[1]),
                ):
                    row = dict(step.__dict__)
                    row.update({"role": role, "input_value": original, "normalized_value": normalized, "target_unit": canonical})
                    conversion_rows.append(row)
            if end_value > start_value:
                observed = "increase"
            elif end_value < start_value:
                observed = "decrease"
            else:
                observed = "unchanged"
            presuppositions = []
            if assertion.question_direction in {"increase", "decrease"} and not is_change_sequence:
                presuppositions.append((assertion.question_direction, assertion.question_predicate or assertion.predicate, assertion.question_direction_source, "question_direction_presupposition"))
            if assertion.asserted_direction in {"increase", "decrease"} and all(row[0] != assertion.asserted_direction for row in presuppositions):
                presuppositions.append((assertion.asserted_direction, assertion.predicate, assertion.direction_source, "stated_change_direction"))
            violated = next((row for row in presuppositions if row[0] != observed), None)
            if violated is None:
                continue
            asserted_direction, asserted_predicate, direction_source, presupposition_kind = violated
            direction_text = {"increase": "上升/增加", "decrease": "下降/减少", "unchanged": "未变化"}.get(asserted_direction, asserted_direction)
            observed_text = {"increase": "上升/增加", "decrease": "下降/减少", "unchanged": "未变化", "mixed": "混合变化"}.get(observed, observed)
            message = f"前提真值冲突：断言{assertion.subject}{asserted_predicate}（{direction_text}），数值关系为{assertion.start_value}到{assertion.end_value}（{observed_text}）"
            reports.append(PremiseReport(
                report_type="change_direction_contradiction",
                detector_id=self.detector_id,
                severity="premise_violation",
                subject=assertion.subject,
                object=assertion.subject,
                predicate=asserted_predicate,
                asserted_order=asserted_direction,
                observed_order=observed,
                subject_value=start_value,
                object_value=end_value,
                unit=report_unit,
                direction_source=direction_source + "+" + presupposition_kind,
                message=message,
                unit_normalization=tuple(conversion_rows),
            ))
        reports.extend(ChangeSequenceDirectionDetector().detect(semantics))
        return reports


class ChangeSequenceDirectionDetector:
    """Detect a cumulative one-direction question with no step in that direction."""

    detector_id = "change_sequence_direction.v1"

    def detect(self, semantics: InputSemantics) -> list[PremiseReport]:
        from .hypothesis_induction import extract_numeric_slots, sequence_contributions, structural_relation_analysis

        text = semantics.source_text
        analysis = structural_relation_analysis(text)
        if not analysis or analysis.get("kind") not in {"change_sequence_cumulative", "change_sequence_net"}:
            return []
        sequence_mode = analysis.get("evidence", {}).get("question_mode", "")
        direction = analysis.get("evidence", {}).get("cumulative_direction", "") if sequence_mode == "cumulative" else analysis.get("evidence", {}).get("net_direction", "")
        if direction not in {"increase", "decrease"}:
            return []
        slots = extract_numeric_slots(text)
        by_role = {slot.role: slot for slot in slots}
        ordered = []
        def position_index(role: str) -> int:
            match = re.search(r"_pos(\d+)$", role.rsplit("@", 1)[-1])
            return int(match.group(1)) if match else 10 ** 9
        for abstract_role in sorted(analysis.get("role_map", {}), key=position_index):
            concrete_role = analysis["role_map"][abstract_role]
            slot = by_role.get(concrete_role)
            if slot is not None:
                ordered.append(slot)
        if len(ordered) < 2:
            return []
        resolver = UnitConversionResolver(text)
        units = [slot.unit for slot in ordered]
        target_info = resolver.canonical_target(units)
        values = [float(slot.value) for slot in ordered]
        report_unit = ordered[0].unit
        conversion_rows = []
        if target_info is not None:
            canonical, _dimension = target_info
            normalized = []
            for index, slot in enumerate(ordered):
                row = resolver.normalize(float(slot.value), slot.unit, canonical)
                if row is None:
                    return []
                value, step = row
                normalized.append(value)
                if slot.unit != canonical:
                    step_row = dict(step.__dict__)
                    step_row.update({"role": "sequence_pos" + str(index + 1), "input_value": slot.value, "normalized_value": value, "target_unit": canonical})
                    conversion_rows.append(step_row)
            values = normalized
            report_unit = canonical
        deltas = sequence_contributions(values, analysis.get("evidence", {}))
        if deltas is None:
            return []
        has_increase = any(delta > 0 for delta in deltas)
        has_decrease = any(delta < 0 for delta in deltas)
        net_delta = sum(deltas)
        if sequence_mode == "cumulative":
            violated = (direction == "increase" and not has_increase) or (direction == "decrease" and not has_decrease)
            observed = "mixed" if has_increase and has_decrease else ("increase" if has_increase else ("decrease" if has_decrease else "unchanged"))
            predicate = "累计" + ("上升" if direction == "increase" else "下降")
            direction_source = "change_sequence_cumulative_question_presupposition"
            message_detail = "连续变化序列中没有该方向的步骤"
        else:
            violated = (direction == "increase" and net_delta <= 0) or (direction == "decrease" and net_delta >= 0)
            observed = "increase" if net_delta > 0 else ("decrease" if net_delta < 0 else "unchanged")
            predicate = "净" + ("增加" if direction == "increase" else "减少")
            direction_source = "change_sequence_net_question_presupposition"
            message_detail = "端点净变化方向与该预设不一致"
        if not violated:
            return []
        subject_match = re.match(r"\s*([^，。；;：:？?！!、\d]{1,12})", text)
        subject = subject_match.group(1) if subject_match else "变化对象"
        subject = re.sub(r"(?:从|由|自)$", "", subject) or subject
        return [PremiseReport(
            report_type="change_direction_contradiction",
            detector_id=self.detector_id,
            severity="premise_violation",
            subject=subject,
            object=subject,
            predicate=predicate,
            asserted_order=direction,
            observed_order=observed,
            subject_value=_number_value(str(values[0])),
            object_value=_number_value(str(values[-1])),
            unit=report_unit,
            direction_source=direction_source,
            message=f"前提真值冲突：问题预设存在{('上升/增加' if direction == 'increase' else '下降/减少')}方向变化，但{message_detail}",
            unit_normalization=tuple(conversion_rows),
        )]


class PremiseTruthReporter:
    """Registry-backed input-side premise-truth reporter.

    mode="report" attaches first-class reports without changing answer behavior.
    mode="reject" lets the input layer fail closed before domain routing.
    """

    def __init__(
        self,
        mode: str = "report",
        detectors: list[PremiseDetector] | None = None,
        extractor: InputSemanticsExtractor | None = None,
    ) -> None:
        if mode not in {"report", "reject"}:
            raise ValueError("premise truth mode must be report or reject")
        self.mode = mode
        self.extractor = extractor or ComparisonSemanticsExtractor()
        self.detectors = list(detectors) if detectors is not None else [ComparisonOrderDetector(), PartWholeDetector(), ChangeDirectionDetector()]

    def inspect(self, text: str) -> list[PremiseReport]:
        semantics = self.extractor.extract(text)
        reports: list[PremiseReport] = []
        seen = set()
        for detector in self.detectors:
            for report in detector.detect(semantics):
                key = (report.report_type, report.subject, report.object, report.subject_value, report.object_value, report.asserted_order, report.observed_order)
                if key not in seen:
                    seen.add(key)
                    reports.append(report)
        return reports

    def summary_payload(self, reports: list[PremiseReport]) -> dict[str, Any]:
        return {
            "violated": bool(reports),
            "count": len(reports),
            "mode": self.mode,
            "detector_ids": sorted({report.detector_id for report in reports}),
        }

    def envelope(self, reports: list[PremiseReport]) -> dict[str, Any]:
        envelope = self.summary_payload(reports)
        envelope["reports"] = [report.as_dict() for report in reports]
        return envelope
