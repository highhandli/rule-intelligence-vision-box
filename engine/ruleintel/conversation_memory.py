"""Session-local quantity memory and auditable long-range reference resolution.

The memory is intentionally epistemically narrow: it remembers quantities that
were explicitly stated in the current session, never inferred values.  A later
input may bind those facts only through an auditable reference chain.  When an
entity is restated, the current policy is latest-value-wins; superseded values
remain visible rather than being erased.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from .core import Evidence, Response, ResponseStatus
from .premise_truth import ComparisonSemanticsExtractor
from .semantic_orientation import CompositionalPolarityResolver
from .units import UnitConversionResolver


@dataclass
class QuantityMemoryFact:
    fact_id: str
    entity: str
    entity_key: str
    match_key: str
    value: int | float
    unit: str
    dimension: str
    turn: int
    source_text: str
    active: bool = True
    superseded: list[dict[str, Any]] = field(default_factory=list)
    measure_key: str = ""

    def assertion_text(self) -> str:
        value = int(self.value) if isinstance(self.value, float) and self.value.is_integer() else self.value
        return f"{self.entity}{value}{self.unit}"

    def audit(self, resolution_mode: str) -> dict[str, Any]:
        return {
            "fact_id": self.fact_id,
            "entity": self.entity,
            "entity_key": self.entity_key,
            "match_key": self.match_key,
            "measure_key": self.measure_key,
            "value": self.value,
            "unit": self.unit,
            "source_turn": self.turn,
            "source_text": self.source_text,
            "resolution_mode": resolution_mode,
            "conflict_policy": "latest_value_wins",
            "superseded": [dict(row) for row in self.superseded],
        }


@dataclass
class _QuantityMemoryIndex:
    """Append-only inverted index for session quantity facts.

    Facts themselves remain the source of truth.  The index stores object
    references, so latest-value-wins activation changes are visible without
    rewriting or deleting any historical fact.
    """

    fact_count: int = 0
    source_list_id: int = 0
    entity_rows: dict[str, list[tuple[int, QuantityMemoryFact]]] = field(default_factory=dict)
    variant_rows: dict[str, list[tuple[int, QuantityMemoryFact]]] = field(default_factory=dict)
    category_rows: dict[str, list[tuple[int, QuantityMemoryFact]]] = field(default_factory=dict)
    max_variant_length: int = 0
    explicit_lookup_key_probes: int = 0
    explicit_candidate_row_visits: int = 0
    collective_lookup_key_probes: int = 0
    collective_candidate_row_visits: int = 0
    entity_row_visits: int = 0

    def add(self, fact: QuantityMemoryFact, position: int, variants: tuple[str, ...]) -> None:
        self.entity_rows.setdefault(fact.entity_key, []).append((position, fact))
        for variant in variants:
            self.variant_rows.setdefault(variant, []).append((position, fact))
            self.max_variant_length = max(self.max_variant_length, len(variant))
        category_substrings = set()
        key = fact.match_key
        for width in range(1, min(6, len(key)) + 1):
            for start in range(0, len(key) - width + 1):
                category_substrings.add(key[start:start + width])
        for substring in category_substrings:
            self.category_rows.setdefault(substring, []).append((position, fact))
        self.fact_count += 1

    def audit(self) -> dict[str, int]:
        return {
            "indexed_fact_count": self.fact_count,
            "entity_key_count": len(self.entity_rows),
            "explicit_variant_key_count": len(self.variant_rows),
            "category_substring_key_count": len(self.category_rows),
            "max_variant_length": self.max_variant_length,
            "explicit_lookup_key_probes": self.explicit_lookup_key_probes,
            "explicit_candidate_row_visits": self.explicit_candidate_row_visits,
            "collective_lookup_key_probes": self.collective_lookup_key_probes,
            "collective_candidate_row_visits": self.collective_candidate_row_visits,
            "entity_row_visits": self.entity_row_visits,
        }


class ConversationQuantityMemory:
    """Extract, update, and resolve session quantity facts."""

    _cleanup = re.compile(r"[\s，。；;：:？?！!、]")

    def __init__(self) -> None:
        self.extractor = ComparisonSemanticsExtractor()
        self.polarity = CompositionalPolarityResolver()

    def _index(self, state: Any) -> _QuantityMemoryIndex:
        facts = state.quantity_facts
        index = getattr(state, "_quantity_memory_index", None)
        if index is None or index.source_list_id != id(facts) or index.fact_count > len(facts):
            index = _QuantityMemoryIndex(source_list_id=id(facts))
            setattr(state, "_quantity_memory_index", index)
        while index.fact_count < len(facts):
            position = index.fact_count
            fact = facts[position]
            index.add(fact, position, self.variants(fact))
        return index

    def index_audit(self, state: Any) -> dict[str, int]:
        return self._index(state).audit()

    @staticmethod
    def _ordered_unique_rows(rows: list[tuple[int, QuantityMemoryFact]], state: Any, *, prior_only: bool, active_only: bool = True) -> list[tuple[int, QuantityMemoryFact]]:
        selected: dict[str, tuple[int, QuantityMemoryFact]] = {}
        for position, fact in rows:
            if active_only and not fact.active:
                continue
            if prior_only and fact.turn == state.turn:
                continue
            selected.setdefault(fact.fact_id, (position, fact))
        return sorted(selected.values(), key=lambda row: row[0])

    @classmethod
    def clean_entity(cls, entity: str) -> str:
        return cls._cleanup.sub("", entity.strip())

    def match_key(self, entity: str) -> str:
        """Return a match-oriented key without making it the identity key.

        The identity key remains the extracted entity mention.  The match key
        only strips productive scalar morphology at the right edge so that a
        later bare noun reference can meet a prior measured mention.  Unknown
        measure nouns are not enrolled anywhere; if they cannot be related by
        this compositional edge relation, resolution remains absent.
        """

        key = self.clean_entity(entity)
        morphemes = sorted(set(self.polarity.scalar_positive_morphemes + self.polarity.scalar_inverse_morphemes), key=len, reverse=True)
        changed = True
        while changed and len(key) > 2:
            changed = False
            for morpheme in morphemes:
                if key.endswith(morpheme) and len(key) - len(morpheme) >= 2:
                    key = key[:-len(morpheme)]
                    changed = True
                    break
        return key

    def variants(self, fact: QuantityMemoryFact) -> tuple[str, ...]:
        variants: list[str] = []
        for candidate in (fact.entity_key, fact.match_key):
            if len(candidate) >= 2 and candidate not in variants:
                variants.append(candidate)
        for key in list(variants):
            for marker in ("里", "中", "内"):
                if marker in key:
                    suffix = key.rsplit(marker, 1)[-1]
                    if len(suffix) >= 2 and suffix not in variants:
                        variants.append(suffix)
        return tuple(sorted(variants, key=len, reverse=True))

    def normalized_entity_key(self, entity: str) -> str:
        key = self.clean_entity(entity)
        key = re.sub(r"^(?:这|那|该)?(?:根|条|段|个|只|辆|台|筐|块|种)", "", key)
        for marker in ("里", "中", "内"):
            if marker in key:
                suffix = key.rsplit(marker, 1)[-1]
                if len(suffix) >= 2:
                    key = suffix
        if "的" in key:
            head = key.split("的", 1)[0]
            if len(head) >= 2:
                key = head
        return self.match_key(key)

    @staticmethod
    def measure_key_near_mention(text: str, entity_key: str, position: int) -> str:
        """Recover measure evidence adjacent to a committed numeric mention.

        Numeric-slot identity extraction may already have consumed the measure
        layer while recovering the possessor.  The declaration itself is still
        the evidence source, so this fallback reads the immediately preceding
        possessive/appositive measure segment without expanding entity identity.
        """

        window = text[max(0, position - 24):position]
        compact = re.sub(r"\s", "", window)
        entity_pattern = re.escape(entity_key)
        measure_chars = r"[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebefA-Za-z]"
        candidates = []
        for pattern in (
            entity_pattern + r"的(" + measure_chars + r"{1,8})(?:经测量为|测量为|测为|量得|取值|等于|记为|计|取|是|为|有)?[，,]?$",
            entity_pattern + r"[，,](" + measure_chars + r"{1,8})(?:经测量为|测量为|测为|量得|取值|等于|记为|计|取|是|为|有)?$",
        ):
            match = re.search(pattern, compact)
            if match:
                candidates.append(match.group(1))
        if not candidates:
            return ""
        measure = candidates[-1]
        return re.sub(r"(?:经测量为|测量为|测为|量得|取值|等于|记为|计|取|是|为|有)$", "", measure)

    def memory_fact_commitment(self, text: str) -> bool:
        """Whether this input commits entity quantities as session facts.

        Operands inside an arithmetic problem are local premises of that
        problem, not later facts about the world.  In particular, a comparison
        or change question may mention the same entity as an earlier explicit
        data record without superseding that record.  The memory therefore
        accepts only non-interrogative, non-operation-bearing quantity
        declarations.  Relative-change narratives are not treated as absolute
        state commitments either; their temporal use requires explicit change
        semantics rather than silent entity overwrites.
        """

        if not re.search(r"\d", text):
            return False
        return not self.operation_or_question_present(text)

    def observe(self, state: Any, text: str) -> list[QuantityMemoryFact]:
        """Remember explicit numeric mentions from the current input.

        Restatement policy: latest value wins.  The older value is not deleted;
        it is copied into the replacement fact's superseded lineage.  Identical
        duplicate mentions in the same turn are not treated as a conflict.
        """

        if not self.memory_fact_commitment(text):
            return []
        mentions = self.extractor.extract(text).numeric_mentions
        memory_index = self._index(state)
        created: list[QuantityMemoryFact] = []
        for index, mention in enumerate(mentions):
            entity_key = self.normalized_entity_key(mention.entity)
            if len(entity_key) < 2:
                continue
            mention_measure_key = mention.measure_key or self.measure_key_near_mention(text, entity_key, mention.position)
            entity_rows = memory_index.entity_rows.get(entity_key, [])
            memory_index.entity_row_visits += len(entity_rows)
            duplicate = next(
                (
                    fact for _position, fact in entity_rows
                    if fact.active and fact.value == mention.value and fact.unit == mention.unit and self.measure_update_compatible(fact.measure_key, mention_measure_key)
                ),
                None,
            )
            if duplicate is not None:
                duplicate_observations = getattr(state, "quantity_duplicate_observations", None)
                if duplicate_observations is not None:
                    duplicate_observations.append({
                        "fact_id": duplicate.fact_id,
                        "entity_key": entity_key,
                        "value": mention.value,
                        "unit": mention.unit,
                        "first_turn": duplicate.turn,
                        "repeated_turn": state.turn,
                        "policy": "exact_restatement_is_identity_not_a_new_temporal_observation",
                    })
                continue
            resolver = UnitConversionResolver(text)
            mention_dimension = resolver.dimension(mention.unit)
            memory_index.entity_row_visits += len(entity_rows)
            prior = next(
                (
                    fact for _position, fact in reversed(entity_rows)
                    if fact.active and resolver.compatible(fact.unit, mention.unit) and self.measure_update_compatible(fact.measure_key, mention_measure_key)
                ),
                None,
            )
            superseded: list[dict[str, Any]] = []
            if prior is not None:
                prior.active = False
                prior_row = {
                    "fact_id": prior.fact_id,
                    "value": prior.value,
                    "unit": prior.unit,
                    "source_turn": prior.turn,
                    "source_text": prior.source_text,
                }
                superseded = [prior_row] + [dict(row) for row in prior.superseded]
                if prior.value != mention.value or prior.unit != mention.unit:
                    state.quantity_conflicts.append({
                        "entity_key": entity_key,
                        "old": prior_row,
                        "new": {"value": mention.value, "unit": mention.unit, "source_turn": state.turn, "source_text": text},
                        "policy": "latest_value_wins",
                    })
            fact = QuantityMemoryFact(
                fact_id=f"qmf-{state.turn}-{index}-{len(state.quantity_facts) + 1}",
                entity=entity_key,
                entity_key=entity_key,
                match_key=self.match_key(entity_key),
                value=mention.value,
                unit=mention.unit,
                dimension=mention_dimension,
                turn=state.turn,
                source_text=text,
                superseded=superseded,
                measure_key=mention_measure_key,
            )
            state.quantity_facts.append(fact)
            memory_index.add(fact, len(state.quantity_facts) - 1, self.variants(fact))
            created.append(fact)
        return created

    @staticmethod
    def active_facts(state: Any, prior_only: bool = False) -> list[QuantityMemoryFact]:
        return [fact for fact in state.quantity_facts if fact.active and (not prior_only or fact.turn != state.turn)]

    def explicit_matches(self, state: Any, text: str, prior_only: bool = False) -> list[tuple[QuantityMemoryFact, str]]:
        index = self._index(state)
        if not text or not index.variant_rows:
            return []
        candidate_rows: dict[str, tuple[int, QuantityMemoryFact]] = {}
        maximum = min(index.max_variant_length, len(text))
        for start in range(len(text)):
            shortest_end = start + 2
            longest_end = min(len(text), start + maximum)
            for end in range(shortest_end, longest_end + 1):
                index.explicit_lookup_key_probes += 1
                rows = index.variant_rows.get(text[start:end])
                if not rows:
                    continue
                index.explicit_candidate_row_visits += len(rows)
                for position, fact in rows:
                    if not fact.active or (prior_only and fact.turn == state.turn):
                        continue
                    candidate_rows.setdefault(fact.fact_id, (position, fact))
        return [
            (fact, "explicit_entity_reference")
            for _position, fact in sorted(candidate_rows.values(), key=lambda row: row[0])
        ]

    @staticmethod
    def _count_value(text: str | None) -> int | None:
        if not text:
            return None
        digits = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
        if text.isdigit():
            return int(text)
        return digits.get(text)

    def collective_reference(self, state: Any, text: str) -> tuple[list[tuple[QuantityMemoryFact, str]], str]:
        """Resolve category references such as a counted plural aggregate.

        The category is not a domain taxonomy.  It is a productive nominal
        suffix match over entities already explicit in the session; ambiguity
        or count mismatch remains unresolved.
        """

        bare_pronoun = re.search(r"它们|这些|那些|双方|(?:这|那)俩|(?:这|那)[两二三四五六七八九十](?:个|条|根|只|台|辆|段|块|筐|种)?|[两二三四五六七八九十](?:者|个|条|根|只|台|辆|段|块|筐|种)", text)
        if bare_pronoun:
            token = bare_pronoun.group(0)
            count_match = re.search(r"[两二三四五六七八九十]", token)
            expected = None if token in {"它们", "这些", "那些"} else (self._count_value(count_match.group(0)) if count_match else 2)
            run_limit = expected or 5
            active = sorted(self.active_facts(state, prior_only=True), key=lambda fact: (fact.turn, fact.fact_id))
            by_entity: dict[str, QuantityMemoryFact] = {}
            for fact in active:
                by_entity[fact.entity_key] = fact
            recent = sorted(by_entity.values(), key=lambda fact: (fact.turn, fact.fact_id), reverse=True)
            run: list[QuantityMemoryFact] = []
            previous_turn = None
            for fact in recent:
                if fact.turn >= state.turn:
                    continue
                if previous_turn is not None and previous_turn - fact.turn > 2:
                    break
                run.append(fact)
                previous_turn = fact.turn
                if len(run) >= run_limit:
                    break
            if expected is not None:
                if len(run) < expected:
                    return [], "collective_reference_without_matching_memory"
                run = run[:expected]
            elif not 2 <= len(run) <= 4:
                return [], "collective_reference_without_matching_memory"
            return [(fact, "collective_recency_reference") for fact in sorted(run, key=lambda fact: (fact.turn, fact.fact_id))], ""

        patterns = (
            r"(?P<dem>这些|那些|这|那)?(?P<count>[一二两三四五六七八九十\d]+)?(?:根|条|段|个|只|辆|台|筐|块|种)?(?P<category>[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebefA-Za-z]{1,6}?)(?:一共|总共|合计)",
            r"(?P<dem>这|那)(?P<count>[一二两三四五六七八九十\d]+)?(?:根|条|段|个|只|辆|台|筐|块|种)(?P<category>[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebefA-Za-z]{1,6}?)(?=相差|比|一共|总共|合计)",
        )
        for pattern in patterns:
            match = re.search(pattern, text)
            if match is None:
                continue
            trailing = text[match.end():]
            if re.match(r"^[\d０-９一二两三四五六七八九十]+(?:\.\d+)?", trailing):
                continue
            category = match.group("category") or ""
            if category.endswith("子") and len(category) > 1:
                category = category[:-1]
            if not category:
                continue
            index = self._index(state)
            index.collective_lookup_key_probes += 1
            category_matches = index.category_rows.get(category, [])
            index.collective_candidate_row_visits += len(category_matches)
            rows = self._ordered_unique_rows(
                category_matches,
                state,
                prior_only=True,
                active_only=True,
            )
            facts = [fact for _position, fact in rows]
            expected = self._count_value(match.group("count"))
            if not facts:
                return [], "collective_reference_without_matching_memory"
            if expected is not None and len(facts) != expected:
                return [], f"collective_count_mismatch:expected{expected}:available{len(facts)}"
            return [(fact, "collective_category_reference") for fact in facts], ""

        # Bare plural pronouns have no category noun to index.  Their legal
        # antecedent is discourse recency, not a global sweep of memory: use
        # the latest contiguous run of distinct quantity declarations.  An
        # explicit count (二者/两者/双方) must match exactly; uncounted plurals
        # only bind a small complete run.  Larger or ambiguous groups remain
        # unresolved rather than silently choosing arbitrary facts.
        pronoun = re.search(r"它们|二者|两者|双方|这些|那些", text)
        if pronoun:
            active = sorted(self.active_facts(state, prior_only=True), key=lambda fact: (fact.turn, fact.fact_id))
            by_entity: dict[str, QuantityMemoryFact] = {}
            for fact in active:
                by_entity[fact.entity_key] = fact
            recent = sorted(by_entity.values(), key=lambda fact: (fact.turn, fact.fact_id), reverse=True)
            run: list[QuantityMemoryFact] = []
            previous_turn = None
            for fact in recent:
                if fact.turn >= state.turn:
                    continue
                if previous_turn is not None and previous_turn - fact.turn > 2:
                    break
                run.append(fact)
                previous_turn = fact.turn
                if len(run) >= 4:
                    break
            token = pronoun.group(0)
            expected = 2 if token in {"二者", "两者", "双方"} else None
            if expected is not None:
                if len(run) < expected:
                    return [], "collective_reference_without_matching_memory"
                run = run[:expected]
            elif not 2 <= len(run) <= 4:
                return [], "collective_reference_without_matching_memory"
            return [(fact, "collective_recency_reference") for fact in sorted(run, key=lambda fact: (fact.turn, fact.fact_id))], ""
        return [], ""

    @staticmethod
    def has_unresolved_demonstrative(text: str) -> bool:
        return bool(re.search(r"[那这][根条段个只辆台筐块种]?[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebefA-Za-z]{1,8}", text))

    def operation_or_question_present(self, text: str) -> bool:
        """Structural evidence that the input asks for or operates on quantity.

        This layer composes interrogative, imperative, aggregate, ratio,
        difference, and change evidence.  It intentionally does not enumerate
        reference-frame phrases: whether a zero-operand quantity question has
        an antecedent is decided by the memory index, not by the wording used
        to point at prior discourse.
        """

        compact = re.sub(r"[\s，。；;：:？?！!、]", "", text)
        if re.search(r"多少|多大|几多|几何|何值|几", compact) or re.search(r"[?？]", text):
            return True
        if any(marker in compact for marker in (
            "相差", "之差", "差值", "差量", "差距", "绝对值", "相较", "对比", "比较",
            "一共", "总共", "合计", "合起来", "共计", "总计", "总和", "之和", "加总", "相加", "求和", "加起来", "加在一起", "加到一起", "合在一起", "总值", "总量",
            "占", "倍", "比值", "比率", "比例", "比重", "份额", "几分之", "百分之", "相当于",
            "上升", "下降", "变化", "改变", "变动", "涨跌", "增减", "升降", "净", "累计", "上调", "下调", "上行", "下行", "回落", "爬升",
        )):
            return True
        if self.change_operation_present(text):
            return True
        scalar_morphemes = sorted(set(self.polarity.scalar_positive_morphemes + self.polarity.scalar_inverse_morphemes), key=len, reverse=True)
        return any(re.search("有.{0,2}" + re.escape(morpheme), text) for morpheme in scalar_morphemes)

    @staticmethod
    def change_query_direction(text: str) -> str:
        """Direction explicitly demanded by an interrogative or nominalized change question."""

        compact = re.sub(r"[\s，。；;：:？?！!、]", "", text)
        standard_question = bool(re.search(r"多少|几|几何", compact))
        directional_nominal = bool(re.search(r"[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebefA-Za-z]{0,3}[升增涨降跌上下](?:了)?(?:量|幅度|幅)", compact))
        neutral_change_nominal = bool(re.search(r"(?:变化|改变|变动|增减|升降|涨跌|波动)(?:量|幅度|幅)?|变了|变多少", compact))
        temporal_comparison_frame = bool(re.search(r"前后|先后|比起初|比起始|比最初|较起初|较起始|较最初|和之前相比|与之前相比|较之前|比以前|原来.{0,4}现在|先前.{0,4}现在", compact))
        if not standard_question and not directional_nominal and not neutral_change_nominal and not temporal_comparison_frame:
            return "unknown"
        if re.search(r"减少|下降|降低|下行|下跌|下调|回落|减了|跌了|少了|降量|降幅|减量|减幅|跌量|跌幅", compact):
            return "decrease"
        if re.search(r"增加|上升|上行|上涨|升高|提高|上调|爬升|增了|涨了|多了|升量|升幅|增量|增幅|涨量|涨幅", compact):
            return "increase"
        if any(marker in compact for marker in ("变化", "改变", "变动", "增减", "升降", "涨跌", "波动", "变了")) or temporal_comparison_frame:
            return "neutral"
        return "unknown"

    def quantity_request_present(self, text: str) -> bool:
        """Whether the row requests a quantity value, including imperative recall.

        Imperative verbs are deliberately kept out of
        ``operation_or_question_present`` because declaration templates may
        contain phrases such as “告诉你一个数据”.  This demand layer is used
        only after local numeric scope has been established.
        """

        if self.operation_or_question_present(text):
            return True
        compact = re.sub(r"[\s，。；;：:？?！!、]", "", text)
        if re.search(r"(?:求|请报|报一下|报出|报告|报数|报(?:一|个|一个)?(?:数|数值|量值)|给出|告诉我|告知|计算|算算|查询|查一下|输出|回答)", compact):
            return True
        if re.search(r"(?:呢|呐)$", compact) and self.singular_memory_reference_present(text):
            return True
        measure_nominal = r"(?:数值|量值|读数|数据|大小|时长|时间|容积|体积|面积|价格|价值|[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebefA-Za-z](?:度|量)|长度|重量|宽度|深度|厚度|高度)"
        compact_recall_interrogative = bool(
            re.search(r"你还记得.{1,24}吗", compact)
            and re.search(r"先前|之前|前述|上述|前文|刚才|刚刚|报过", compact)
            and re.search(measure_nominal, compact)
        )
        if compact_recall_interrogative:
            return True
        return bool(re.search(measure_nominal + r"(?:(?:当前|现在|现今|目前|如今)(?:数值|量值|读数|值|数)?|(?:值|数)?)$", compact))

    @classmethod
    def change_operation_present(cls, text: str) -> bool:
        return cls.change_query_direction(text) in {"increase", "decrease", "neutral"}

    @classmethod
    def arithmetic_operation_present(cls, text: str) -> bool:
        compact = re.sub(r"[\s，。；;：:？?！!、]", "", text)
        return cls.change_operation_present(text) or any(marker in compact for marker in (
            "比", "相差", "之差", "差值", "差量", "差距", "绝对值", "相较", "对比", "比较",
            "一共", "总共", "合计", "合起来", "共计", "总计", "总和", "之和", "加总", "相加", "求和", "加起来", "加在一起", "加到一起", "合在一起", "总值", "总量",
            "占", "倍", "比值", "比率", "比例", "比重", "份额", "几分之", "百分之", "相当于",
            "上升", "下降", "变化", "改变", "变动", "净", "累计", "增加", "减少", "提高", "降低", "增了", "减了", "涨了", "跌了", "上调", "下调", "上行", "下行", "回落", "爬升",
        ))

    def current_entities_with_values(self, text: str) -> list[str]:
        return [self.match_key(mention.entity) for mention in self.extractor.extract(text).numeric_mentions]

    @staticmethod
    def keys_compatible(first: str, second: str) -> bool:
        if not first or not second:
            return False
        if first == second:
            return True
        if first.startswith(second) and len(first) - len(second) <= 4:
            return True
        if second.startswith(first) and len(second) - len(first) <= 4:
            return True
        return False

    @staticmethod
    def measure_keys_compatible(committed: str, requested: str) -> bool:
        """Measure-layer compatibility without a measure-noun registry.

        Exact equality is the strong case.  A short scalar morpheme is also
        compatible with its explicit measure presentation (``长``/``长度``),
        while distinct productive measure nouns remain distinct even when they
        share a unit.  Missing evidence never overrides a stated measure.
        """

        if not committed or not requested:
            return True
        synonym_groups = (
            {"长", "长度"},
            {"重", "重量", "质量"},
            {"容积", "体积"},
            {"时间", "时长"},
            {"价", "价格", "价值"},
        )
        if any(committed in group and requested in group for group in synonym_groups):
            return True
        if committed == requested:
            return True
        if len(committed) == 1 and requested.startswith(committed) and len(requested) <= 3:
            return True
        if len(requested) == 1 and committed.startswith(requested) and len(committed) <= 3:
            return True
        return False

    @classmethod
    def measure_update_compatible(cls, committed: str, new: str) -> bool:
        """Whether a new mention may supersede/restates the committed measure."""

        if committed and not new:
            return False
        return cls.measure_keys_compatible(committed, new)

    @staticmethod
    def requested_measure_keys(text: str) -> set[str]:
        """Measure nouns positively requested by possessive/reference structure.

        This is not a measure vocabulary.  It extracts the short nominal in
        ``X的<measure>`` immediately before a quantity copula/operator, and it
        also retains compact scalar/measure morphemes already present in the
        question.  Absence of a result means the question gave no measure
        evidence, not that any measure is acceptable.
        """

        compact = re.sub(r"[\s，。；;：:？?！!、]", "", text)
        letters = r"[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebefA-Za-z]"
        found = set()
        for match in re.finditer(r"的(" + letters + r"{1,8}?)(?:数值|量值|读数)?(?=是|为|多少|几多|几何|几|何值|$|[与和跟比相]|[?？])", compact):
            candidate = match.group(1)
            candidate = re.sub(r"(?:当前|现在|现今|目前)$", "", candidate)
            if candidate:
                found.add(candidate)
        exact_measure_words = re.findall(r"(?<!的)(?:" + letters + r"{1,3}(?:度|量)|时长|时间|容积|体积|面积|价格|价值)", compact)
        found.update(word.lstrip("的") for word in exact_measure_words if 1 <= len(word) <= 4)
        return found

    @classmethod
    def fact_measure_requested(cls, fact: QuantityMemoryFact, text: str) -> bool:
        """Whether the current question names the measure carried by ``fact``.

        Memory selection is entity-first, but a same-entity fact may still be
        the wrong measure.  The check is deliberately evidence-preserving: a
        fact with no measure layer, or a question with no measure layer at all,
        remains eligible; a positively different measure noun does not.
        """

        if not fact.measure_key:
            return True
        compact = re.sub(r"[\s，。；;：:？?！!、]", "", text)
        if fact.measure_key in compact:
            return True
        requested = cls.requested_measure_keys(text)
        if requested:
            return any(cls.measure_keys_compatible(fact.measure_key, key) for key in requested)
        if len(fact.measure_key) == 1 and re.search(re.escape(fact.measure_key) + r"[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebefA-Za-z]{0,2}(?:数值|量值|多少|几何|是|为)", compact):
            return True
        return False

    @staticmethod
    def desired_dimensions(text: str) -> set[str]:
        desired: set[str] = set()
        if any(marker in text for marker in ("长", "宽", "深", "厚", "高", "远", "近", "窄", "薄", "矮", "短")):
            desired.add("length")
        if any(marker in text for marker in ("重", "轻", "质量")):
            desired.add("mass")
        if any(marker in text for marker in ("快", "慢", "速度")):
            desired.add("speed")
        if any(marker in text for marker in ("多久", "时间", "耗")):
            desired.add("time")
        if any(marker in text for marker in ("体积", "容积", "装")):
            desired.add("volume")
        return desired

    def disambiguate_dimension_matches(self, selected: dict[str, tuple[QuantityMemoryFact, str]], text: str) -> tuple[dict[str, tuple[QuantityMemoryFact, str]], str]:
        by_entity: dict[str, list[tuple[str, QuantityMemoryFact, str]]] = {}
        for fact_id, (fact, mode) in selected.items():
            by_entity.setdefault(fact.entity_key, []).append((fact_id, fact, mode))
        desired = self.desired_dimensions(text)
        output: dict[str, tuple[QuantityMemoryFact, str]] = {}
        for entity, rows in by_entity.items():
            if len(rows) == 1:
                fact_id, fact, mode = rows[0]
                output[fact_id] = (fact, mode)
                continue
            filtered = [row for row in rows if row[1].dimension in desired] if desired else []
            if len(filtered) == 1:
                fact_id, fact, mode = filtered[0]
                output[fact_id] = (fact, mode)
                continue
            dimensions = sorted({row[1].dimension for row in rows})
            return {}, f"ambiguous_entity_quantity_dimension:{entity}:{'/'.join(dimensions)}"
        return output, ""

    def temporal_change_response(self, state: Any, fact: QuantityMemoryFact, mode: str, question_text: str = "") -> Response | None:
        """Answer an explicit cross-version temporal-delta query when auditable.

        The operation uses only committed explicit fact states, never arithmetic
        operands that happened to mention the entity.  With more than two
        versions, the reported magnitude is earliest-to-latest and the complete
        superseded lineage remains visible; intermediate-step decomposition is
        not invented.
        """

        history = [
            row for _position, row in self._index(state).entity_rows.get(fact.entity_key, [])
            if UnitConversionResolver("").compatible(row.unit, fact.unit) and self.measure_keys_compatible(row.measure_key, fact.measure_key)
        ]
        history.sort(key=lambda row: (row.turn, row.fact_id))
        if len(history) < 2:
            return None
        first, latest = history[0], history[-1]
        resolver = UnitConversionResolver("")
        canonical_info = resolver.canonical_target([first.unit, latest.unit])
        if canonical_info is None:
            return None
        canonical, dimension = canonical_info
        first_normalized = resolver.normalize(float(first.value), first.unit, canonical)
        latest_normalized = resolver.normalize(float(latest.value), latest.unit, canonical)
        if first_normalized is None or latest_normalized is None:
            return None
        start_value, _first_step = first_normalized
        end_value, _latest_step = latest_normalized
        signed_delta = round(end_value - start_value, 12)
        magnitude = round(abs(signed_delta), 12)
        value = int(magnitude) if float(magnitude).is_integer() else magnitude
        question_direction = self.change_query_direction(question_text)
        direction_matches = (
            question_direction not in {"increase", "decrease"}
            or (question_direction == "increase" and signed_delta > 0)
            or (question_direction == "decrease" and signed_delta < 0)
        )
        if question_direction in {"increase", "decrease"} and not direction_matches:
            direction_word = "增加" if question_direction == "increase" else "减少"
            observed_word = "未变化" if signed_delta == 0 else ("增加" if signed_delta > 0 else "减少")
            chain = [
                first.audit("temporal_change_start_state"),
                latest.audit("temporal_change_end_state"),
            ]
            return Response(
                ResponseStatus.NO_EVIDENCE,
                text=f"{fact.entity}没有可绑定的{direction_word}步骤：第{first.turn}轮到第{latest.turn}轮观察为{observed_word}；不能把相反方向或静态值当作{direction_word}量",
                reason="requested_change_direction_missing",
                domain="conversation_memory",
                evidence=Evidence(rule_id="session.quantity_memory.temporal_delta.v1", strength="session_input", steps=[first.source_text, latest.source_text]),
                payload={
                    "fabricated_value": False,
                    "preprocessing": "reference_resolution",
                    "reference_resolution_chain": chain,
                    "temporal_delta_semantics": {
                        "answer_kind": "directional_change_boundary_refusal",
                        "question_direction": question_direction,
                        "observed_direction": "unchanged" if signed_delta == 0 else ("increase" if signed_delta > 0 else "decrease"),
                        "comparison_policy": "earliest_committed_state_to_latest_committed_state",
                        "start_turn": first.turn,
                        "end_turn": latest.turn,
                        "dimension": dimension,
                        "superseded_lineage_visible": True,
                        "source_binding_complete": True,
                        "requested_step_present": False,
                    },
                    "answerability": {
                        "format": "answerability_issues.v1",
                        "issues": [{
                            "issue_type": "requested_change_direction_missing",
                            "family": "trap_nodata",
                            "severity": "missing_slots",
                            "message": f"输入有端点数量，但没有与所问{direction_word}方向相对应的变化步骤",
                            "missing_slots": [f"{direction_word}方向的变化步骤"],
                            "details": {"nodata_subtype": "static_non_temporal" if signed_delta == 0 else "directionally_incompatible", "source_binding_complete": True},
                        }],
                        "blocking_count": 0,
                        "missing_slot_count": 1,
                    },
                },
            )
        chain = [
            first.audit("temporal_change_start_state"),
            latest.audit("temporal_change_end_state"),
        ]
        answer_direction_word = {"increase": "增加", "decrease": "减少"}.get(question_direction, "变化")
        return Response(
            ResponseStatus.ANSWERED,
            text=f"{fact.entity}{answer_direction_word}了{value}{canonical}（第{first.turn}轮{first.value}{first.unit}→第{latest.turn}轮{latest.value}{latest.unit}）",
            domain="conversation_memory",
            evidence=Evidence(rule_id="session.quantity_memory.temporal_delta.v1", strength="session_input", steps=[first.source_text, latest.source_text]),
            payload={
                "result": value,
                "unit": canonical,
                "signed_delta": signed_delta,
                "reference_resolution_chain": chain,
                "reference_resolution_mode": mode,
                "fabricated_value": False,
                "preprocessing": "reference_resolution",
                "temporal_delta_semantics": {
                    "answer_kind": "cross_version_magnitude",
                    "comparison_policy": "earliest_committed_state_to_latest_committed_state",
                    "question_direction": question_direction,
                    "observed_direction": "unchanged" if signed_delta == 0 else ("increase" if signed_delta > 0 else "decrease"),
                    "start_turn": first.turn,
                    "end_turn": latest.turn,
                    "dimension": dimension,
                    "superseded_lineage_visible": True,
                    "source_binding_complete": True,
                    "requested_step_present": True,
                },
            },
        )

    @staticmethod
    def has_direction_before_quantity_step(text: str) -> bool:
        """Conservative evidence that the current input itself contains a directed step magnitude."""

        number = r"(?:\d+(?:\.\d+)?|[一二两三四五六七八九十]+)"
        direction = r"(?:上升|增加|提高|增了|涨了|下降|减少|降低|减了|跌了)"
        return bool(re.search(direction + r"[^，。；;0-9一二两三四五六七八九十]{0,4}" + number, text))

    def memory_change_no_data_response(self, state: Any, fact: QuantityMemoryFact, mode: str, text: str) -> Response | None:
        """Fail closed when memory supplies a value but no change step exists.

        A remembered static quantity is legal evidence for recall or for a later
        explicit temporal comparison.  It is not evidence that an increase or
        decrease happened.  Without a current directed-step magnitude or a
        second committed temporal state, injecting that value into arithmetic
        would manufacture the missing change operand.
        """

        direction = self.change_query_direction(text)
        if direction not in {"increase", "decrease", "neutral"}:
            return None
        if self.has_direction_before_quantity_step(text):
            return None
        current_mentions = self.extractor.extract(text).numeric_mentions
        current_keys = []
        for mention in current_mentions:
            entity = mention.entity
            for prefix in ("现在", "目前", "当前", "此时", "随后", "后来"):
                if entity.startswith(prefix) and len(entity) > len(prefix):
                    entity = entity[len(prefix):]
                    break
            current_keys.append((self.match_key(entity), mention.unit))
        if any(
            self.keys_compatible(fact.match_key, key)
            and UnitConversionResolver("").compatible(unit, fact.unit)
            for key, unit in current_keys
        ):
            return None
        history = [
            row for _position, row in self._index(state).entity_rows.get(fact.entity_key, [])
            if UnitConversionResolver("").compatible(row.unit, fact.unit) and self.measure_keys_compatible(row.measure_key, fact.measure_key)
        ]
        if len(history) >= 2:
            return None
        direction_word = {"increase": "增加", "decrease": "减少", "neutral": "变化"}[direction]
        chain = [fact.audit(mode)]
        return Response(
            ResponseStatus.NEED_INPUT,
            text=f"{fact.entity}只有可绑定的静态量值，没有所需的变化方向、变化步骤或第二时间端点；不能把记忆数值当作{direction_word}量",
            missing=[f"{direction_word}方向的变化步骤或第二时间端点"],
            reason="memory_change_step_missing",
            domain="conversation_memory",
            evidence=Evidence(rule_id="session.quantity_memory.no_data_boundary.v1", strength="session_input", steps=[fact.source_text]),
            payload={
                "fabricated_value": False,
                "preprocessing": "reference_resolution",
                "reference_resolution_chain": chain,
                "temporal_delta_semantics": {
                    "answer_kind": "memory_no_data_boundary_refusal",
                    "question_direction": direction,
                    "observed_direction": "no_temporal_transition_evidence",
                    "comparison_policy": "single_static_memory_fact_is_not_a_change_step",
                    "source_binding_complete": True,
                    "requested_step_present": False,
                },
                "boundary_gate_events": [{
                    "event_type": "memory_no_data_boundary",
                    "missing_evidence": "directed_change_step_or_second_temporal_endpoint",
                    "ordinary_numeric_output_suppressed": True,
                    "memory_fact_id": fact.fact_id,
                }],
                "answerability": {
                    "format": "answerability_issues.v1",
                    "issues": [{
                        "issue_type": "static_measure_not_temporal_change",
                        "family": "trap_nodata",
                        "severity": "missing_slots",
                        "message": f"会话记忆只提供静态量值；所问{direction_word}缺少有方向变化步骤或第二时间端点",
                        "missing_slots": [f"{direction_word}方向的变化步骤或第二时间端点"],
                        "details": {"nodata_subtype": "static_non_temporal", "memory_boundary_subtype": "single_static_memory_fact", "source_binding_complete": True},
                    }],
                    "blocking_count": 0,
                    "missing_slot_count": 1,
                },
            },
        )

    @staticmethod
    def memory_reference_frame_present(text: str) -> bool:
        """Whether the sentence structurally depends on prior discourse memory.

        This is a reference-frame test, not an entity/measure morpheme test.  It
        only decides that some antecedent must exist; whether it does exist is
        decided solely by the session memory index below.
        """

        return bool(
            re.search(r"(?:此前|早前|先前|之前|刚才|前面|上述|上文)[^，。；;？?]{0,24}(?:提到|说到|记录|记下|那个|的)", text)
            or re.search(r"(?:提到|说到|记录过|记录|记下)的", text)
            or re.search(r"和之前相比|与之前相比|较之前|比以前", text)
        )

    @staticmethod
    def plural_memory_reference_present(text: str) -> bool:
        return bool(re.search(r"它们|这两个|两者|二者|这些|那些|各自|[与和、][^，。；;？?]{1,12}(?:的|，|,)", text))

    @staticmethod
    def singular_memory_reference_present(text: str) -> bool:
        """Whether a zero-operand quantity demand contains singular anaphoric evidence.

        The detector is deliberately not an entity guesser.  It only marks the
        presence of a discourse-dependent singular pointer; the memory index must
        still supply a compatible antecedent and may reject ambiguity.
        """

        if ConversationQuantityMemory.plural_memory_reference_present(text):
            return False
        compact = re.sub(r"[\s，。；;：:？?！!、]", "", text)
        return bool(re.search(
            r"它们?|其(?:它)?|该物|此物|本物|这个|那个|该|此|前述|上述|前文|前面|先前|此前|刚才|刚刚",
            compact,
        ))

    @staticmethod
    def explicit_entity_reference_present(text: str) -> bool:
        """Structural evidence of a named entity reference, independent of memory hits.

        This guard prevents an unknown named entity from being reinterpreted as
        a pronoun merely because the same sentence also contains ``它``/``其``.
        Temporal and imperative scaffolding is stripped before deciding whether
        the remaining head is a pronoun-like pointer or an entity-like name.
        """

        letters = r"[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebefA-Za-z]"
        compact = re.sub(r"[\s。；;：:？?！!、]", "", text)
        pointer_heads = {"它", "其", "该物", "此物", "本物", "这个", "那个", "该", "此"}
        leading_scaffold = (
            "请给出", "请报出", "把", "查询", "查一下", "前述", "上述", "前文提到的", "前面提到的",
            "此前提到的", "此前", "之前提到的", "刚才提到的", "刚刚提到的", "刚才", "刚刚",
        )
        trailing_scaffold = ("当前", "现在", "现今", "目前", "如今")

        def normalized_head(raw: str) -> str:
            head = raw
            changed = True
            while changed:
                changed = False
                for marker in leading_scaffold:
                    if head.startswith(marker) and len(head) > len(marker):
                        head = head[len(marker):]
                        changed = True
                for marker in trailing_scaffold:
                    if head.endswith(marker) and len(head) > len(marker):
                        head = head[:-len(marker)]
                        changed = True
            return head

        for match in re.finditer(r"(" + letters + r"{2,16})的" + letters + r"{1,8}", compact):
            head = normalized_head(match.group(1))
            if len(head) >= 2 and head not in pointer_heads and not head.startswith(("它", "该物", "此物")):
                return True

        discourse_named = re.search(r"(?:前述|上述|前文提到的|前面提到的|此前说到的|此前提到的|之前提到的|刚才提到的|刚刚提到的)(" + letters + r"{2,12})(?=的|[，,])", compact)
        if discourse_named:
            head = normalized_head(discourse_named.group(1))
            if len(head) >= 2 and head not in pointer_heads:
                return True

        appositive = re.search(r"(?:^|[。；;])[^，,]{0,24}?(" + letters + r"{2,12})[，,](?:它|其)(?:的)?", text)
        if appositive:
            head = normalized_head(appositive.group(1))
            if len(head) >= 2 and head not in pointer_heads:
                return True
        return False

    def singular_reference(self, state: Any, text: str) -> tuple[list[tuple[QuantityMemoryFact, str]], str, bool]:
        """Resolve a singular implicit reference from the same ordered memory sequence.

        Recency is used only when an explicit anaphoric pointer is present.  A
        measure restriction can select an earlier compatible antecedent, but a
        same-turn or same-measure ambiguity remains a boundary rather than a
        guessed binding.
        """

        strong_detected = self.singular_memory_reference_present(text)
        compact = re.sub(r"[\s，。；;：:？?！!、]", "", text)
        proximal_detected = bool(re.search(r"它们?|其(?:它)?|该物|此物|本物|这个|那个|该|此(?!前)|刚才|刚刚", compact))
        active = sorted(self.active_facts(state, prior_only=True), key=lambda fact: (fact.turn, fact.fact_id))
        bare_detected = False
        if not strong_detected:
            for fact in active:
                measure_key = fact.measure_key or ""
                if not measure_key:
                    continue
                if re.match(
                    r"^(?:当前|现在|现今|目前)?" + re.escape(measure_key) + r"(?:数值|量值|读数|值|数)?(?:呢|报数|报一下|报(?:一|个|一个)?(?:数|数值|量值)|是多少|为多少|为何值|何值|几何|几多|多少)?$",
                    compact,
                ):
                    bare_detected = True
                    break
        detected = strong_detected or bare_detected
        if not detected or (not self.quantity_request_present(text) and not bare_detected):
            return [], "", detected
        if self.explicit_entity_reference_present(text):
            return [], "", detected
        if not active:
            return [], "", detected
        requested = self.requested_measure_keys(text)
        if requested:
            active = [fact for fact in active if self.fact_measure_requested(fact, text)]
        if not active:
            return [], "", detected

        latest_by_entity: dict[str, QuantityMemoryFact] = {}
        for fact in active:
            current = latest_by_entity.get(fact.entity_key)
            if current is None or (fact.turn, fact.fact_id) >= (current.turn, current.fact_id):
                latest_by_entity[fact.entity_key] = fact
        candidates = sorted(latest_by_entity.values(), key=lambda fact: (fact.turn, fact.fact_id), reverse=True)
        if len(candidates) == 1:
            return [(candidates[0], "singular_memory_recency_reference")], "", detected

        latest_turn = candidates[0].turn
        latest_tie = [fact for fact in candidates if fact.turn == latest_turn]
        if proximal_detected and len({fact.entity_key for fact in latest_tie}) == 1:
            return [(latest_tie[0], "singular_memory_recency_reference")], "", detected
        return [], "singular_reference_ambiguous_between_memory_entities", detected

    @staticmethod
    def enumerated_entity_reference_count(text: str) -> int:
        """Lower bound on explicitly coordinated entity sources.

        The count is structural enumeration evidence, not an entity lexicon.
        Temporal ``与之前相比`` is excluded.  One coordination operator implies
        two sources; additional operators raise the lower bound.
        """

        compact = re.sub(r"[\s，。；;：:？?！!]", "", text)
        if any(marker in compact for marker in ("与之前", "和之前", "跟之前")):
            return 0
        head = re.split(r"一共|总共|合计|合起来|共计|总计|总和|之和|加总|求和|比值|比率|倍|相差|之差|多少|几何", compact, maxsplit=1)[0]
        connectors = re.findall(r"与|和|跟|及|、", head)
        return len(connectors) + 1 if connectors else 0

    @staticmethod
    def direct_possessive_memory_reference_present(text: str) -> bool:
        """Whether a no-number possessive quantity ask depends on session memory.

        The guard is deliberately declaration-based: this method only detects
        that a possessive quantity question needs an antecedent.  Whether the
        entity exists is decided exclusively by the memory index in ``resolve``.
        """

        compact = re.sub(r"[\s，。；;：:？?！!、]", "", text)
        letters = r"[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebefA-Za-z]"
        possessive_reference = re.search(letters + r"{2,12}的" + letters + r"{1,8}(?:数值|量值|读数)?", compact)
        compact_terminal_reference = re.search(letters + r"{3,12}(?:报数|报一下|报(?:一|个|一个)?(?:数|数值|量值)|为何值|是多少|为多少)$", compact)
        return bool(possessive_reference or compact_terminal_reference)

    @staticmethod
    def appositive_quantity_reference_present(text: str) -> bool:
        """Comma/appositive structure ``<entity>，(它/其)<measure>...``.

        The exact pointer wording before the entity is deliberately not part of
        the invariant.  Punctuation is evidence here, so the original text is
        used rather than the compacted form.
        """

        letters = r"[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebefA-Za-z]"
        return bool(re.search(
            letters + r"{2,12}[，,](?:它|其)?(?:的)?" + letters + r"{1,8}(?:数值|量值|读数)?(?:为|是)?(?:多少|几多|几何|几|何值)",
            text,
        ))

    @staticmethod
    def change_memory_reference_present(text: str) -> bool:
        """Whether an endpoint-free change question depends on session memory."""

        compact = re.sub(r"[\s，。；;：:？?！!、]", "", text)
        entity_measure = r"[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebefA-Za-z]{2,12}的[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebefA-Za-z]{1,8}"
        return bool(
            re.search(entity_measure + r"(?:和之前相比|与之前相比|较之前|比以前).{0,8}(?:变|变化|差|幅度|多少)", compact)
            or re.search(entity_measure + r"前后(?:改变|变化|相差|差了|变了|差).{0,4}(?:多少|几|几何)", compact)
            or re.search(r"(?:^|请问)" + entity_measure + r"(?:变化量|变化幅度|变动量|净变化|涨跌)", compact)
        )

    def resolve(self, state: Any, text: str) -> tuple[str, dict[str, Any], Response | None]:
        """Resolve references and optionally prepend explicit fact assertions.

        Returns ``(rewritten_text, audit_context, control_response)``.  Direct
        recall is a memory read, not an arithmetic derivation; operation-bearing
        inputs are rewritten with explicit assertions so the normal control
        plane and learning pipeline see structure rather than prose memory.
        """

        current_mentions_for_scope = self.extractor.extract(text).numeric_mentions

        explicit = self.explicit_matches(state, text, prior_only=True)
        collective, collective_error = self.collective_reference(state, text)
        singular: list[tuple[QuantityMemoryFact, str]] = []
        singular_error = ""
        singular_reference_detected = False
        if not explicit and not collective:
            singular, singular_error, singular_reference_detected = self.singular_reference(state, text)
        selected: dict[str, tuple[QuantityMemoryFact, str]] = {}
        for fact, mode in explicit + collective + singular:
            selected[fact.fact_id] = (fact, mode)
        unfiltered_selected_count = len(selected)
        requested_measures = self.requested_measure_keys(text)
        if requested_measures:
            selected = {
                fact_id: (fact, mode)
                for fact_id, (fact, mode) in selected.items()
                if self.fact_measure_requested(fact, text)
            }
        measure_filtered_out_count = unfiltered_selected_count - len(selected)

        memory_frame = self.memory_reference_frame_present(text)
        enumerated_reference_count = self.enumerated_entity_reference_count(text)
        plural_memory_reference = self.plural_memory_reference_present(text) or enumerated_reference_count >= 2
        no_local_quantity_declaration = len(current_mentions_for_scope) == 0
        aggregate_memory_reference = plural_memory_reference and bool(re.search(r"总和|合计|共计|总量|之和", text))
        direct_memory_reference = no_local_quantity_declaration and self.direct_possessive_memory_reference_present(text)
        change_memory_reference = no_local_quantity_declaration and self.change_memory_reference_present(text)
        appositive_memory_reference = no_local_quantity_declaration and self.appositive_quantity_reference_present(text)
        quantity_demand = self.quantity_request_present(text)
        memory_reference_structure = direct_memory_reference or change_memory_reference or appositive_memory_reference or plural_memory_reference or singular_reference_detected or bool(selected)
        memory_reference_required = no_local_quantity_declaration and quantity_demand and memory_reference_structure
        local_collective_aggregate = plural_memory_reference and bool(re.search(r"总和|合计|共计|总量|之和|汇总|求和|一共", text))
        self_contained_quantity_operation = len(current_mentions_for_scope) >= 2 and (not plural_memory_reference or local_collective_aggregate)
        if self_contained_quantity_operation:
            return text, {}, None
        if singular_error and not selected:
            response = Response(
                ResponseStatus.NEED_INPUT,
                text="前文隐式引用无法唯一绑定，请重新点名实体或补充量值",
                missing=["可唯一解析的前文实体/量值"],
                domain="conversation_memory",
                reason=singular_error,
                payload={"fabricated_value": False, "reference_resolution_chain": []},
            )
            return text, {"reference_resolution_error": singular_error}, response
        minimum_source_count = max(2 if plural_memory_reference else 1, enumerated_reference_count)
        if (memory_frame or memory_reference_required) and quantity_demand and (not selected or len(selected) < minimum_source_count):
            response = Response(
                ResponseStatus.NEED_INPUT,
                text="引用的实体或量值在会话记忆中没有声明；请补充该槽位",
                missing=["会话记忆中未声明的实体量值"],
                domain="conversation_memory",
                reason="referenced_entity_without_memory_declaration",
                payload={
                    "fabricated_value": False,
                    "reference_resolution_chain": [fact.audit(mode) for fact, mode in selected.values()],
                    "phantom_entity_guard": {
                        "criterion": "referenced entity has no declaration in session memory",
                        "memory_frame_detected": memory_frame,
                        "memory_reference_required": memory_reference_required,
                        "declaration_match_count": len(selected),
                        "measure_filtered_out_count": measure_filtered_out_count,
                        "plural_reference_detected": plural_memory_reference,
                        "enumerated_reference_count": enumerated_reference_count,
                        "minimum_source_count": minimum_source_count,
                        "zero_local_operand_memory_dependency": no_local_quantity_declaration,
                    },
                },
            )
            return text, {"reference_resolution_error": "referenced_entity_without_memory_declaration"}, response

        if len(current_mentions_for_scope) >= 2:
            return text, {}, None

        if collective_error and not selected:
            response = Response(
                ResponseStatus.NEED_INPUT,
                text="前文引用无法唯一绑定，请重新点名实体或补充量值",
                missing=["可唯一解析的前文实体/量值"],
                domain="conversation_memory",
                reason=collective_error,
                payload={"fabricated_value": False, "reference_resolution_chain": []},
            )
            return text, {"reference_resolution_error": collective_error}, response

        if not selected and self.has_unresolved_demonstrative(text) and self.operation_or_question_present(text):
            response = Response(
                ResponseStatus.NEED_INPUT,
                text="引用的实体或量值在前文没有出现；请补充该槽位",
                missing=["前文未出现的实体量值"],
                domain="conversation_memory",
                reason="reference_without_antecedent",
                payload={"fabricated_value": False, "reference_resolution_chain": []},
            )
            return text, {"reference_resolution_error": "reference_without_antecedent"}, response

        if not selected:
            return text, {}, None

        selected, dimension_error = self.disambiguate_dimension_matches(selected, text)
        if dimension_error:
            response = Response(
                ResponseStatus.NEED_INPUT,
                text="同一实体在前文有多个量纲；请指明要引用哪一种量",
                missing=["实体的量纲/测量种类"],
                domain="conversation_memory",
                reason=dimension_error,
                payload={"fabricated_value": False, "reference_resolution_chain": []},
            )
            return text, {"reference_resolution_error": dimension_error}, response

        chain = [fact.audit(mode) for fact, mode in selected.values()]
        context = {
            "quantity_reference_resolution": chain,
            "reference_resolution": "session_quantity_memory.v1",
        }
        if len(selected.values()) == 1 and self.change_operation_present(text) and quantity_demand:
            fact, mode = next(iter(selected.values()))
            temporal_response = self.temporal_change_response(state, fact, mode, text)
            if temporal_response is not None:
                context["quantity_reference_resolution"] = temporal_response.payload["reference_resolution_chain"]
                return text, context, temporal_response
            no_data_response = self.memory_change_no_data_response(state, fact, mode, text)
            if no_data_response is not None:
                context["quantity_reference_resolution"] = no_data_response.payload["reference_resolution_chain"]
                return text, context, no_data_response
        current_keys = self.current_entities_with_values(text)
        missing_facts = [
            fact for fact, _mode in selected.values()
            if not any(self.keys_compatible(fact.match_key, current) for current in current_keys)
        ]

        terminal_measure_fragment = False
        if len(selected.values()) == 1 and no_local_quantity_declaration:
            candidate_fact, _candidate_mode = next(iter(selected.values()))
            compact_text = re.sub(r"[\s，。；;：:？?！!、]", "", text)
            terminal_measure_fragment = bool(candidate_fact.measure_key and compact_text.endswith(candidate_fact.measure_key))
        if len(selected.values()) == 1 and not self.arithmetic_operation_present(text) and (quantity_demand or terminal_measure_fragment):
            fact, mode = next(iter(selected.values()))
            value = int(fact.value) if isinstance(fact.value, float) and fact.value.is_integer() else fact.value
            response = Response(
                ResponseStatus.ANSWERED,
                text=f"{fact.entity}为{value}{fact.unit}（绑定第{fact.turn}轮输入）",
                domain="conversation_memory",
                evidence=Evidence(rule_id="session.quantity_memory.v1", strength="session_input", steps=[fact.source_text]),
                payload={
                    "result": value,
                    "unit": fact.unit,
                    "answer_kind": "explicit_source_recall",
                    "reference_resolution_chain": chain,
                    "reference_resolution_mode": mode,
                    "fabricated_value": False,
                    "preprocessing": "reference_resolution",
                },
            )
            return text, context, response

        current_mentions = self.extractor.extract(text).numeric_mentions
        if missing_facts and len(current_mentions) < 2 and quantity_demand:
            assertions = "，".join(fact.assertion_text() for fact in missing_facts)
            rewritten = assertions + "。" + text
            context["reference_injected_fact_count"] = len(missing_facts)
            context["reference_injected_assertions"] = assertions
            return rewritten, context, None
        return text, context, None
