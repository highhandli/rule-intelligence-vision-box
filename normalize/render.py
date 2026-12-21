# -*- coding: utf-8 -*-
"""Normalize layer: perception output -> engine-contract propositions.

Responsibilities:
1. label mapping (perception vocabulary -> Chinese entity nouns)
2. per-frame count aggregation
3. change gating: only emit propositions when the world's count-state changed
   (visual VAD — the engine is not a frame-rate consumer)
4. rendering into the engine's accepted declaration shape:
   "画面中X的数量=N个。"  (empirically verified against r7: recorded as fact,
   recallable by interrogative "X的数量是多少？")

Design note: the label map is a closed-vocabulary artifact of the perception
front-end. This is legal — the season's enumeration taboo applies to parsing
open input inside the engine, not to the perceptual periphery. The engine
itself never enumerates categories; entities arrive as opaque symbols.
"""
from __future__ import annotations

LABEL_ZH = {
    # NOTE: entity nouns MUST be multi-character. The r7 parser does not bind
    # single-char entity tokens (empirically verified 2026-12-18, see
    # demo/_entity_probe.py): "猫" fails, "猫咪" binds. This is a lexical
    # boundary of the engine — the normalize layer owns the workaround.
    "person": "人物",
    # person-class aggregation: Florence-2 often emits gendered/aged person
    # labels instead of "person". For counting people they must collapse into
    # one entity. Overlap risk (same body under two labels) is accepted in v1;
    # dedup is normalize-layer backlog (see docs/PERCEPTION_FIELD_TEST.md).
    "man": "人物",
    "woman": "人物",
    "child": "人物",
    "boy": "人物",
    "girl": "人物",
    "baby": "人物",
    "people": "人物",
    "cat": "猫咪",
    "dog": "小狗",
    "bird": "小鸟",
    "book": "书本",
    "horse": "马匹",
    "sheep": "绵羊",
    "goat": "山羊",
    "cow": "奶牛",
    "bear": "狗熊",
    "elephant": "大象",
    "zebra": "斑马",
    "giraffe": "长颈鹿",
    "cup": "杯子",
    "bottle": "瓶子",
    "chair": "椅子",
    "couch": "沙发",
    "bed": "床铺",
    "bench": "长椅",
    "vase": "花瓶",
    "dining table": "餐桌",
    "laptop": "笔记本电脑",
    "cell phone": "手机",
    "keyboard": "键盘",
    "mouse": "鼠标",
    "tv": "电视机",
    "remote": "遥控器",
    "remote control": "遥控器",
    "potted plant": "盆栽",
    "houseplant": "盆栽",
    "car": "汽车",
    "truck": "卡车",
    "bus": "公交车",
    "train": "火车",
    "motorcycle": "摩托车",
    "airplane": "飞机",
    "bicycle": "自行车",
    "boat": "小船",
    "umbrella": "雨伞",
    "backpack": "背包",
    "handbag": "手提包",
    "suitcase": "行李箱",
    "bowl": "碗盆",
    "apple": "苹果",
    "banana": "香蕉",
    "orange": "橘子",
    "sandwich": "三明治",
    "pizza": "披萨",
    "cake": "蛋糕",
    "wine glass": "酒杯",
    "fork": "餐叉",
    "knife": "餐刀",
    "spoon": "勺子",
    "clock": "时钟",
    "scissors": "剪刀",
    "refrigerator": "冰箱",
    "oven": "烤箱",
    "microwave": "微波炉",
    "sink": "水槽",
    "teddy bear": "泰迪熊",
    "kite": "风筝",
    "skateboard": "滑板",
    "desk": "书桌",
    "table": "桌子",
    "footwear": "鞋子",
    "shoe": "鞋子",
    "cabinetry": "橱柜",
    "cabinet": "橱柜",
    "countertop": "台面",
    "home appliance": "家电",
    "kitchen appliance": "厨电",
    "tap": "水龙头",
    "faucet": "水龙头",
    "window": "窗户",
    "door": "门扇",
    "shelf": "架子",
    "bookshelf": "书架",
    "monitor": "显示器",
    "screen": "屏幕",
}


def map_label(en_label: str) -> str:
    en = en_label.strip().lower()
    if en in LABEL_ZH:
        return LABEL_ZH[en]
    # fallback: unmapped labels must still be multi-char tokens;
    # strip spaces so compounds do not fragment in the engine parser
    return en_label.strip().replace(" ", "")


def count_entities(labels) -> dict:
    """labels: list[str] (already mapped to zh) -> {entity: count}"""
    counts = {}
    for lb in labels:
        counts[lb] = counts.get(lb, 0) + 1
    return counts


def render_declaration(entity: str, count: int) -> str:
    return f"画面中{entity}的数量={count}个。"


class ChangeGate:
    """Emits propositions only when the count-state differs from the
    last emitted state. First frame always emits."""

    def __init__(self):
        self._last_counts = None

    def propositions_for_frame(self, zh_labels) -> list:
        counts = count_entities(zh_labels)
        if counts == self._last_counts:
            return []
        prev = self._last_counts or {}
        self._last_counts = dict(counts)
        props = [render_declaration(ent, n) for ent, n in sorted(counts.items())]
        # disappearance semantics: entities present before but absent now must be
        # explicitly redeclared as zero — silence is not zero. The engine's
        # latest-value-wins memory only updates on propositions it receives.
        for ent in sorted(set(prev) - set(counts)):
            props.append(render_declaration(ent, 0))
        return props
