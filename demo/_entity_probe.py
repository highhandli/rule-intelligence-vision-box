# -*- coding: utf-8 -*-
"""Verify: single-char entity nouns fail to bind; multi-char succeed."""
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.path.insert(0, "engine")

from ruleintel.system import RuleIntelligenceSystem

s = RuleIntelligenceSystem()
probes = [
    ("画面中猫的数量=2个。", "猫的数量是多少？"),
    ("画面中猫咪的数量=2个。", "猫咪的数量是多少？"),
    ("画面中人的数量=3个。", "人的数量是多少？"),
    ("画面中人物的数量=3个。", "人物的数量是多少？"),
    ("画面中书的数量=8个。", "书的数量是多少？"),
    ("画面中书本的数量=8个。", "书本的数量是多少？"),
]
for decl, q in probes:
    r1 = s.ask(decl)
    r2 = s.ask(q)
    print(f"{decl}  ask->{r2.status.value} | {r2.render()[:70]}")
