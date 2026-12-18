# -*- coding: utf-8 -*-
"""Probe which proposition shapes the r7 engine accepts.
Vision normalize layer must emit shapes that are INSIDE the engine's quantity domain."""
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.path.insert(0, "engine")

from ruleintel.system import RuleIntelligenceSystem

s = RuleIntelligenceSystem()
probes = [
    # count-style declaratives
    "画面中小猫的数量=2只。",
    "画面中人的数量是3个。",
    "新数据，小猫的数量=2只。",
    "新数据，人的数量=3。",
    # interrogatives about counts
    "小猫的数量是多少？",
    "画面中人的数量是多少？",
    # change semantics
    "新数据，小猫的数量=3只。",
    "小猫的数量从2变成3。",
    "小猫的数量增加了1只。",
    # partwhole / ratio probes
    "画面中有2只小猫和1只小狗。",
    "杯子数量占小动物总数的几分之几？",
]
for t in probes:
    r = s.ask(t)
    print(t, "->", r.status.value, "|", r.render()[:100])
