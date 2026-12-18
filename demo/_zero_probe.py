# -*- coding: utf-8 -*-
"""Probe: does the engine accept zero-count declarations?"""
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.path.insert(0, "engine")

from ruleintel.system import RuleIntelligenceSystem

s = RuleIntelligenceSystem()
for t in ["画面中人物的数量=1个。", "人物的数量是多少？", "画面中人物的数量=0个。", "人物的数量是多少？"]:
    r = s.ask(t)
    print(t, "->", r.status.value, "|", r.render()[:90])
