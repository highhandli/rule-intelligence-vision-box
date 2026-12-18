# -*- coding: utf-8 -*-
"""Smoke test: engine copy inside vision-box is functional."""
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.path.insert(0, "engine")

from ruleintel.system import RuleIntelligenceSystem

s = RuleIntelligenceSystem()
probes = [
    "质量2kg，加速度10m/s²，求合力",
    "实验台上有一个杯子。",
    "1+1=?",
]
for t in probes:
    r = s.ask(t)
    print(t, "->", r.status.value, "|", r.render()[:120])
