# -*- coding: utf-8 -*-
"""Count-memory revisit regression probe.

Field evidence from the zebra-crossing video run: when a count returned to
a value seen in an earlier, already superseded declaration, recall answers
lagged one update behind (restated value matched the inactive historical
fact and ingestion was skipped). Fixed upstream in rule-intelligence
(devin_r7); this probe guards the boundary semantics downstream:

1. restating the CURRENT value is identity, not a new fact;
2. revisiting a SUPERSEDED value creates a new active fact;
3. novel-value updates still supersede.

Usage: python demo/_count_revisit_probe.py   (exit 0 = PASS)
"""
import sys
import io
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine"))

from ruleintel.system import RuleIntelligenceSystem


def count_answer(system):
    return system.ask("人物的数量是多少？").text


def main() -> int:
    system = RuleIntelligenceSystem()
    system.ask("画面中人物的数量=14个。")
    a1 = count_answer(system)
    system.ask("画面中人物的数量=14个。")  # restate current: identity
    a2 = count_answer(system)
    system.ask("画面中人物的数量=13个。")  # novel change
    a3 = count_answer(system)
    system.ask("画面中人物的数量=14个。")  # revisit superseded value
    a4 = count_answer(system)

    checks = [
        ("initial value answered", "14" in a1),
        ("restate-current keeps original binding", "14" in a2 and "第1轮" in a2),
        ("novel change supersedes", "13" in a3),
        ("revisit-superseded updates value", "14" in a4),
        ("revisit-superseded rebinds to new turn", "第1轮" not in a4),
    ]
    failed = [name for name, ok in checks if not ok]
    for name, ok in checks:
        print(("PASS " if ok else "FAIL ") + name)
    print("probe:", "PASS" if not failed else "FAIL")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
